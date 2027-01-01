#include "fp16_ops.hpp"

#include <cuda_fp16.h>

namespace nvcr::cuda::ops {
namespace {

constexpr int threads = 256;
constexpr int lanes = 8;  // columns one thread writes at once

struct alignas(16) Lanes {
    __half value[lanes];
};

const __half* half(const View& view) { return static_cast<const __half*>(view.data); }

// Each source below gives the value of output channel `c` at picture row `y` and column `x`.
struct Crop {
    const __half* in;
    int width, stride;
    __device__ __half operator()(int c, int y, int x) const {
        return in[static_cast<long long>(c) * stride + y * width + x];
    }
};

struct Scale {
    const __half* in;
    const __half* factors;
    int width, stride;
    __device__ __half operator()(int c, int y, int x) const {
        return __float2half(__half2float(in[static_cast<long long>(c) * stride + y * width + x]) *
                            __half2float(factors[c]));
    }
};

template <int factor>
struct Shuffle {
    const __half* in;
    int width, stride;
    bool clamped;
    __device__ __half operator()(int c, int y, int x) const {
        const int channel = (c * factor + y % factor) * factor + x % factor;
        const __half v = in[static_cast<long long>(channel) * stride + y / factor * width + x / factor];
        return clamped ? __float2half(fminf(fmaxf(__half2float(v), 0.0F), 1.0F)) : v;
    }
};

template <int kernel>
struct Unfold {
    const __half* in;
    int height, width, stride, step, padding;
    __device__ __half operator()(int c, int y, int x) const {
        const int cell = c % (kernel * kernel);
        const int row = y * step - padding + cell / kernel;
        const int column = x * step - padding + cell % kernel;
        if (row < 0 || row >= height || column < 0 || column >= width) return __float2half(0.0F);
        return in[static_cast<long long>(c / (kernel * kernel)) * stride + row * width + column];
    }
};

// One block writes `threads * lanes` columns of one channel, up to `columns`; those past the picture get zeros.
template <class Source>
__global__ void fill(Source source, Lanes* out, int height, int width, int stride, int columns) {
    const int column = (blockIdx.x * threads + threadIdx.x) * lanes;
    if (column >= columns) return;
    const int channel = blockIdx.y;
    Lanes values;
    int y = column / width;
    int x = column % width;
    for (int lane = 0; lane < lanes; ++lane) {
        values.value[lane] = y < height ? source(channel, y, x) : __float2half(0.0F);
        if (++x == width) {
            x = 0;
            ++y;
        }
    }
    out[(static_cast<long long>(channel) * stride + column) / lanes] = values;
}

// Each thread computes `lanes` neighbours of one row, so it reads and converts every input once.
__global__ void filter3x3(const __half* in, const __half* weights, const __half* bias, __half* out, int height, int width,
                          int in_stride, int out_stride, int above, int below) {
    const int spans = (width + lanes - 1) / lanes;
    const int item = blockIdx.x * threads + threadIdx.x;
    if (item >= height * spans) return;
    const int channel = blockIdx.y;
    const int y = item / spans;
    const int x = item % spans * lanes;
    const bool aligned = width % lanes == 0;
    in += static_cast<long long>(channel) * in_stride;
    out += static_cast<long long>(channel) * out_stride + y * width + x;

    float sum[lanes];
    for (float& value : sum) value = __half2float(bias[channel]);
    for (int row = 0; row < 3; ++row) {
        const int from = y + row - 1;
        if (from < -above || from >= height + below) continue;
        const __half* line = in + from * width + x;
        float near[lanes + 2];
        near[0] = x > 0 ? __half2float(line[-1]) : 0.0F;
        near[lanes + 1] = x + lanes < width ? __half2float(line[lanes]) : 0.0F;
        if (aligned) {
            const Lanes values = *reinterpret_cast<const Lanes*>(line);
            for (int lane = 0; lane < lanes; ++lane) near[lane + 1] = __half2float(values.value[lane]);
        } else {
            for (int lane = 0; lane < lanes; ++lane) near[lane + 1] = x + lane < width ? __half2float(line[lane]) : 0.0F;
        }
        for (int column = 0; column < 3; ++column) {
            const float weight = __half2float(weights[channel * 9 + row * 3 + column]);
            for (int lane = 0; lane < lanes; ++lane) sum[lane] = fmaf(near[lane + column], weight, sum[lane]);
        }
    }
    if (aligned) {
        Lanes values;
        for (int lane = 0; lane < lanes; ++lane) values.value[lane] = __float2half(sum[lane]);
        *reinterpret_cast<Lanes*>(out) = values;
    } else {
        for (int lane = 0; lane < lanes && x + lane < width; ++lane) out[lane] = __float2half(sum[lane]);
    }
}

// Pixel unshuffle. A block reads the picture rows of `cells` output columns once and hands them out
// through shared memory: every output channel needs only one in `factor` values of a row.
template <int factor, class Source>
__global__ void gather_cells(Source source, Lanes* out, int width, int columns, int out_stride) {
    constexpr int cells = threads * lanes / (factor * factor);  // one output vector per thread
    __shared__ __half shared[factor][cells * factor];
    const int first = blockIdx.x * cells;
    const int row_width = width / factor;
    const int channel = blockIdx.y;
    for (int item = threadIdx.x; item < factor * cells; item += threads) {
        const int cell = item % cells;
        const int line = item / cells;
        const int column = first + cell;
        if (column >= columns) continue;
        const int y = column / row_width * factor + line;
        const int x = column % row_width * factor;
        for (int k = 0; k < factor; ++k) shared[line][cell * factor + k] = source(channel, y, x + k);
    }
    __syncthreads();
    const int at = threadIdx.x % (cells / lanes) * lanes;
    const int part = threadIdx.x / (cells / lanes);  // output channel within the cell
    if (first + at >= out_stride) return;
    Lanes values;
    for (int lane = 0; lane < lanes; ++lane) {
        values.value[lane] = first + at + lane < columns ? shared[part / factor][(at + lane) * factor + part % factor]
                                                         : __float2half(0.0F);
    }
    out[(static_cast<long long>(channel * factor * factor + part) * out_stride + first + at) / lanes] = values;
}

template <int factor, class Source>
cudaError_t gather(Source source, const View& out, cudaStream_t stream) {
    constexpr int cells = threads * lanes / (factor * factor);
    const dim3 grid(static_cast<unsigned>((out.stride + cells - 1) / cells),
                    static_cast<unsigned>(out.channels / (factor * factor)));
    gather_cells<factor><<<grid, threads, 0, stream>>>(
        source, static_cast<Lanes*>(const_cast<void*>(out.data)), out.width * factor, out.height * out.width, out.stride);
    return cudaGetLastError();
}

struct Picture {
    const std::uint8_t* luma;
    const std::uint8_t* chroma;
    int height, width;
    float low;
    __device__ __half operator()(int c, int y, int x) const {
        const int picture = c / 3;
        const int plane = 2 * picture + c % 3 - 1;  // of the chroma
        const int v = c % 3 == 0 ? luma[static_cast<long long>(picture) * height * width + y * width + x]
                                 : chroma[(static_cast<long long>(plane) * (height / 2) + y / 2) * (width / 2) + x / 2];
        return __float2half(static_cast<float>(v) / 255.0F + low);
    }
};

__device__ __forceinline__ int read(const fx::Values& v, int c, long long n) {
    return v.data[n * v.position_step + c * v.channel_step];
}

struct Real {
    fx::Values in;
    int width;
    float unit;
    __device__ __half operator()(int c, int y, int x) const {
        return __float2half(static_cast<float>(read(in, c, y * width + x)) * unit);
    }
};

struct Pad {
    const __half* in;
    int height, width, stride;
    __device__ __half operator()(int c, int y, int x) const {
        return in[static_cast<long long>(c) * stride + min(y, height - 1) * width + min(x, width - 1)];
    }
};

// The same as Real for interleaved integers: a warp reads whole memory lines, 32 channels of one position at a time,
// and each of its threads collects a run of positions of its channel.
constexpr int run_vectors = 2;
__global__ void deinterleave(const fx::Values in, float unit, Lanes* out, int channels, int positions, int stride) {
    const int channel = blockIdx.y * 32 + threadIdx.x % 32;
    if (channel >= channels) return;
    for (int vector = 0; vector < run_vectors; ++vector) {
        const int first = ((blockIdx.x * (threads / 32) + threadIdx.x / 32) * run_vectors + vector) * lanes;
        if (first >= stride) return;
        Lanes values;
        for (int lane = 0; lane < lanes; ++lane) {
            const int n = first + lane;
            values.value[lane] = __float2half(n < positions ? static_cast<float>(read(in, channel, n)) * unit : 0.0F);
        }
        out[(static_cast<long long>(channel) * stride + first) / lanes] = values;
    }
}

// Sources of integers.
struct Shown {
    const __half* in;
    int width, stride, first, each, factor;  // each: channels per picture
    float low;
    __device__ float value(const __half* at) const { return fminf(fmaxf(__half2float(*at) - low, 0.0F), 1.0F); }
    __device__ std::uint8_t operator()(int c, int y, int x) const {
        const __half* plane = in + static_cast<long long>(c / each * 3 + first + c % each) * stride;
        if (factor == 1) return static_cast<std::uint8_t>(value(plane + y * width + x) * 255.0F + 0.5F);
        const __half* cell = plane + (y * width + x) * 2;
        const float sum = value(cell) + value(cell + 1) + value(cell + width) + value(cell + width + 1);
        return static_cast<std::uint8_t>(sum * 0.25F * 255.0F + 0.5F);
    }
};
struct ShownExactly {
    fx::Values in;
    int width, each, shift;
    Bytes how;
    __device__ int value(int c, int n) const {
        const int one = 1 << shift;
        return min(max(read(in, c, n) + (how.centered ? one / 2 : 0), 0), one);
    }
    __device__ std::uint8_t operator()(int c, int y, int x) const {
        const int from = c / each * 3 + how.first + c % each;
        const int n = (y * width + x) * how.factor;
        const int half = 1 << (shift - 1);
        if (how.factor == 1) return static_cast<std::uint8_t>((value(from, n) * 255 + half) >> shift);
        const int sum = value(from, n) + value(from, n + 1) + value(from, n + width) + value(from, n + width + 1);
        return static_cast<std::uint8_t>((sum * 255 + 4 * half) >> (shift + 2));
    }
};
struct Round {
    const __half* in;
    int width, stride, shift;
    __device__ int operator()(int c, int y, int x) const {
        const float v = roundf(__half2float(in[static_cast<long long>(c) * stride + y * width + x]));
        return static_cast<int>(fminf(fmaxf(v, -128.0F), 127.0F)) * (1 << shift);
    }
};
__device__ __forceinline__ int symbol(float value, int step, int mean, float unit) {
    const float v = value / fmaxf(static_cast<float>(step) * unit, 0.5F) - static_cast<float>(mean) * unit;
    return static_cast<int>(fminf(fmaxf(rintf(v), -128.0F), 127.0F));
}
__device__ __forceinline__ bool left_out(const Choice& by, int c, int n) {
    const int index = read(by.indexes, c, n);
    return index == by.skipped || index < by.lowest;
}
struct Chosen {
    const __half* in;
    Choice by;
    int width, stride, channels;
    float unit;
    int groups[4];
    __device__ int operator()(int c, int y, int x) const {
        const int n = y * width + x;
        const int from = groups[2 * (y % 2) + x % 2] * channels + c;
        if (by.indexes.data != nullptr && left_out(by, c, n)) return 0;
        return symbol(__half2float(in[static_cast<long long>(from) * stride + n]), read(by.steps, from, n), read(by.means, c, n), unit);
    }
};
struct Updated {
    const __half* in;
    Choice by;
    int width, stride, channels;
    float unit;
    int groups[4];
    __device__ int operator()(int c, int y, int x) const {
        const int n = y * width + x;
        if (groups[2 * (y % 2) + x % 2] != c / (channels / 4)) return by.before.data != nullptr ? read(by.before, c, n) : 0;
        if (left_out(by, c, n)) return 0;
        return symbol(__half2float(in[static_cast<long long>(c) * stride + n]), read(by.steps, c, n), read(by.means, c, n), unit);
    }
};
struct Rows {
    fx::Values symbols, indexes;
    int width;
    __device__ std::int16_t operator()(int c, int y, int x) const {
        const int n = y * width + x;
        return static_cast<std::int16_t>((read(symbols, c, n) & 255) << 8 | (read(indexes, c, n) & 255));
    }
};
struct Fixed {
    const __half* in;
    int width, stride, channels, first, least, most;
    float one;
    int groups[4];
    __device__ int operator()(int c, int y, int x) const {
        const int from = first + groups[2 * (y % 2) + x % 2] * channels + c;
        const float v = __half2float(in[static_cast<long long>(from) * stride + y * width + x]);
        return min(max(static_cast<int>(rintf(v * one)), least), most);
    }
};
struct Rounded {
    Fixed of;
    float unit;
    __device__ __half operator()(int c, int y, int x) const { return __float2half(static_cast<float>(of(c, y, x)) * unit); }
};
struct Indexed {
    Fixed scales;
    Edges edges;
    __device__ int operator()(int c, int y, int x) const {
        const int scale = scales(c, y, x);
        if (scale <= edges.threshold) return edges.skipped;
        int low = 0, high = edges.count;
        while (low < high) {
            const int middle = (low + high) / 2;
            if (edges.values[middle] <= scale) low = middle + 1;
            else high = middle;
        }
        return low;
    }
};
struct Restored {
    Latent from;
    int channels, width;
    int groups[4];
    __device__ int operator()(int c, int y, int x) const {
        const int n = y * width + x;
        if (groups[2 * (y % 2) + x % 2] != c / (channels / 4)) return from.before.data != nullptr ? read(from.before, c, n) : 0;
        return read(from.symbols, c % from.given, n) * (1 << from.shift) + read(from.means, c % from.given, n);
    }
};
struct RestoredReal {
    Restored latent;
    float unit;
    __device__ __half operator()(int c, int y, int x) const {
        const float v = static_cast<float>(latent(c, y, x)) * unit;
        const auto& steps = latent.from.steps;
        if (steps.data == nullptr) return __float2half(v);
        return __float2half(v * (static_cast<float>(read(steps, c, y * latent.width + x)) * unit));
    }
};
struct Widened {
    const std::uint8_t* in;
    int positions, width;
    bool with_sign;
    __device__ int operator()(int c, int y, int x) const {
        const std::uint8_t v = in[static_cast<long long>(c) * positions + y * width + x];
        return with_sign ? static_cast<std::int8_t>(v) : v;
    }
};
struct Narrowed {
    fx::Values in;
    int width;
    __device__ std::uint8_t operator()(int c, int y, int x) const {
        return static_cast<std::uint8_t>(read(in, c, y * width + x));
    }
};

// Writes integers in the order they lie in memory: planes, or all channels of a position together.
constexpr int store_rounds = 8;
template <class T, class Source>
__global__ void store(Source source, T* out, bool interleaved, int channels, int height, int width) {
    const int positions = height * width;
    const long long count = static_cast<long long>(channels) * positions;
    for (int round = 0; round < store_rounds; ++round) {
        const long long at = (static_cast<long long>(blockIdx.x) * store_rounds + round) * threads + threadIdx.x;
        if (at >= count) return;
        const int n = static_cast<int>(interleaved ? at / channels : at % positions);
        const int c = static_cast<int>(interleaved ? at % channels : at / positions);
        out[at] = source(c, n / width, n % width);
    }
}

template <class T, class Source>
cudaError_t write(Source source, T* out, bool interleaved, int channels, int height, int width, cudaStream_t stream) {
    const auto count = static_cast<long long>(channels) * height * width;
    store<<<static_cast<unsigned>((count + threads * store_rounds - 1) / (threads * store_rounds)), threads, 0, stream>>>(
        source, out, interleaved, channels, height, width);
    return cudaGetLastError();
}

template <class Source>
cudaError_t run(Source source, const View& out, cudaStream_t stream, int columns = 0) {
    if (columns == 0) columns = out.stride;
    const dim3 grid(static_cast<unsigned>((columns + threads * lanes - 1) / (threads * lanes)),
                    static_cast<unsigned>(out.channels));
    fill<<<grid, threads, 0, stream>>>(
        source, static_cast<Lanes*>(const_cast<void*>(out.data)), out.height, out.width, out.stride, columns);
    return cudaGetLastError();
}

}  // namespace

cudaError_t copy_cropped(View in, View out, cudaStream_t stream) {
    return run(Crop{half(in), in.width, in.stride}, out, stream);
}

cudaError_t scale(View in, const void* factors, View out, cudaStream_t stream) {
    return run(Scale{half(in), static_cast<const __half*>(factors), in.width, in.stride}, out, stream);
}

cudaError_t shuffle(View in, View out, int factor, bool clamped, cudaStream_t stream) {
    if (factor == 2) return run(Shuffle<2>{half(in), in.width, in.stride, clamped}, out, stream);
    if (factor == 8) return run(Shuffle<8>{half(in), in.width, in.stride, clamped}, out, stream);
    return cudaErrorInvalidValue;
}

cudaError_t unshuffle(View in, View out, int factor, cudaStream_t stream) {
    const Crop source{half(in), in.width, in.stride};
    if (factor == 2) return gather<2>(source, out, stream);
    if (factor == 8) return gather<8>(source, out, stream);
    return cudaErrorInvalidValue;
}

cudaError_t unfold(View in, View out, int kernel, int step, int padding, cudaStream_t stream) {
    if (kernel == 2) return run(Unfold<2>{half(in), in.height, in.width, in.stride, step, padding}, out, stream);
    if (kernel == 3) return run(Unfold<3>{half(in), in.height, in.width, in.stride, step, padding}, out, stream);
    return cudaErrorInvalidValue;
}

cudaError_t depthwise(View in, const void* weights, const void* bias, View out, int above, int below,
                      cudaStream_t stream) {
    const int spans = (out.width + lanes - 1) / lanes;
    const dim3 grid(static_cast<unsigned>((out.height * spans + threads - 1) / threads),
                    static_cast<unsigned>(out.channels));
    filter3x3<<<grid, threads, 0, stream>>>(
        half(in), static_cast<const __half*>(weights), static_cast<const __half*>(bias),
        const_cast<__half*>(half(out)), out.height, out.width, in.stride, out.stride, above, below);
    return cudaGetLastError();
}

cudaError_t picture(const std::uint8_t* luma, const std::uint8_t* chroma, bool centered, View out, cudaStream_t stream) {
    return run(Picture{luma, chroma, out.height, out.width, centered ? -0.5F : 0.0F}, out, stream);
}

cudaError_t unshuffle_picture(const std::uint8_t* luma, const std::uint8_t* chroma, bool centered, View out, int factor,
                              cudaStream_t stream) {
    const Picture source{luma, chroma, out.height * factor, out.width * factor, centered ? -0.5F : 0.0F};
    if (factor == 2) return gather<2>(source, out, stream);
    if (factor == 8) return gather<8>(source, out, stream);
    return cudaErrorInvalidValue;
}

cudaError_t real(fx::Values in, int shift, View out, cudaStream_t stream) {
    const float unit = 1.0F / static_cast<float>(1 << shift);
    if (in.channel_step != 1) return run(Real{in, out.width, unit}, out, stream);
    const int run_length = threads / 32 * run_vectors * lanes;
    deinterleave<<<dim3(static_cast<unsigned>((out.stride + run_length - 1) / run_length),
                        static_cast<unsigned>((out.channels + 31) / 32)), threads, 0, stream>>>(
        in, unit, static_cast<Lanes*>(const_cast<void*>(out.data)), out.channels, out.height * out.width, out.stride);
    return cudaGetLastError();
}

cudaError_t bytes(View in, const Bytes& how, View out, cudaStream_t stream) {
    return write(Shown{half(in), in.width, in.stride, how.first, out.channels / (in.channels / 3), how.factor,
                       how.centered ? -0.5F : 0.0F},
                 static_cast<std::uint8_t*>(const_cast<void*>(out.data)), false, out.channels, out.height, out.width, stream);
}

cudaError_t bytes(fx::Values in, int channels, int shift, const Bytes& how, View out, cudaStream_t stream) {
    return write(ShownExactly{in, out.width * how.factor, out.channels / (channels / 3), shift, how},
                 static_cast<std::uint8_t*>(const_cast<void*>(out.data)), false, out.channels, out.height, out.width, stream);
}

cudaError_t pad(View in, View out, cudaStream_t stream) {
    return run(Pad{half(in), in.height, in.width, in.stride}, out, stream);
}

cudaError_t round(View in, int shift, fx::Values out, cudaStream_t stream) {
    return write(Round{half(in), in.width, in.stride, shift}, out.data, out.channel_step == 1, in.channels, in.height,
                 in.width, stream);
}

cudaError_t choose(View in, const Choice& by, int channels, fx::Values out, cudaStream_t stream) {
    const auto& g = by.groups;
    return write(Chosen{half(in), by, in.width, in.stride, channels, 1.0F / static_cast<float>(1 << by.shift),
                        {g[0], g[1], g[2], g[3]}},
                 out.data, out.channel_step == 1, channels, in.height, in.width, stream);
}

cudaError_t update(View in, const Choice& by, fx::Values out, cudaStream_t stream) {
    const auto& g = by.groups;
    return write(Updated{half(in), by, in.width, in.stride, in.channels, 1.0F / static_cast<float>(1 << by.shift),
                         {g[0], g[1], g[2], g[3]}},
                 out.data, out.channel_step == 1, in.channels, in.height, in.width, stream);
}

namespace {
Fixed selected(const View& in, const Selection& of, int channels) {
    const auto& g = of.groups;
    return {half(in), in.width, in.stride, channels, of.first, of.least, of.most, static_cast<float>(1 << of.shift),
            {g[0], g[1], g[2], g[3]}};
}
Restored restored(const Latent& from, int channels, int width) {
    const auto& g = from.groups;
    return {from, channels, width, {g[0], g[1], g[2], g[3]}};
}
}  // namespace

cudaError_t fixed(View in, const Selection& of, int channels, fx::Values out, cudaStream_t stream) {
    return write(selected(in, of, channels), out.data, out.channel_step == 1, channels, in.height, in.width, stream);
}

cudaError_t rounded(View in, const Selection& of, View out, cudaStream_t stream) {
    const Rounded source{selected(in, of, out.channels), 1.0F / static_cast<float>(1 << of.shift)};
    if (out.height * out.width % lanes == 0) return run(source, out, stream, out.height * out.width);
    return write(source, static_cast<__half*>(const_cast<void*>(out.data)), false, out.channels, out.height, out.width, stream);
}

cudaError_t index(View in, const Selection& of, const Edges& edges, int channels, fx::Values out, cudaStream_t stream) {
    return write(Indexed{selected(in, of, channels), edges}, out.data, out.channel_step == 1, channels, in.height, in.width,
                 stream);
}

cudaError_t restore(const Latent& from, View out, cudaStream_t stream) {
    return run(RestoredReal{restored(from, out.channels, out.width), 1.0F / static_cast<float>(1 << from.shift)}, out, stream);
}

cudaError_t restore(const Latent& from, int channels, int height, int width, fx::Values out, cudaStream_t stream) {
    return write(restored(from, channels, width), out.data, out.channel_step == 1, channels, height, width, stream);
}

cudaError_t widen(const std::uint8_t* in, bool with_sign, int channels, int height, int width, fx::Values out,
                  cudaStream_t stream) {
    return write(Widened{in, height * width, width, with_sign}, out.data, out.channel_step == 1, channels, height, width, stream);
}

cudaError_t narrow(fx::Values in, int channels, int height, int width, std::uint8_t* out, cudaStream_t stream) {
    return write(Narrowed{in, width}, out, false, channels, height, width, stream);
}

cudaError_t rows(fx::Values symbols, fx::Values indexes, View out, cudaStream_t stream) {
    return write(Rows{symbols, indexes, out.width}, static_cast<std::int16_t*>(const_cast<void*>(out.data)), false,
                 out.channels, out.height, out.width, stream);
}

}  // namespace nvcr::cuda::ops
