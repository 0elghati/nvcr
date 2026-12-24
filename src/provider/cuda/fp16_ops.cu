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

// One block writes `threads * lanes` columns of one channel; columns past the picture get zeros.
template <class Source>
__global__ void fill(Source source, Lanes* out, int height, int width, int stride) {
    const int column = (blockIdx.x * threads + threadIdx.x) * lanes;
    if (column >= stride) return;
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
template <int factor>
__global__ void gather_cells(const __half* in, Lanes* out, int width, int in_stride, int columns, int out_stride) {
    constexpr int cells = threads * lanes / (factor * factor);  // one output vector per thread
    __shared__ __half shared[factor][cells * factor];
    const int first = blockIdx.x * cells;
    const int row_width = width / factor;
    const int channel = blockIdx.y;
    in += static_cast<long long>(channel) * in_stride;
    for (int item = threadIdx.x; item < factor * cells; item += threads) {
        const int cell = item % cells;
        const int line = item / cells;
        const int column = first + cell;
        if (column >= columns) continue;
        const __half* from = in + (column / row_width * factor + line) * width + column % row_width * factor;
        for (int k = 0; k < factor; ++k) shared[line][cell * factor + k] = from[k];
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

template <int factor>
cudaError_t gather(const View& in, const View& out, cudaStream_t stream) {
    constexpr int cells = threads * lanes / (factor * factor);
    const dim3 grid(static_cast<unsigned>((out.stride + cells - 1) / cells), static_cast<unsigned>(in.channels));
    gather_cells<factor><<<grid, threads, 0, stream>>>(
        half(in), static_cast<Lanes*>(const_cast<void*>(out.data)), in.width, in.stride, out.height * out.width,
        out.stride);
    return cudaGetLastError();
}

template <class Source>
cudaError_t run(Source source, const View& out, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>((out.stride + threads * lanes - 1) / (threads * lanes)),
                    static_cast<unsigned>(out.channels));
    fill<<<grid, threads, 0, stream>>>(
        source, static_cast<Lanes*>(const_cast<void*>(out.data)), out.height, out.width, out.stride);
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
    if (factor == 2) return gather<2>(in, out, stream);
    if (factor == 8) return gather<8>(in, out, stream);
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

}  // namespace nvcr::cuda::ops
