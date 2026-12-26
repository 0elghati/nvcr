#include "fx_device.hpp"
#include "fx_ops.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <type_traits>
#include <utility>
#include <vector>

// The operations that nvcr.fx.v2 adds: blocks on bytes, with single-precision numbers between an exact sum and the
// result. Every rounding is written out, since these must not depend on what a compiler makes of an expression.

namespace nvcr::cuda::fx {
namespace {

constexpr unsigned whole_bits = 0x4B400000U;    // of `whole`; with a sum added, the bits of whole + sum
constexpr float whole = 12582912.F;             // 1.5 2^23, around which floats count in ones
constexpr float whole_bytes = whole - 128.F;    // with 0 ... 255 added, its low byte is -128 ... 127
constexpr float whole_wide = whole - 16 * 2032.F, wide_span = 16 * (2047 + 2032) + 15;  // likewise a wide number's sixteenths
constexpr float largest = 1073741824.F;                                                 // int32 number

__device__ __forceinline__ float fused(float a, float b, float c) { return __fmaf_rn(a, b, c); }
// a b + c between 0 and 1.
__device__ __forceinline__ float unit(float a, float b, float c) {
    float r;
    asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
    return r;
}
// The bits of a byte, or of a wide number in sixteenths, from 0 ... 1.
template <bool wide>
__device__ __forceinline__ unsigned small_bits(float v) {
    return __float_as_uint(fused(v, wide ? wide_span : 255.F, wide ? whole_wide : whole_bytes));
}
// c += a b for 16 positions by 8 rows and 32 inputs.
__device__ __forceinline__ void multiply_add(int (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
// c + the products of four signed bytes.
__device__ __forceinline__ int dot(unsigned a, unsigned b, int c) {
#if __CUDA_ARCH__ >= 750
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
#else
    return c;
#endif
}
// The signed 16-bit number of byte I of both words.
template <int I>
__device__ __forceinline__ int joined(unsigned low, unsigned high) {
    int r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(low), "r"(high), "n"(0xcc40 + 0x1111 * I));
    return r;
}
// 1, 2, 4, 8 or 16 neighbouring bytes.
template <int count>
__device__ __forceinline__ void store(void* to, const unsigned (&v)[(count + 3) / 4]) {
    if constexpr (count == 16) *static_cast<uint4*>(to) = make_uint4(v[0], v[1], v[2], v[3]);
    else if constexpr (count == 8) *static_cast<uint2*>(to) = make_uint2(v[0], v[1]);
    else if constexpr (count == 4) *static_cast<unsigned*>(to) = v[0];
    else if constexpr (count == 2) *static_cast<unsigned short*>(to) = static_cast<unsigned short>(v[0]);
    else *static_cast<unsigned char*>(to) = static_cast<unsigned char>(v[0]);
}
template <int count>
__device__ __forceinline__ void load(unsigned (&v)[count / 4], const void* from) {
    if constexpr (count == 16) *reinterpret_cast<uint4*>(v) = *static_cast<const uint4*>(from);
    else if constexpr (count == 8) *reinterpret_cast<uint2*>(v) = *static_cast<const uint2*>(from);
    else v[0] = *static_cast<const unsigned*>(from);
}
__device__ __forceinline__ unsigned low_bytes(unsigned a, unsigned b, unsigned c, unsigned d) {
    return __byte_perm(__byte_perm(a, b, 0x0040), __byte_perm(c, d, 0x0040), 0x5410);
}
__device__ __forceinline__ long long line_of(const Small& s, int position, int channel) {
    return (position >> 3) * s.row + (channel >> 4) * line_bytes + (position & 7) * 16 + (channel & 15);
}
__device__ __forceinline__ long long lower_line_of(const Small& s, int position, int channel) {
    return s.plane + (position >> 3) * (s.row >> 1) + (channel >> 5) * line_bytes + (position & 7) * 16 +
        ((channel & 31) >> 3) * 4;
}
// A byte, or a wide number in sixteenths.
__device__ __forceinline__ int number_at(const Small& s, int position, int channel) {
    const int upper = s.data[line_of(s, position, channel)];
    if (s.plane == 0) return upper;
    const int both = s.data[lower_line_of(s, position, channel) + (channel & 3)];
    return upper * 256 + ((channel & 4) != 0 ? both & 0xF0 : (both & 15) << 4);
}
// Four neighbours, of which the first is a multiple of four.
__device__ __forceinline__ void numbers_at(int (&v)[4], const Small& s, int position, int channel) {
    const unsigned upper = *reinterpret_cast<const unsigned*>(s.data + line_of(s, position, channel));
    unsigned lower = 0;
    if (s.plane != 0) lower = *reinterpret_cast<const unsigned*>(s.data + lower_line_of(s, position, channel)) << ((channel & 4) != 0 ? 0 : 4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int byte = static_cast<signed char>(upper >> 8 * i);
        v[i] = s.plane != 0 ? byte * 256 + static_cast<int>(lower >> 8 * i & 0xF0) : byte;
    }
}

// ---- matrix product -------------------------------------------------------------------------------------------------
// Like the one of fx_ops.cu, but data and weights are one byte each, all weights of a tile of rows stay in shared
// memory, and a thread turns its sums into bytes or adds them to a block's running sum.

constexpr std::array<Split, 7> splits{{{8, 4}, {8, 5}, {4, 2}, {4, 4}, {4, 5}, {2, 4}, {2, 2}}};

// How a block of the kernel is organised: the fastest of those that were tried on a Jetson Orin Nano.
struct Shape {
    int position_tiles;  // of 16 positions, which a warp multiplies at once
    int teams;
    int buffer_inputs;
    int buffers;         // of a team, in a ring
    bool spare;          // whether one of them always rests, which saves a barrier per buffer
    int planes;          // of bytes per input
    int row_floats;      // that belong to a row of weights
    __host__ __device__ constexpr int buffer_bytes() const { return planes * position_tiles * 16 * buffer_inputs; }
    __host__ __device__ constexpr int shared_bytes(int tile_rows, int inputs) const {
        return tile_rows * (inputs + 4 * row_floats) + teams * buffers * buffer_bytes();
    }
    __host__ __device__ constexpr int ahead() const { return spare ? buffers - 1 : buffers; }
};
__host__ __device__ constexpr Shape shape_of(Way way, Split split) {
    return way == Way::curve || way == Way::number ? Shape{2, 3, 128, 2, false, 1, 2}
         : way == Way::wide                        ? Shape{2, 2, 128, 4, true, 1, 3}
         : split.fragments == 4 && split.warps == 2 ? Shape{2, 8, 64, 2, false, 2, 2}
         : Shape{1, split.fragments * split.warps == 4 ? 3 : 4, 128, 2, false, 2, 2};  // four teams would not fit a desktop GPU's shared memory in DCVC-RT's widest layer
}
constexpr bool has_kernel(Split split, Way way) {
    return split.fragments != 4 || split.warps != 2 || way == Way::last || way == Way::number12;
}

struct SmallProductArguments {
    SmallProduct layer;
    Small x, residuals[2], out;
    Values numbers;
    int channels, positions, position_tiles;
    int first_tile[most_blocks + 1];
};

// F fragments of 8 rows per warp, W warps in a team, and G rows to add up.
template <int F, int W, int G, Way way>
__global__ __launch_bounds__(shape_of(way, {F, W}).teams * W * 32) void small_product_kernel(const SmallProductArguments p) {
    constexpr Shape shape = shape_of(way, {F, W});
    constexpr bool curve = way == Way::curve, last_layer = !curve && way != Way::wide;
    constexpr bool numbers = last_layer && way != Way::last;
    constexpr bool keeps = curve && W == 4;  // a row's factor and constant, for which more threads leave no registers
    constexpr int P = shape.position_tiles, B = shape.buffer_inputs, teams = shape.teams, planes = shape.planes;
    constexpr int team_threads = W * 32, buffer_count = shape.buffers;
    constexpr int tile_rows = 8 * F * W, own = 2 * F, count = own / G, words = (count + 3) / 4;
    constexpr int plane_bytes = 16 * B, upper_bytes = P * plane_bytes, buffer_bytes = shape.buffer_bytes();
    extern __shared__ __align__(16) unsigned char shared[];
    const int inputs = p.layer.inputs;
    const int thread = threadIdx.x, team = thread / team_threads, member = thread % team_threads;
    const int warp = member >> 5, lane = thread & 31;
    unsigned char* const weights = shared;
    const int weight_bytes = tile_rows * inputs;
    float* const scaled_rows = reinterpret_cast<float*>(shared + weight_bytes);  // factor and constant
    float* const row_ratios = scaled_rows + 2 * tile_rows;                       // of the first residual
    unsigned char* const buffers = shared + weight_bytes + 4 * shape.row_floats * tile_rows + team * buffer_count * buffer_bytes;
    int tile = p.first_tile[blockIdx.x];
    const int last = p.first_tile[blockIdx.x + 1];

    const auto fetch = [&](int position_tile, int k0, int buffer) {
#pragma unroll
        for (int i = 0; i < upper_bytes / 16; i += team_threads) {
            const int at = member + i;
            if (at >= upper_bytes / 16) continue;
            copy16(buffers + buffer * buffer_bytes + at * 16, p.x.data +
                static_cast<long long>(2 * P * position_tile + at / (B / 2)) * p.x.row + k0 * 8 + at % (B / 2) * 16);
        }
        if constexpr (planes == 2) {
            // The lower bits of 32 channels at one position become bytes.
#pragma unroll
            for (int i = 0; i < upper_bytes / 32; i += team_threads) {
                const int at = member + i, half = at / (B / 4), group = at % (B / 4) / 8;
                if (at >= upper_bytes / 32) continue;
                const uint4 both = *reinterpret_cast<const uint4*>(p.x.data + p.x.plane +
                    static_cast<long long>(2 * P * position_tile + half) * (p.x.row >> 1) + k0 * 4 + at % (B / 4) * 16);
                auto* to = reinterpret_cast<uint4*>(buffers + buffer * buffer_bytes + upper_bytes +
                    (half * (B / 16) + 2 * group) * line_bytes + at % 8 * 16);
                constexpr unsigned low = 0x0F0F0F0FU;
                to[0] = make_uint4(both.x & low, both.x >> 4 & low, both.y & low, both.y >> 4 & low);
                to[line_bytes / 16] = make_uint4(both.z & low, both.z >> 4 & low, both.w & low, both.w >> 4 & low);
            }
        }
    };
    // Eight positions of a thread's outputs: before, what is added to them.
    struct Line {
        unsigned upper[words], both[(words + 1) / 2];
    };
    const auto position_of = [&](int position_tile, int half) { return position_tile * 16 * P + 8 * half + (lane >> 2); };
    const auto ask = [&](Line& to, const Small& from, int n, int first) {
        if constexpr (way == Way::wide) {
            n = min(n, p.positions - 1);
            load<count>(to.upper, from.data + line_of(from, n, first));
            load<4 * ((words + 1) / 2)>(to.both, from.data + lower_line_of(from, n, first));
        }
    };
    // y += ratio times the numbers of word w; after the last of these y is between 0 and 1.
    const auto add = [&](float (&y)[4], const Line& from, int w, const float (&ratio)[4], int first, bool last) {
        const bool second = words == 1 ? (first & 4) != 0 : w % 2 != 0;
        const unsigned l = (second ? from.both[w / 2] : from.both[w / 2] << 4) & 0xF0F0F0F0U, u = from.upper[w];
        const int values[4] = {joined<0>(l, u), joined<1>(l, u), joined<2>(l, u), joined<3>(l, u)};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float value = static_cast<float>(values[i]);
            y[i] = last ? unit(value, ratio[i], y[i]) : fused(value, ratio[i], y[i]);
        }
    };
    // Without a branch before the results leave, so that the compiler can mix the steps of many sums.
    const auto finish = [&](bool two_residuals, const int (&sum)[planes][P][F][4], Line (&line)[2 * P], const Scaled& scaled,
                            const float (&kept)[own][2], int first_row, int position_tile) __attribute__((always_inline)) {
        const int first = first_row / G;
        const float* const own_scaled = scaled_rows + 2 * (first_row % tile_rows);
        float y[2 * P][curve ? count : 1];
        unsigned lower[2 * P];
        Line other[2 * P];
        if (two_residuals) {
#pragma unroll
            for (int half = 0; half < 2 * P; ++half) ask(other[half], p.residuals[1], position_of(position_tile, half), first);
        }
#pragma unroll
        for (int g = 0; g < own / 4; ++g) {  // four rows
            float by[4][2], ratio[2][4];
#pragma unroll
            for (int i = 0; i < 4; i += 2) {
                *reinterpret_cast<float4*>(by[i]) = keeps ? *reinterpret_cast<const float4*>(kept[4 * g + i])
                                                          : *reinterpret_cast<const float4*>(own_scaled + 8 * g + 2 * i);
            }
            if constexpr (way == Way::wide) {
                *reinterpret_cast<float4*>(ratio[0]) = *reinterpret_cast<const float4*>(row_ratios + first_row % tile_rows + 4 * g);
                if (two_residuals) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) ratio[1][i] = p.layer.ratios[first_row + 4 * g + i][1];
                }
            }
#pragma unroll
            for (int half = 0; half < 2 * P; ++half) {
                float v[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const auto s = [&](int plane) { return sum[plane][half >> 1][2 * g + (i >> 1)][2 * (half & 1) + (i & 1)]; };
                    int whole_sum = s(0);
                    if constexpr (planes == 2) whole_sum = (whole_sum << 4) + s(1);
                    if constexpr (way == Way::last) v[i] = unit(__int2float_rn(whole_sum), by[i][0], by[i][1]);
                    else v[i] = fused(last_layer ? __int2float_rn(whole_sum) : __int_as_float(whole_sum), by[i][0], by[i][1]);
                }
                if constexpr (numbers) {
                    int y[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) y[i] = __float2int_rn(fminf(fmaxf(v[i], -largest), largest));
                    const int n = position_of(position_tile, half);
                    if (n < p.positions) {
                        *reinterpret_cast<int4*>(p.numbers.data + n * p.numbers.position_step + first + 4 * g) = make_int4(y[0], y[1], y[2], y[3]);
                    }
                    continue;
                }
                unsigned u[4]{};
                if constexpr (curve) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int j = 4 * g + i;
                        const float size = fabsf(v[i]);
                        float t = unit(size, p.layer.slope, 1.F);
                        t = __fmul_rn(t, t);
                        const float z = fused(size, fused(-t, t, 1.F), v[i]);
                        y[half][j / G] = j % G == 0 ? z : __fadd_rn(y[half][j / G], z);
                    }
                    if ((g + 1) % G == 0 || g + 1 == own / 4) {
                        const int from = g / G * 4;
#pragma unroll
                        for (int i = 0; i < 4 && from + i < count; ++i) {
                            u[i] = small_bits<false>(unit(y[half][from + i], scaled.factor, scaled.constant));
                        }
                        line[half].upper[g / G] = low_bytes(u[0], u[1], u[2], u[3]);
                    }
                } else if constexpr (last_layer) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) u[i] = small_bits<false>(v[i]);
                    line[half].upper[g] = low_bytes(u[0], u[1], u[2], u[3]);
                } else {
                    add(v, line[half], g, ratio[0], first, !two_residuals);
                    if (two_residuals) add(v, other[half], g, ratio[1], first, true);
#pragma unroll
                    for (int i = 0; i < 4; ++i) u[i] = small_bits<true>(v[i]);
                    unsigned some;
                    split(u, some, line[half].upper[g]);
                    if (words == 1 || g % 2 == 0) lower[half] = some;
                    else line[half].both[g / 2] = (lower[half] >> 4 & 0x0F0F0F0FU) | (some & 0xF0F0F0F0U);
                }
            }
        }
#pragma unroll
        for (int half = 0; half < 2 * P && !numbers; ++half) {
            const int n = position_of(position_tile, half);
            if (n >= p.positions) continue;
            store<count>(p.out.data + line_of(p.out, n, first), line[half].upper);
            if constexpr (way == Way::wide) {
                const long long lower_at = lower_line_of(p.out, n, first);
                if constexpr (words == 1) {
                    // Two threads share four bytes; the first one writes them.
                    const unsigned other = __shfl_xor_sync(3U << (lane & ~1), lower[half], 1);
                    const unsigned both[1] = {(lower[half] >> 4 & 0x0F0F0F0FU) | (other & 0xF0F0F0F0U)};
                    if ((lane & 1) == 0) store<4>(p.out.data + lower_at, both);
                } else {
                    store<2 * words>(p.out.data + lower_at, line[half].both);
                }
            }
        }
    };

    while (tile < last) {
        // Tiles of positions count from the first position; all of these share their weights.
        const int row_tile = tile / p.position_tiles;
        const int skipped = row_tile * p.position_tiles;
        const int end = min(last - skipped, p.position_tiles);
        const int first_row = row_tile * tile_rows + warp * 8 * F + (lane & 3) * own;
        // Or its rows only fill the tile. Threads that write a word together must agree on that.
        const bool any = (words == 1 ? first_row - (lane & 1) * own : first_row) / G < p.channels;
        const Scaled scaled = curve ? p.layer.scales[first_row / 16] : Scaled{};
        const std::int8_t* const from = p.layer.weights + static_cast<long long>(row_tile) * weight_bytes;
        for (int i = thread * 16; i < weight_bytes; i += teams * team_threads * 16) copy16(weights + i, from + i);
        for (int i = thread; i < tile_rows / 2; i += teams * team_threads) {
            copy16(scaled_rows + 4 * i, p.layer.rows + row_tile * tile_rows + 2 * i);
        }
        if (way == Way::wide && thread < tile_rows) row_ratios[thread] = p.layer.ratios[row_tile * tile_rows + thread][0];
        end_copies();
        int now = tile - skipped + team;
        // One buffer is multiplied while others fill with what comes next.
        int next = now, next_input = 0;
        const auto prefetch = [&](int buffer) {
            if (next < end) fetch(next, next_input, buffer);
            end_copies();
            next_input += B;
            if (next_input >= inputs) {
                next_input = 0;
                next += teams;
            }
        };
#pragma unroll
        for (int i = 0; i < shape.ahead(); ++i) prefetch(i);
        wait_for_copies();
        __syncthreads();
        float kept[own][2]{};
        if constexpr (keeps) {
#pragma unroll
            for (int j = 0; j < own; j += 2) {
                *reinterpret_cast<float4*>(kept[j]) = *reinterpret_cast<const float4*>(scaled_rows + 2 * (first_row % tile_rows + j));
            }
        }
        int buffer = 0;
        for (; now < end; now += teams) {
            // The running sum arrives during the products.
            Line line[2 * P]{};
            if (way == Way::wide && p.residuals[0].data != nullptr && any) {
#pragma unroll
                for (int half = 0; half < 2 * P; ++half) ask(line[half], p.residuals[0], position_of(now, half), first_row);
            }
            int sum[planes][P][F][4];
#pragma unroll
            for (int i = 0; i < planes * P * F * 4; ++i) {
                sum[i / (P * F * 4)][i / (F * 4) % P][i / 4 % F][i % 4] = last_layer ? 0 : static_cast<int>(whole_bits);
            }
            for (int k0 = 0; k0 < inputs; k0 += B) {
                // Once a team has met here, this buffer is full, and nobody reads the one before it any more.
                wait_for_earlier_copies<shape.ahead() - 1>();
                meet<team_threads>(team);
                const int corner = ((lane >> 3) & 1) * line_bytes + (lane & 7) * 16;  // of the matrices a lane loads
                const unsigned char* const x = buffers + buffer * buffer_bytes +
                    (((lane >> 3) & 1) * (B / 16) + (lane >> 4)) * line_bytes + (lane & 7) * 16;
                const unsigned char* const w = weights + (warp * F + (lane >> 4)) * 8 * inputs + corner + k0 * 8;
                for (int k = 0; k < min(B, inputs - k0); k += 32) {
                    unsigned a[planes][P][4];
#pragma unroll
                    for (int i = 0; i < planes * P; ++i) load_matrices(a[i / P][i % P], x + i * plane_bytes + k * 8);
#pragma unroll
                    for (int f = 0; f < F; f += 2) {
                        unsigned b[4];
                        load_matrices(b, w + 8 * f * inputs + k * 8);
#pragma unroll
                        for (int i = 0; i < planes * P; ++i) {
                            multiply_add(sum[i / P][i % P][f], a[i / P][i % P], b[0], b[1]);
                            multiply_add(sum[i / P][i % P][f + 1], a[i / P][i % P], b[2], b[3]);
                        }
                    }
                }
                if (!shape.spare) meet<team_threads>(team);  // nobody reads this buffer any more either
                prefetch(!shape.spare ? buffer : buffer == 0 ? buffer_count - 1 : buffer - 1);
                buffer = buffer + 1 == buffer_count ? 0 : buffer + 1;
            }
            if (!any) continue;
            if (way == Way::wide && p.residuals[1].data != nullptr) finish(true, sum, line, scaled, kept, first_row, now);
            else finish(false, sum, line, scaled, kept, first_row, now);
        }
        wait_for_copies();
        __syncthreads();  // every team is done with these weights
        tile = skipped + end;
    }
}

template <class Call>
cudaError_t with_small_kernel(Split split, int group, Way way, Call&& f) {
    const auto of = [&](auto fragments, auto warps) {
        constexpr int F = decltype(fragments)::value, W = decltype(warps)::value;
        if (way == Way::last) return f(small_product_kernel<F, W, 1, Way::last>);
        if (way == Way::number12) return f(small_product_kernel<F, W, 1, Way::number12>);
        if constexpr (!has_kernel({F, W}, Way::curve)) return cudaErrorInvalidValue;
        else if (way == Way::wide) return f(small_product_kernel<F, W, 1, Way::wide>);
        else if (way == Way::number) return f(small_product_kernel<F, W, 1, Way::number>);
        else return group == 1 ? f(small_product_kernel<F, W, 1, Way::curve>)
             : group == 2 ? f(small_product_kernel<F, W, 2, Way::curve>) : f(small_product_kernel<F, W, 4, Way::curve>);
    };
    constexpr std::integral_constant<int, 2> two{};
    constexpr std::integral_constant<int, 4> four{};
    constexpr std::integral_constant<int, 5> five{};
    constexpr std::integral_constant<int, 8> eight{};
    if (split.warps == 5) return split.fragments == 8 ? of(eight, five) : of(four, five);
    if (split.warps == 2) return split.fragments == 4 ? of(four, two) : of(two, two);
    return split.fragments == 8 ? of(eight, four) : split.fragments == 4 ? of(four, four) : of(two, four);
}

// ---- depthwise filter -----------------------------------------------------------------------------------------------
// A block filters some rows of a run of columns: it collects them and what surrounds them in shared memory, each warp
// slides along its row with 128 channels, four per thread, and the results leave in whole lines.

constexpr int filter_rows = 4;
constexpr int filter_columns = 24;  // whole lines, and a multiple of the three columns that take turns
constexpr int filter_channels = 128;

struct SmallDepthwiseArguments {
    const SmallFilter* filters;
    const std::int8_t* outside;
    Small x, out;
    int channels, height, width;
};

__global__ __launch_bounds__(filter_rows * 32) void small_depthwise_kernel(const SmallDepthwiseArguments p) {
    __shared__ __align__(16) unsigned char in[filter_rows + 2][filter_columns + 2][filter_channels];
    __shared__ __align__(16) unsigned char out[filter_rows][filter_columns][filter_channels];
    const int left = blockIdx.x * filter_columns, top = blockIdx.y * filter_rows, bottom = blockIdx.z * filter_channels;
    const int thread = threadIdx.x, lane = thread & 31, warp = thread >> 5;
    constexpr int parts = filter_channels / line_channels;

    constexpr int pieces = (filter_rows + 2) * (filter_columns + 2) * parts;  // of one position by 16 channels
    for (int i = thread; i < pieces; i += filter_rows * 32) {
        const int column = i % (filter_columns + 2), part = i / (filter_columns + 2) % parts;
        const int row = i / ((filter_columns + 2) * parts);
        const int x = left + column - 1, y = top + row - 1, c = bottom + part * line_channels;
        if (c >= p.channels) continue;
        unsigned char* const to = &in[row][column][part * line_channels];
        if (x < 0 || x >= p.width || y < 0 || y >= p.height) {
            *reinterpret_cast<uint4*>(to) = *reinterpret_cast<const uint4*>(p.outside + c);
        } else {
            copy16(to, p.x.data + line_of(p.x, y * p.width + x, c));
        }
    }
    wait_for_copies();
    __syncthreads();

    const int channel = bottom + 4 * lane;
    if (channel < p.channels) {
        unsigned w[4][3];
        float factor[4], constant[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const SmallFilter& filter = p.filters[channel + i];
#pragma unroll
            for (int k = 0; k < 3; ++k) w[i][k] = *reinterpret_cast<const unsigned*>(filter.weights[k]);
            factor[i] = filter.scaled.factor;
            constant[i] = filter.scaled.constant;
        }
        // The three rows of a column, channel by channel.
        const auto collect = [&](unsigned (&to)[4], int column) {
            const auto word = [&](int row) { return *reinterpret_cast<const unsigned*>(&in[warp + row][column][4 * lane]); };
            const unsigned a = word(0), b = word(1), c = word(2);
            const unsigned low = __byte_perm(a, b, 0x5140), high = __byte_perm(a, b, 0x7362);
            to[0] = __byte_perm(low, c, 0x0410);
            to[1] = __byte_perm(low, c, 0x0532);
            to[2] = __byte_perm(high, c, 0x0610);
            to[3] = __byte_perm(high, c, 0x0732);
        };
        unsigned columns[3][4];
        collect(columns[0], 0);
        collect(columns[1], 1);
        for (int x = 0; x < filter_columns; x += 3) {
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                collect(columns[(k + 2) % 3], x + k + 2);
                unsigned u[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int sum = static_cast<int>(whole_bits);
#pragma unroll
                    for (int j = 0; j < 3; ++j) sum = dot(w[i][j], columns[(k + j) % 3][i], sum);
                    u[i] = small_bits<false>(unit(__int_as_float(sum), factor[i], constant[i]));
                }
                *reinterpret_cast<unsigned*>(&out[warp][x + k][4 * lane]) = low_bytes(u[0], u[1], u[2], u[3]);
            }
        }
    }
    __syncthreads();

    for (int i = thread; i < filter_rows * filter_columns * parts; i += filter_rows * 32) {
        const int column = i % filter_columns, part = i / filter_columns % parts, row = i / (filter_columns * parts);
        const int x = left + column, y = top + row, c = bottom + part * line_channels;
        if (c >= p.channels || x >= p.width || y >= p.height) continue;
        *reinterpret_cast<uint4*>(p.out.data + line_of(p.out, y * p.width + x, c)) =
            *reinterpret_cast<const uint4*>(&out[row][column][part * line_channels]);
    }
}

// ---- conversion -----------------------------------------------------------------------------------------------------
// A warp writes 8 positions by 32 channels at a time.

// Each source gives four neighbouring channels at position n, which is column x of row y: bytes, or sixteenths of wide
// numbers.

constexpr int convert_warps = 8;
constexpr int convert_rounds = 4;  // per warp

struct Shrink {
    Values in;
    const Scaled* scaled;
    int channels;
    template <bool wide>
    __device__ void read(unsigned (&u)[4], int c, int n, int, int, bool& bad) const {
        const int* const from = in.data + n * in.position_step;
        int values[4]{};
        if (in.channel_step == 1 && c + 4 <= channels) *reinterpret_cast<int4*>(values) = *reinterpret_cast<const int4*>(from + c);
        else for (int i = 0; i < 4 && c + i < channels; ++i) values[i] = from[(c + i) * in.channel_step];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (scaled == nullptr) {
                bad |= c + i < channels && (values[i] < (wide ? -2032 : -128) || values[i] > (wide ? 2047 : 127));
                u[i] = static_cast<unsigned>(values[i]) << (wide ? 4 : 0);
                continue;
            }
            const Scaled by = c + i < channels ? scaled[c + i] : Scaled{};
            u[i] = small_bits<wide>(unit(static_cast<float>(values[i]), by.factor, by.constant));
        }
    }
};
struct SmallCrop {
    Small in;
    int width;
    template <bool wide>
    __device__ void read(unsigned (&u)[4], int c, int, int y, int x, bool&) const {
        int v[4];
        numbers_at(v, in, y * width + x, c);
#pragma unroll
        for (int i = 0; i < 4; ++i) u[i] = static_cast<unsigned>(!wide && in.plane != 0 ? v[i] >> 8 : v[i]);
    }
};
struct SmallRescale {
    Small in;
    const Scaled* scaled;
    int channels;
    template <bool wide>
    __device__ void read(unsigned (&u)[4], int c, int n, int, int, bool&) const {
        int v[4];
        numbers_at(v, in, n, c);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const Scaled by = c + i < channels ? scaled[c + i] : Scaled{};
            u[i] = small_bits<wide>(unit(static_cast<float>(v[i]), by.factor, by.constant));
        }
    }
};
struct SmallShuffle {
    Small in;
    int width, factor;
    template <bool wide>
    __device__ void read(unsigned (&u)[4], int c, int, int y, int x, bool&) const {
        const int row = y / factor, column = x / factor, n = row * width + column;
        const int cell = (y - row * factor) * factor + x - column * factor;
#pragma unroll
        for (int i = 0; i < 4; ++i) u[i] = static_cast<unsigned>(number_at(in, n, (c + i) * factor * factor + cell));
    }
};
struct SmallUnfold {
    Small in;
    const int* outside;
    int channels, height, width, kernel, stride, padding;
    template <bool wide>
    __device__ void read(unsigned (&u)[4], int c, int, int y, int x, bool&) const {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int from = (c + i) / (kernel * kernel), cell = c + i - from * kernel * kernel;
            const int row = y * stride - padding + cell / kernel, column = x * stride - padding + cell % kernel;
            const bool inside = row >= 0 && row < height && column >= 0 && column < width;
            u[i] = from >= channels ? 0U
                 : static_cast<unsigned>(inside ? number_at(in, row * width + column, from) : outside[from] * (wide ? 16 : 1));
        }
    }
};

template <class Source, bool wide>
__global__ void convert_kernel(const Source source, const Small out, int channels, int positions, int width, unsigned* failed) {
    const int lane = threadIdx.x & 31, groups = (channels + small_channels - 1) / small_channels;
    const int rounds = (positions + line_positions - 1) / line_positions * groups;
    const int begin = (blockIdx.x * convert_warps + (threadIdx.x >> 5)) * convert_rounds;
    bool bad = false;
    for (int round = begin; round < min(begin + convert_rounds, rounds); ++round) {
        const int n = round / groups * line_positions + (lane >> 2), c = round % groups * small_channels + 8 * (lane & 3);
        if (n >= positions) continue;
        const int y = n / width;
        unsigned upper[2]{}, lower[2]{};
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            if (c + 4 * k >= channels) continue;
            unsigned u[4];
            source.template read<wide>(u, c + 4 * k, n, y, n - y * width, bad);
            if (wide) split(u, lower[k], upper[k]);
            else upper[k] = low_bytes(u[0], u[1], u[2], u[3]);
        }
        store<8>(out.data + line_of(out, n, c), upper);
        if (wide) {
            const unsigned both[1] = {(lower[0] >> 4 & 0x0F0F0F0FU) | (lower[1] & 0xF0F0F0F0U)};
            store<4>(out.data + lower_line_of(out, n, c), both);
        }
    }
    if (bad) atomicOr(failed, 1U);
}

template <class Source>
cudaError_t convert(const Source& source, Small out, int channels, int positions, int width, const Run& run) {
    const int rounds = (positions + line_positions - 1) / line_positions * ((channels + small_channels - 1) / small_channels);
    const int blocks = (rounds + convert_warps * convert_rounds - 1) / (convert_warps * convert_rounds);
    const auto kernel = out.plane != 0 ? convert_kernel<Source, true> : convert_kernel<Source, false>;
    kernel<<<blocks, convert_warps * 32, 0, run.stream>>>(source, out, channels, positions, width, run.failed);
    return cudaGetLastError();
}

// ---- pictures -------------------------------------------------------------------------------------------------------
// A thread moves the 16 / factor rows of factor pixels that 16 channels of one position are.

constexpr int pixel_threads = 256;
constexpr int pixel_rounds = 4;

template <int factor>
__global__ void pixels_kernel(const Small in, const int* starts, int count, int height, int width, unsigned char* out) {
    constexpr int parts = factor * factor / 16, rows = 16 / factor;
    const long long positions = static_cast<long long>(height) * width;
    for (int round = 0; round < pixel_rounds; ++round) {
        const long long at = (static_cast<long long>(blockIdx.x) * pixel_rounds + round) * pixel_threads + threadIdx.x;
        const int n = static_cast<int>(at % positions), part = static_cast<int>(at / positions);
        if (part >= count * parts) break;
        const int c = starts[part / parts] + part % parts * 16, y = n / width, x = n - y * width;
        unsigned v[4];
        load<16>(v, in.data + line_of(in, n, c));
        for (unsigned& four : v) four ^= 0x80808080U;
        unsigned char* const to = out + (part / parts * height + y) * factor * factor * static_cast<long long>(width) + x * factor;
#pragma unroll
        for (int row = 0; row < rows; ++row) {
            unsigned some[factor / 4];
#pragma unroll
            for (int i = 0; i < factor / 4; ++i) some[i] = v[row * factor / 4 + i];
            store<factor>(to + (part % parts * rows + row) * factor * width, some);
        }
    }
}

// Where the pixels come from: `count` of them that lie next to each other, as bytes.
struct PictureBytes {
    const unsigned char* data;
    template <int count>
    __device__ void read(unsigned (&v)[count / 4], int plane, long long plane_pixels, long long at, bool&) const {
        load<count>(v, data + plane * plane_pixels + at);
    }
};
struct PictureValues {
    Values in;
    template <int count>
    __device__ void read(unsigned (&v)[count / 4], int plane, long long, long long at, bool& bad) const {
        for (int i = 0; i < count; ++i) {
            const int value = in.data[(at + i) * in.position_step + plane * in.channel_step];
            bad |= value < 0 || value > 255;
            v[i / 4] = (i % 4 == 0 ? 0U : v[i / 4]) | static_cast<unsigned>(value & 255) << 8 * (i % 4);
        }
    }
};

template <int factor, class Source>
__global__ void from_pixels_kernel(const Source in, int count, int height, int width, const Small out, unsigned* failed) {
    constexpr int parts = factor * factor / 16, rows = 16 / factor;
    const long long positions = static_cast<long long>(height) * width, line = factor * static_cast<long long>(width);
    bool bad = false;
    for (int round = 0; round < pixel_rounds; ++round) {
        const long long at = (static_cast<long long>(blockIdx.x) * pixel_rounds + round) * pixel_threads + threadIdx.x;
        const int n = static_cast<int>(at % positions), part = static_cast<int>(at / positions);
        if (part >= count * parts) break;
        const int y = n / width, x = n - y * width;
        unsigned v[4];
#pragma unroll
        for (int row = 0; row < rows; ++row) {
            unsigned some[factor / 4];
            in.template read<factor>(some, part / parts, positions * factor * factor,
                                     (y * factor + part % parts * rows + row) * line + x * factor, bad);
#pragma unroll
            for (int i = 0; i < factor / 4; ++i) v[row * factor / 4 + i] = some[i] ^ 0x80808080U;
        }
        store<16>(out.data + line_of(out, n, part * 16), v);
    }
    if (bad) atomicOr(failed, 1U);
}

}  // namespace

// What a warp loads costs as much as the products that use it, so the more of them the better. Five warps leave the four
// schedulers of a core unevenly busy, and small tiles of rows load everything else more often.
Split split_rows(int rows, int inputs, Way way, int shared_bytes) {
    Split best{0, 0};
    double least = 0;
    for (const Split split : splits) {
        if (!has_kernel(split, way)) continue;
        const Shape shape = shape_of(way, split);
        const int tile = split.rows(), a = shape.planes * shape.position_tiles, b = split.fragments;
        const double cost = (rows + tile - 1) / tile * tile * (1.0 + (a + b / 2.0) / (a * b)) *
            (split.warps == 5 ? 1.07 : tile < 64 ? 1.7 : 1.0);
        if (shape.shared_bytes(tile, inputs) > shared_bytes || (best.fragments != 0 && cost >= least)) continue;
        best = split;
        least = cost;
    }
    return best;
}

cudaError_t prepare_small(int shared_bytes) {
    for (const Split split : splits) {
        for (const auto& kind : std::array<std::pair<Way, int>, 7>{{{Way::wide, 1}, {Way::last, 1}, {Way::number, 1},
                                                                   {Way::number12, 1}, {Way::curve, 1}, {Way::curve, 2},
                                                                   {Way::curve, 4}}}) {
            if (!has_kernel(split, kind.first)) continue;
            const auto status = with_small_kernel(split, kind.second, kind.first, [&](auto kernel) {
                return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes);
            });
            if (status != cudaSuccess) return status;
        }
    }
    return cudaSuccess;
}

cudaError_t product(const SmallProduct& layer, Small x, const Small (&residuals)[2], Small out, Values numbers, int channels,
                    int positions, const Run& run) {
    const Shape shape = shape_of(layer.way, layer.split);
    const int tile = 16 * shape.position_tiles;
    SmallProductArguments p{layer, x, {residuals[0], residuals[1]}, out, numbers, channels, positions, (positions + tile - 1) / tile, {}};
    static thread_local std::map<std::array<int, 4>, std::vector<int>> splits;
    auto& first = splits[{layer.row_tiles, p.position_tiles, run.cores, shape.teams}];
    if (first.empty()) first = spread(layer.row_tiles, p.position_tiles, std::min(run.cores, most_blocks), shape.teams);
    std::copy(first.begin(), first.end(), p.first_tile);
    return with_small_kernel(layer.split, layer.group, layer.way, [&](auto kernel) {
        kernel<<<static_cast<unsigned>(first.size() - 1U), shape.teams * layer.split.warps * 32,
                 shape.shared_bytes(layer.split.rows(), layer.inputs), run.stream>>>(p);
        return cudaGetLastError();
    });
}

cudaError_t depthwise(const SmallFilter* filters, const std::int8_t* outside, Small x, Small out, int channels, int height,
                      int width, const Run& run) {
    const auto parts = [](int whole, int part) { return static_cast<unsigned>((whole + part - 1) / part); };
    small_depthwise_kernel<<<dim3(parts(width, filter_columns), parts(height, filter_rows), parts(channels, filter_channels)),
                             filter_rows * 32, 0, run.stream>>>({filters, outside, x, out, channels, height, width});
    return cudaGetLastError();
}

cudaError_t pixels(Small in, const int* starts, int count, int factor, int height, int width, unsigned char* out,
                   const Run& run) {
    const auto kernel = factor == 4 ? pixels_kernel<4> : factor == 8 ? pixels_kernel<8> : pixels_kernel<16>;
    constexpr long long per_block = pixel_threads * pixel_rounds;
    const long long chunks = static_cast<long long>(count) * (factor * factor / 16) * height * width;
    kernel<<<static_cast<unsigned>((chunks + per_block - 1) / per_block), pixel_threads, 0, run.stream>>>(
        in, starts, count, height, width, out);
    return cudaGetLastError();
}

cudaError_t from_pixels(const unsigned char* pictures, Values values, int count, int factor, int height, int width, Small out,
                        const Run& run) {
    constexpr long long per_block = pixel_threads * pixel_rounds;
    const auto blocks = static_cast<unsigned>((static_cast<long long>(count) * (factor * factor / 16) * height * width + per_block - 1) / per_block);
    const auto start = [&](auto source) {
        using Source = decltype(source);
        const auto kernel = factor == 4 ? from_pixels_kernel<4, Source> : factor == 8 ? from_pixels_kernel<8, Source>
                                                                                      : from_pixels_kernel<16, Source>;
        kernel<<<blocks, pixel_threads, 0, run.stream>>>(source, count, height, width, out, run.failed);
        return cudaGetLastError();
    };
    return pictures != nullptr ? start(PictureBytes{pictures}) : start(PictureValues{values});
}

cudaError_t shrink(const Scaled* scaled, Values in, Small out, int channels, int positions, const Run& run) {
    return convert(Shrink{in, scaled, channels}, out, channels, positions, positions, run);
}

cudaError_t rescale(const Scaled* scaled, Small in, Small out, int channels, int positions, const Run& run) {
    return convert(SmallRescale{in, scaled, channels}, out, channels, positions, positions, run);
}
cudaError_t crop(Small in, int in_width, Small out, int channels, int positions, int width, const Run& run) {
    return convert(SmallCrop{in, in_width}, out, channels, positions, width, run);
}
cudaError_t shuffle(Small in, int in_width, int factor, Small out, int channels, int positions, int width, const Run& run) {
    return convert(SmallShuffle{in, in_width, factor}, out, channels, positions, width, run);
}
cudaError_t unfold(Small in, const std::int32_t* outside, int in_height, int in_width, int kernel, int stride, int padding,
                   Small out, int channels, int positions, int width, const Run& run) {
    return convert(SmallUnfold{in, outside, channels / (kernel * kernel), in_height, in_width, kernel, stride, padding}, out,
                   channels, positions, width, run);
}

}  // namespace nvcr::cuda::fx
