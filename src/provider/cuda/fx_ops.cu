#include "fx_device.hpp"
#include "fx_ops.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <map>
#include <vector>

namespace nvcr::cuda::fx {
namespace {

constexpr int stored_max = 1 << 30;
constexpr int row_limit = (1 << 29) - 1;
constexpr int digit_max = 32639;
constexpr int digit_offset = 32896;  // digit_max + this is 65535

// ---- matrix product -------------------------------------------------------------------------------------------------
// One block per core works on tiles of 16 positions by 32 F rows. The weights of its rows stay in shared memory while
// four teams of four warps go through the positions: when one team finishes its results, the others keep the tensor
// cores busy. A 16-bit product is four products of bytes, added up in three planes.

constexpr int teams = 4;
constexpr int tile_positions = 16;
constexpr int buffer_inputs = 128;                                      // of one of a team's two buffers,
constexpr int buffer_bytes = 2 * tile_positions * buffer_inputs;        // which hold both planes

struct ProductArguments {
    Product layer;
    Digits x;
    Values residuals[2];
    Target out;
    int position_tiles;
    unsigned* failed;
    int first_tile[most_blocks + 1];  // of each block, and the end
};

// c += a b for 16 positions by 8 rows and 32 inputs.
__device__ __forceinline__ void multiply_add(int (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

// The digits of round(y / 2^shift) as the unsigned number the planes hold: 257 ... 65535.
__device__ __forceinline__ unsigned digit_pair(int y, int shift) {
    const int rounded = (y + ((1 << shift) >> 1)) >> shift;  // without the offset: shifted left, it can leave 32 bits
    return static_cast<unsigned>(min(max(rounded, -digit_max), digit_max) + digit_offset);
}

// F fragments of 8 rows per warp; G neighbouring rows are added up. `rare` includes what few layers need, for which
// there are no registers to spare: shifts below 8 and range checks. Loops over a thread's results are unrolled so that
// nothing leaves the registers.
template <int F, int G, int planes, bool rare>
__global__ void product_kernel(const ProductArguments p) {
    constexpr int tile_rows = 32 * F;
    constexpr int own = 2 * F;       // neighbouring rows a thread finishes for each of two positions,
    constexpr int count = own / G;   // and the results they make
    extern __shared__ __align__(16) unsigned char shared[];
    const int inputs = p.layer.inputs;
    const int thread = threadIdx.x;
    const int team = thread / team_threads;
    const int member = thread % team_threads;
    const int warp = member >> 5;
    const int lane = thread & 31;
    const bool resident = p.layer.part == inputs;
    unsigned char* const weights = shared;
    // All weights of a tile of rows, or two parts of them: one is multiplied while the other one fills.
    const int part_bytes = planes * tile_rows * p.layer.part;
    unsigned char* const buffers = shared + (resident ? 1 : 2) * part_bytes + team * 2 * buffer_bytes;
    int tile = p.first_tile[blockIdx.x];
    const int last = p.first_tile[blockIdx.x + 1];
    bool failed = false;

    // The weights of a tile of rows and `width` inputs from k0 on, as they will lie in shared memory.
    const auto fetch_weights = [&](int row_tile, int k0, int width, unsigned char* to) {
        const std::int8_t* from = p.layer.weights + (static_cast<long long>(row_tile) * inputs + k0) * planes * tile_rows;
        for (int i = thread * 16; i < planes * tile_rows * width; i += 512 * 16) copy16(to + i, from + i);
    };
    // The digits of a tile of positions and buffer_inputs inputs from k0 on.
    const auto fetch = [&](int position_tile, int k0, int buffer) {
        const unsigned char* from = p.x.data + static_cast<long long>(2 * position_tile + (member >> 6)) * p.x.row +
            k0 * line_positions + (member & 63) * 16;
        unsigned char* const to = buffers + buffer * buffer_bytes + member * 16;
        copy16(to, from);
        copy16(to + buffer_bytes / 2, from + p.x.plane);
    };
    // Adds the products of `width` inputs, whose weights start at input w0 of shared weights `pitch` inputs wide.
    const auto multiply = [&](int (&sum)[3][F][4], int buffer, int width, const unsigned char* from, int w0, int pitch) {
        const unsigned char* const x = buffers + buffer * buffer_bytes +
            (((lane >> 3) & 1) * (buffer_inputs / 16) + (lane >> 4)) * line_bytes + (lane & 7) * 16;
        const unsigned char* const w = from +
            ((warp * F + (lane >> 4)) * (pitch / 16) + ((lane >> 3) & 1)) * line_bytes + (lane & 7) * 16 +
            w0 * line_positions;
        for (int k = 0; k < width; k += 32) {
            unsigned a[2][4];
            load_matrices(a[0], x + k * line_positions);
            load_matrices(a[1], x + buffer_bytes / 2 + k * line_positions);
#pragma unroll
            for (int plane = 2 - planes; plane < 2; ++plane) {
#pragma unroll
                for (int f = 0; f < F; f += 2) {
                    unsigned b[4];
                    load_matrices(b, w + ((plane + planes - 2) * tile_rows + 8 * f) * pitch + k * line_positions);
                    multiply_add(sum[plane][f], a[0], b[0], b[1]);
                    multiply_add(sum[plane][f + 1], a[0], b[2], b[3]);
                    multiply_add(sum[plane + 1][f], a[1], b[0], b[1]);
                    multiply_add(sum[plane + 1][f + 1], a[1], b[2], b[3]);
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
        const int first = first_row / G;
        int low[own], high[own], shift[own];
#pragma unroll
        for (int j = 0; j < own; ++j) {
            const int4 row = *reinterpret_cast<const int4*>(p.layer.rows + first_row + j);
            high[j] = row.x;
            low[j] = row.y;
            shift[j] = row.z;
        }
        // Row j of this thread is entry (j & 1) of its fragment j >> 1; the second position's entries follow by two.
        const auto begin = [&](int (&sum)[3][F][4]) {
#pragma unroll
            for (int j = 0; j < own; ++j) {
#pragma unroll
                for (int second = 0; second < 2; ++second) {
                    sum[0][j >> 1][2 * second + (j & 1)] = low[j];
                    sum[1][j >> 1][2 * second + (j & 1)] = high[j];
                    sum[2][j >> 1][2 * second + (j & 1)] = 0;
                }
            }
        };
        const auto finish = [&](const int (&sum)[3][F][4], int position_tile) {
            if (first >= p.out.channels) return;  // rows that only fill up the tile
            const int position = position_tile * tile_positions + (lane >> 2);
            const bool inside[2] = {position < p.out.positions, position + line_positions < p.out.positions};
            int r[2][own];
#pragma unroll
            for (int second = 0; second < 2; ++second) {
#pragma unroll
                for (int j = 0; j < own; ++j) {
                    const int entry = 2 * second + (j & 1);
                    const int low_sum = sum[0][j >> 1][entry];
                    const int high_sum = sum[1][j >> 1][entry] + (sum[2][j >> 1][entry] << 8);
                    if (rare && shift[j] < 0) {
                        r[second][j] = (high_sum << -shift[j]) + (low_sum >> (8 + shift[j]));
                    } else {
                        r[second][j] = (high_sum + (low_sum >> 8)) >> shift[j];
                    }
                    if (rare && p.layer.check_rows) {
                        failed |= inside[second] && (r[second][j] >= row_limit || r[second][j] <= -row_limit);
                    }
                }
            }
            int base = 0;
            if (p.layer.table != nullptr) {
                const int reach = p.layer.table_reach;
                base = -G * reach;
                int delta[2][own];
#pragma unroll
                for (int second = 0; second < 2; ++second) {
#pragma unroll
                    for (int j = 0; j < own; ++j) {
                        r[second][j] += reach;
                        const bool near = static_cast<unsigned>(r[second][j]) <= static_cast<unsigned>(2 * reach);
                        delta[second][j] = near ? p.layer.table[r[second][j] >> p.layer.table_shift] : 0;
                    }
                }
#pragma unroll
                for (int second = 0; second < 2; ++second) {
#pragma unroll
                    for (int j = 0; j < own; ++j) r[second][j] = max(r[second][j], reach) + delta[second][j];
                }
            }
            // y itself may wrap around, but not when its quarter stays below 2^28 or so: the two show every y beyond 2^30.
            int y[2][count];
            int quarter[2][count];  // only when sums have to be checked
#pragma unroll
            for (int second = 0; second < 2; ++second) {
#pragma unroll
                for (int j = 0; j < count; ++j) {
                    y[second][j] = r[second][j * G] + base;
                    if (rare && p.layer.check_sums) quarter[second][j] = (r[second][j * G] >> 2) + (base >> 2);
#pragma unroll
                    for (int i = 1; i < G; ++i) {
                        y[second][j] += r[second][j * G + i];
                        if (rare && p.layer.check_sums) quarter[second][j] += r[second][j * G + i] >> 2;
                    }
                }
            }
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                if (p.residuals[k].data == nullptr) continue;
#pragma unroll
                for (int second = 0; second < 2; ++second) {
                    if (!inside[second]) continue;
                    const int* from = p.residuals[k].data +
                        (position + line_positions * second) * p.residuals[k].position_step + first;
                    int u[count];
                    if constexpr (count % 4 == 0) {
#pragma unroll
                        for (int j = 0; j < count; j += 4) {
                            const int4 v = *reinterpret_cast<const int4*>(from + j);
                            u[j] = v.x;
                            u[j + 1] = v.y;
                            u[j + 2] = v.z;
                            u[j + 3] = v.w;
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < count; ++j) u[j] = from[j];
                    }
#pragma unroll
                    for (int j = 0; j < count; ++j) {
                        y[second][j] += u[j];
                        if (rare && p.layer.check_sums) quarter[second][j] += u[j] >> 2;
                    }
                }
            }
#pragma unroll
            for (int second = 0; second < 2; ++second) {
                if (!inside[second]) continue;
                const int n = position + line_positions * second;
                if (rare && p.layer.check_sums) {
#pragma unroll
                    for (int j = 0; j < count; ++j) {
                        failed |= first + j < p.out.channels &&
                            (abs(quarter[second][j]) > stored_max / 4 + 8 || abs(y[second][j]) > stored_max);
                    }
                }
                if (p.out.values.data != nullptr) {
                    int* to = p.out.values.data + n * p.out.values.position_step + first;
                    if constexpr (count % 4 == 0) {
#pragma unroll
                        for (int j = 0; j < count; j += 4) {
                            *reinterpret_cast<int4*>(to + j) =
                                make_int4(y[second][j], y[second][j + 1], y[second][j + 2], y[second][j + 3]);
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < count; ++j) to[j] = y[second][j];
                    }
                }
                if (p.out.digits.data != nullptr) {
                    unsigned char* to = p.out.digits.data + (n / line_positions) * p.out.digits.row +
                        first / line_channels * line_bytes + n % line_positions * 16 + first % line_channels;
                    unsigned u[count];
#pragma unroll
                    for (int j = 0; j < count; ++j) u[j] = digit_pair(y[second][j], p.out.digits.shift);
                    if constexpr (count % 4 == 0) {
#pragma unroll
                        for (int j = 0; j < count; j += 4) {
                            const unsigned four[4] = {u[j], u[j + 1], u[j + 2], u[j + 3]};
                            split(four, *reinterpret_cast<unsigned*>(to + j),
                                  *reinterpret_cast<unsigned*>(to + p.out.digits.plane + j));
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < count; ++j) {
                            to[j] = static_cast<unsigned char>(u[j]);
                            to[p.out.digits.plane + j] = static_cast<unsigned char>(u[j] >> 8);
                        }
                    }
                }
            }
        };

        if (resident) {
            int now = tile - skipped + team;
            fetch_weights(row_tile, 0, inputs, weights);
            end_copies();
            int buffer = 0;
            if (now < end) fetch(now, 0, 0);
            wait_for_copies();
            __syncthreads();
            // One buffer is multiplied while the other one fills with what comes next.
            int next = now, next_input = 0;
            const auto prefetch = [&] {
                next_input += buffer_inputs;
                if (next_input >= inputs) {
                    next_input = 0;
                    next += teams;
                }
                if (next < end) fetch(next, next_input, buffer ^ 1);
                end_copies();
            };
            if (now < end) prefetch();
            for (; now < end; now += teams) {
                int sum[3][F][4];
                begin(sum);
                for (int k0 = 0; k0 < inputs; k0 += buffer_inputs) {
                    multiply(sum, buffer, min(buffer_inputs, inputs - k0), weights, k0, inputs);
                    meet(team);  // nobody reads this buffer any more
                    buffer ^= 1;
                    prefetch();
                    if (k0 + buffer_inputs < inputs) {
                        wait_for_earlier_copies();
                        meet(team);
                    }
                }
                finish(sum, now);
                if (now + teams < end) {
                    wait_for_earlier_copies();
                    meet(team);
                }
            }
            wait_for_copies();
            __syncthreads();  // every team is done with these weights
        } else {
            // Too many inputs to keep all weights: the teams go through them together, a part as wide as a buffer at a time.
            int now = tile - skipped + team;
            const auto width = [&](int k0) { return min(buffer_inputs, inputs - k0); };
            const auto fetch_part = [&](int position_tile, int k0, int buffer) {
                fetch_weights(row_tile, k0, width(k0), weights + buffer * part_bytes);
                if (position_tile < end) fetch(position_tile, k0, buffer);
            };
            int buffer = 0;
            fetch_part(now, 0, 0);
            wait_for_copies();
            __syncthreads();
            for (int round = tile - skipped; round < end; round += teams, now += teams) {
                int sum[3][F][4];
                begin(sum);
                for (int k0 = 0; k0 < inputs; k0 += buffer_inputs) {
                    if (k0 + buffer_inputs < inputs) fetch_part(now, k0 + buffer_inputs, buffer ^ 1);
                    else if (round + teams < end) fetch_part(now + teams, 0, buffer ^ 1);
                    if (now < end) multiply(sum, buffer, width(k0), weights + buffer * part_bytes, 0, width(k0));
                    wait_for_copies();
                    __syncthreads();
                    buffer ^= 1;
                }
                if (now < end) finish(sum, now);
            }
        }
        tile = skipped + end;
    }
    if (failed) atomicOr(p.failed, 1U);
}

constexpr int shared_bytes(int fragments, int planes, int weights) {
    return planes * 32 * fragments * weights + teams * 2 * buffer_bytes;
}

// Calls f with the kernel for a layer's fragments, group, planes of weights and rare needs.
template <int F, int G, class Call>
cudaError_t with_kernel(int planes, bool rare, Call&& f) {
    if (planes == 1) return rare ? f(product_kernel<F, G, 1, true>) : f(product_kernel<F, G, 1, false>);
    return rare ? f(product_kernel<F, G, 2, true>) : f(product_kernel<F, G, 2, false>);
}
template <class Call>
cudaError_t with_kernel(int fragments, int group, int planes, bool rare, Call&& f) {
    if (fragments == 2) {
        return group == 1 ? with_kernel<2, 1>(planes, rare, f)
             : group == 2 ? with_kernel<2, 2>(planes, rare, f) : with_kernel<2, 4>(planes, rare, f);
    }
    return group == 1 ? with_kernel<4, 1>(planes, rare, f)
         : group == 2 ? with_kernel<4, 2>(planes, rare, f) : with_kernel<4, 4>(planes, rare, f);
}

// ---- depthwise filter -----------------------------------------------------------------------------------------------
// A block filters four rows of one run of columns; each warp slides along its row with 128 channels, four per thread.
// A column of the picture is loaded once and added to the three results that need it.

constexpr int filter_channels = 128;
constexpr int filter_rows = 4;

struct DepthwiseArguments {
    const DepthwiseRow* rows;
    Values x;
    Target out;
    int height;
    int runs;  // per row
    bool above, below, check;
    unsigned* failed;
};

__global__ __launch_bounds__(filter_rows * 32) void depthwise_kernel(const DepthwiseArguments p) {
    __shared__ __align__(16) unsigned char collected[filter_rows][2][line_positions][filter_channels];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * filter_rows + warp;
    if (row >= p.height) return;
    const int width = p.out.width;
    const int channel = blockIdx.z * filter_channels + 4 * lane;
    const bool used = channel < p.out.channels;  // the other threads only help to write lines
    const int first = blockIdx.y * width / p.runs;
    const int last = (blockIdx.y + 1) * width / p.runs;
    auto& lines = collected[warp];

    int w[4][9], shift[4];
    long long constant[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const auto* from = reinterpret_cast<const int4*>(p.rows + (used && channel + i < p.out.channels ? channel + i : 0));
        const int4 a = from[0], b = from[1], c = from[2];
        const int all[9] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, c.x};
#pragma unroll
        for (int k = 0; k < 9; ++k) w[i][k] = all[k];
        shift[i] = c.y;
        constant[i] = static_cast<long long>(static_cast<unsigned long long>(static_cast<unsigned>(c.w)) << 32 |
                                             static_cast<unsigned>(c.z));
    }
    const bool upper = row > 0 || p.above;
    const bool lower = row + 1 < p.height || p.below;
    const long long line = width * p.x.position_step;
    const int* at = p.x.data + row * line + (first - 1) * p.x.position_step + channel;
    const auto load = [&](int4 (&column)[3], int x) {
        const bool inside = used && x >= 0 && x < width;
        const int4 zero = make_int4(0, 0, 0, 0);
        column[0] = inside && upper ? *reinterpret_cast<const int4*>(at - line) : zero;
        column[1] = inside ? *reinterpret_cast<const int4*>(at) : zero;
        column[2] = inside && lower ? *reinterpret_cast<const int4*>(at + line) : zero;
        at += p.x.position_step;
    };
    const auto begin = [&](long long (&sum)[4]) {
#pragma unroll
        for (int i = 0; i < 4; ++i) sum[i] = constant[i];
    };
    // Adds a column as the j-th of the result's three.
    const auto accumulate = [&](long long (&sum)[4], const int4 (&column)[3], int j) {
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            sum[0] += static_cast<long long>(w[0][3 * i + j]) * column[i].x;
            sum[1] += static_cast<long long>(w[1][3 * i + j]) * column[i].y;
            sum[2] += static_cast<long long>(w[2][3 * i + j]) * column[i].z;
            sum[3] += static_cast<long long>(w[3][3 * i + j]) * column[i].w;
        }
    };
    bool failed = false;
    const auto write = [&](const long long (&sum)[4], int x) {
        const int n = row * width + x;
        int y[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const long long value = sum[i] >> shift[i];
            y[i] = static_cast<int>(value);
            if (p.check) failed |= channel + i < p.out.channels && (value > stored_max || value < -stored_max);
        }
        if (p.out.values.data != nullptr && used) {
            *reinterpret_cast<int4*>(p.out.values.data + n * p.out.values.position_step + channel) =
                make_int4(y[0], y[1], y[2], y[3]);
        }
        if (p.out.digits.data == nullptr) return;
        // Whole lines are much faster to write than each position's share of eight of them.
        const int slot = n % line_positions;
        unsigned u[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) u[i] = digit_pair(y[i], p.out.digits.shift);
        split(u, *reinterpret_cast<unsigned*>(&lines[0][slot][4 * lane]),
              *reinterpret_cast<unsigned*>(&lines[1][slot][4 * lane]));
        if (slot + 1 < line_positions && x + 1 < last) return;
        __syncwarp();
        const int position = lane % line_positions;
        if (position >= max(row * width + first - (n - slot), 0) && position <= slot) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int part = lane / line_positions + 4 * i;
                const int place = blockIdx.z * (filter_channels / line_channels) + part;
                if (place * line_channels >= p.out.channels) continue;
                unsigned char* to = p.out.digits.data + (n / line_positions) * p.out.digits.row +
                    place * line_bytes + position * 16;
                *reinterpret_cast<uint4*>(to) = *reinterpret_cast<const uint4*>(&lines[0][position][16 * part]);
                *reinterpret_cast<uint4*>(to + p.out.digits.plane) =
                    *reinterpret_cast<const uint4*>(&lines[1][position][16 * part]);
            }
        }
        __syncwarp();
    };

    long long sums[3][4];
    int4 columns[2][3];
    load(columns[0], first - 1);
    load(columns[1], first);
    begin(sums[0]);
    accumulate(sums[0], columns[0], 0);
    begin(sums[1]);
    load(columns[0], first + 1);  // always one column ahead
    accumulate(sums[0], columns[1], 1);
    accumulate(sums[1], columns[1], 0);
    for (int x = first; x < last; x += 6) {
#pragma unroll
        for (int i = 0; i < 6; ++i) {
            if (x + i >= last) break;
            if (x + i + 1 < last) load(columns[(i + 1) % 2], x + i + 2);
            accumulate(sums[i % 3], columns[i % 2], 2);
            accumulate(sums[(i + 1) % 3], columns[i % 2], 1);
            begin(sums[(i + 2) % 3]);
            accumulate(sums[(i + 2) % 3], columns[i % 2], 0);
            write(sums[i % 3], x + i);
        }
    }
    if (failed) atomicOr(p.failed, 1U);
}

// ---- everything else ------------------------------------------------------------------------------------------------
// Each source gives the value of channel c at position n, which is column x of row y.

__device__ __forceinline__ long long read(const Values& v, int c, long long n) {
    return v.data[n * v.position_step + c * v.channel_step];
}
__device__ __forceinline__ long long round_shift(long long a, int shift) {
    return shift == 0 ? a : (a + (1LL << (shift - 1))) >> shift;
}

struct Crop {
    Values in;
    int width;
    __device__ long long operator()(int c, int, int y, int x) const {
        return read(in, c, static_cast<long long>(y) * width + x);
    }
};
struct Widen {
    const unsigned char* bytes;
    int plane;
    bool with_sign;
    __device__ long long operator()(int c, int n, int, int) const {
        const unsigned char v = bytes[static_cast<long long>(c) * plane + n];
        return with_sign ? static_cast<signed char>(v) : v;
    }
};
struct FromHalves {
    const __half* halves;
    int plane;
    float one;
    __device__ long long operator()(int c, int n, int, int) const {
        return __float2ll_rn(__half2float(halves[static_cast<long long>(c) * plane + n]) * one);
    }
};
struct Pad {
    Values in;
    int height, width;
    __device__ long long operator()(int c, int, int y, int x) const {
        return read(in, c, static_cast<long long>(min(y, height - 1)) * width + min(x, width - 1));
    }
};
struct Unfold {
    Values in;
    int height, width, kernel, stride, padding;
    __device__ long long operator()(int c, int, int y, int x) const {
        const int cell = c % (kernel * kernel);
        const int row = y * stride - padding + cell / kernel;
        const int column = x * stride - padding + cell % kernel;
        if (row < 0 || row >= height || column < 0 || column >= width) return 0;
        return read(in, c / (kernel * kernel), static_cast<long long>(row) * width + column);
    }
};
struct Shuffle {
    Values in;
    int width, factor;
    __device__ long long operator()(int c, int, int y, int x) const {
        return read(in, (c * factor + y % factor) * factor + x % factor,
                    static_cast<long long>(y / factor) * width + x / factor);
    }
};
struct Multiply {
    Values a, b;
    int shift;
    __device__ long long operator()(int c, int n, int, int) const {
        return round_shift(read(a, c, n) * read(b, c, n), shift);
    }
};
struct Affine {
    Values a;
    long long alpha, beta;
    int shift;
    __device__ long long operator()(int c, int n, int, int) const {
        return round_shift(alpha * read(a, c, n) + beta, shift);
    }
};
struct Add {
    Values a, b;
    __device__ long long operator()(int c, int n, int, int) const { return read(a, c, n) + read(b, c, n); }
};
struct Clamp {
    Values a;
    long long lo, hi;
    __device__ long long operator()(int c, int n, int, int) const { return min(max(read(a, c, n), lo), hi); }
};
struct SaturatingTable {
    Values a;
    const int* table;
    long long reach;
    int top;
    __device__ long long operator()(int c, int n, int, int) const {
        const long long v = read(a, c, n);
        return v >= reach ? top : v < -reach ? 0 : table[v + reach];
    }
};
struct Grow {
    Small in;
    const Scaled* scaled;
    __device__ long long operator()(int c, int n, int, int) const {
        const long long line = (n >> 3) * in.row;
        int v = in.data[line + (c >> 4) * line_bytes + (n & 7) * 16 + (c & 15)];
        if (in.plane != 0) {
            const int both = in.data[in.plane + (line >> 1) + (c >> 5) * line_bytes + (n & 7) * 16 + ((c & 31) >> 3) * 4 + (c & 3)];
            v = v * 256 + ((c & 4) != 0 ? both & 0xF0 : (both & 15) << 4);
        }
        if (scaled == nullptr) return in.plane != 0 ? v >> 4 : v;
        const float y = __fmaf_rn(static_cast<float>(v), scaled[c].factor, scaled[c].constant);
        return __float_as_int(__fadd_rn(fminf(fmaxf(y, -4194303.F), 4194303.F), 12582912.F)) - 0x4B400000;
    }
};
struct Pixels {
    Small in;
    const int* starts;
    int factor, width;
    __device__ long long operator()(int plane, int, int y, int x) const {
        const int c = starts[plane] + y % factor * factor + x % factor, n = y / factor * width + x / factor;
        return in.data[(n >> 3) * in.row + (c >> 4) * line_bytes + (n & 7) * 16 + (c & 15)] + 128;
    }
};
struct Delta {
    Values a;
    const short* table;
    int reach, shift;
    __device__ long long operator()(int c, int n, int, int) const {
        const long long v = read(a, c, n);
        return max(v, 0LL) + (v >= -reach && v <= reach ? table[(v + reach) >> shift] : 0);
    }
};

constexpr int fill_warps = 8;
constexpr int fill_lines = 4;  // per warp

// A warp writes one line of digits, or the same 8 positions by 16 channels of values, at a time.
template <class Source>
__global__ void fill_kernel(const Source source, const Target out, bool aligned, unsigned* failed) {
    const int lane = threadIdx.x & 31;
    const int groups = (out.channels + line_channels - 1) / line_channels;
    const int lines = (out.positions + line_positions - 1) / line_positions * groups;
    const int first = (blockIdx.x * fill_warps + (threadIdx.x >> 5)) * fill_lines;
    bool bad = false;
    for (int line = first; line < min(first + fill_lines, lines); ++line) {
        const int n = line / groups * line_positions + (lane >> 2);
        const int c = line % groups * line_channels + 4 * (lane & 3);
        if (n >= out.positions) continue;
        const int y = n / out.width;
        const int x = n - y * out.width;
        int v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const long long value = c + i < out.channels ? source(c + i, n, y, x) : 0;
            bad |= value > stored_max || value < -stored_max;
            v[i] = static_cast<int>(value);
        }
        if (out.values.data != nullptr) {
            int* to = out.values.data + n * out.values.position_step + c * out.values.channel_step;
            if (aligned) {
                *reinterpret_cast<int4*>(to) = make_int4(v[0], v[1], v[2], v[3]);
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (c + i < out.channels) to[i * out.values.channel_step] = v[i];
                }
            }
        }
        if (out.digits.data != nullptr) {
            unsigned u[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) u[i] = digit_pair(v[i], out.digits.shift);
            unsigned char* to = out.digits.data + (n / line_positions) * out.digits.row +
                c / line_channels * line_bytes + n % line_positions * 16 + c % line_channels;
            split(u, *reinterpret_cast<unsigned*>(to), *reinterpret_cast<unsigned*>(to + out.digits.plane));
        }
    }
    if (bad) atomicOr(failed, 1U);
}

constexpr int narrow_threads = 256;
constexpr int narrow_rounds = 8;
constexpr int narrow_block = narrow_threads * narrow_rounds;
__global__ void to_halves_kernel(const Values in, __half* halves, float one, int channels, int positions) {
    const long long count = static_cast<long long>(channels) * positions;
    for (int round = 0; round < narrow_rounds; ++round) {
        const long long at = (static_cast<long long>(blockIdx.x) * narrow_rounds + round) * narrow_threads + threadIdx.x;
        if (at >= count) break;
        halves[at] = __float2half_rn(static_cast<float>(read(in, static_cast<int>(at / positions), at % positions)) / one);
    }
}
__global__ void narrow_kernel(const Values in, unsigned char* bytes, bool with_sign, int channels, int positions,
                              unsigned* failed) {
    const long long count = static_cast<long long>(channels) * positions;
    bool bad = false;
    for (int round = 0; round < narrow_rounds; ++round) {
        const long long at = (static_cast<long long>(blockIdx.x) * narrow_rounds + round) * narrow_threads + threadIdx.x;
        if (at >= count) break;
        const long long value = read(in, static_cast<int>(at / positions), at % positions);
        bad |= with_sign ? value < -128 || value > 127 : value < 0 || value > 255;
        bytes[at] = static_cast<unsigned char>(value);
    }
    if (bad) atomicOr(failed, 1U);
}

template <class Source>
cudaError_t fill(const Source& source, const Target& out, const Run& run) {
    const auto lines = (out.positions + line_positions - 1) / line_positions *
        ((out.channels + line_channels - 1) / line_channels);
    const bool aligned = out.values.channel_step == 1 && out.values.position_step % 4 == 0 && out.channels % 4 == 0 &&
        reinterpret_cast<std::uintptr_t>(out.values.data) % 16U == 0;
    fill_kernel<<<(lines + fill_warps * fill_lines - 1) / (fill_warps * fill_lines), fill_warps * 32, 0, run.stream>>>(
        source, out, aligned, run.failed);
    return cudaGetLastError();
}

}  // namespace

int resident_inputs(int fragments, int planes, int shared_bytes) {
    return (shared_bytes - teams * 2 * buffer_bytes) / (planes * 32 * fragments);
}

cudaError_t prepare(int shared_bytes) {
    for (const int fragments : {2, 4}) {
        for (const int group : {1, 2, 4}) {
            for (const int planes : {1, 2}) {
                for (const bool rare : {false, true}) {
                    const auto status = with_kernel(fragments, group, planes, rare, [&](auto kernel) {
                        return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes);
                    });
                    if (status != cudaSuccess) return status;
                }
            }
        }
    }
    return cudaSuccess;
}

cudaError_t product(const Product& layer, Digits x, const Values (&residuals)[2], const Target& out, const Run& run) {
    ProductArguments p{layer, x, {residuals[0], residuals[1]}, out, 0, run.failed, {}};
    p.position_tiles = (out.positions + tile_positions - 1) / tile_positions;
    static thread_local std::map<std::array<int, 3>, std::vector<int>> splits;
    auto& first = splits[{layer.row_tiles, p.position_tiles, run.cores}];
    if (first.empty()) first = spread(layer.row_tiles, p.position_tiles, std::min(run.cores, most_blocks), teams);
    std::copy(first.begin(), first.end(), p.first_tile);
    const auto blocks = static_cast<unsigned>(first.size() - 1U);
    const bool rare = layer.fine || layer.check_rows || layer.check_sums;
    return with_kernel(layer.fragments, layer.group, layer.planes, rare, [&](auto kernel) {
        const int weights = layer.part == layer.inputs ? layer.part : 2 * layer.part;
        kernel<<<blocks, teams * team_threads, shared_bytes(layer.fragments, layer.planes, weights), run.stream>>>(p);
        return cudaGetLastError();
    });
}

cudaError_t depthwise(const DepthwiseRow* rows, bool check, Values x, bool above, bool below, const Target& out,
                      const Run& run) {
    DepthwiseArguments p{rows, x, out, out.positions / out.width, 0, above, below, check, run.failed};
    const int blocks = (p.height + filter_rows - 1) / filter_rows;
    const int groups = (out.channels + filter_channels - 1) / filter_channels;
    // Runs as long as they can be while every core still has four blocks.
    p.runs = std::clamp(run.cores * 4 / (blocks * groups), std::max(1, out.width / 64), std::max(1, out.width / 8));
    depthwise_kernel<<<dim3(blocks, p.runs, groups), filter_rows * 32, 0, run.stream>>>(p);
    return cudaGetLastError();
}

cudaError_t crop(Values in, int in_width, const Target& out, const Run& run) {
    return fill(Crop{in, in_width}, out, run);
}
cudaError_t widen(const void* bytes, bool with_sign, const Target& out, const Run& run) {
    return fill(Widen{static_cast<const unsigned char*>(bytes), out.positions, with_sign}, out, run);
}
cudaError_t narrow(Values in, void* bytes, bool with_sign, int channels, int positions, const Run& run) {
    const auto blocks = (static_cast<long long>(channels) * positions + narrow_block - 1) / narrow_block;
    narrow_kernel<<<static_cast<unsigned>(blocks), narrow_threads, 0, run.stream>>>(
        in, static_cast<unsigned char*>(bytes), with_sign, channels, positions, run.failed);
    return cudaGetLastError();
}
cudaError_t from_halves(const void* halves, float one, const Target& out, const Run& run) {
    return fill(FromHalves{static_cast<const __half*>(halves), out.positions, one}, out, run);
}
cudaError_t to_halves(Values in, void* halves, float one, int channels, int positions, const Run& run) {
    const auto blocks = (static_cast<long long>(channels) * positions + narrow_block - 1) / narrow_block;
    to_halves_kernel<<<static_cast<unsigned>(blocks), narrow_threads, 0, run.stream>>>(in, static_cast<__half*>(halves), one,
                                                                                       channels, positions);
    return cudaGetLastError();
}
cudaError_t pad(Values in, int in_height, int in_width, const Target& out, const Run& run) {
    return fill(Pad{in, in_height, in_width}, out, run);
}
cudaError_t unfold(Values in, int in_height, int in_width, int kernel, int stride, int padding, const Target& out,
                   const Run& run) {
    return fill(Unfold{in, in_height, in_width, kernel, stride, padding}, out, run);
}
cudaError_t shuffle(Values in, int in_width, int factor, const Target& out, const Run& run) {
    return fill(Shuffle{in, in_width, factor}, out, run);
}
cudaError_t multiply(Values a, Values b, int shift, const Target& out, const Run& run) {
    return fill(Multiply{a, b, shift}, out, run);
}
cudaError_t affine(Values a, std::int64_t alpha, std::int64_t beta, int shift, const Target& out, const Run& run) {
    return fill(Affine{a, alpha, beta, shift}, out, run);
}
cudaError_t add(Values a, Values b, const Target& out, const Run& run) { return fill(Add{a, b}, out, run); }
cudaError_t clamp(Values a, int lo, int hi, const Target& out, const Run& run) {
    return fill(Clamp{a, lo, hi}, out, run);
}
cudaError_t saturating_table(Values a, const std::int32_t* table, std::int64_t reach, int top, const Target& out,
                             const Run& run) {
    return fill(SaturatingTable{a, table, reach, top}, out, run);
}
cudaError_t grow(const Scaled* scaled, Small in, const Target& out, const Run& run) { return fill(Grow{in, scaled}, out, run); }
cudaError_t pixels(Small in, const int* starts, int factor, int width, const Target& out, const Run& run) {
    return fill(Pixels{in, starts, factor, width}, out, run);
}
cudaError_t delta(Values a, const std::int16_t* table, int reach, int shift, const Target& out, const Run& run) {
    return fill(Delta{a, table, reach, shift}, out, run);
}

}  // namespace nvcr::cuda::fx
