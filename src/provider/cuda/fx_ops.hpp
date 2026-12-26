#pragma once

// The operations of nvcr.fx.v1 and nvcr.fx.v2 (docs/spec/numerics-fx-v1.md, numerics-fx-v2.md) as CUDA kernels.
//
// A matrix product does not read int32 values but their digits: x' = clamp(round(x / 2^shift), +-32639), kept as
// the low and the high byte of x' + 32896 in two planes. A plane consists of lines of 128 bytes, each 8 positions
// by 16 channels, because that is what the tensor cores load at once.

#include <cuda_runtime.h>

#include <cstdint>

namespace nvcr::cuda::fx {

inline constexpr int line_positions = 8;
inline constexpr int line_channels = 16;
inline constexpr int line_bytes = 128;

// Channel c at position n is data[n * position_step + c * channel_step].
struct Values final {
    std::int32_t* data{nullptr};
    std::int64_t position_step{0};
    std::int64_t channel_step{1};
};

struct Digits final {
    std::uint8_t* data{nullptr};
    std::int64_t plane{0};  // bytes from the low bytes to the high bytes
    std::int64_t row{0};    // bytes from 8 positions to the next 8
    int shift{0};
};

// What an operation writes: values, digits or both. A last line that `positions` or `channels` fill only partly is
// written as far as its memory goes, so both need room up to the next multiple of 8.
struct Target final {
    Values values;
    Digits digits;
    int channels{0};
    int positions{0};
    int width{0};
};

// One gemm node, with its weights in the order the kernel loads them (see `arrange` in fx_executor.cpp).
struct ProductRow final {
    std::int32_t high{0};  // c >> 8 and c & 255 for c = bias + 2^(s-1) - 32896 * (sum of the row's weights)
    std::int32_t low{0};
    std::int32_t shift{0};  // s - 8
    std::int32_t unused{0};
};
struct Product final {
    const std::int8_t* weights{nullptr};
    const ProductRow* rows{nullptr};
    const std::int16_t* table{nullptr};  // of the activation, or null
    int table_reach{0};                  // h
    int table_shift{0};
    int inputs{0};         // rounded up to a multiple of 32
    int row_tiles{0};      // of 32 * fragments rows
    int fragments{0};      // 2 or 4 blocks of 8 rows per warp
    int part{0};           // all inputs if their weights fit into shared memory, else product_part
    int planes{2};         // of the weights' bytes: 1 if all low bytes are zero
    int group{1};          // neighbouring rows added up: 1, 2 or 4
    bool fine{false};      // a shift is below 8
    bool check_rows{false};  // whether |r| < 2^29 - 1 has to be tested
    bool check_sums{false};  // whether |y| <= 2^30 has to be tested
};
inline constexpr int product_part = 128;

// 3x3 per channel: nine weights, the shift, and bias + 2^(s-1) as two halves.
struct DepthwiseRow final {
    std::int32_t weights[9]{};
    std::int32_t shift{0};
    std::uint32_t constant_low{0};
    std::int32_t constant_high{0};
};

// Every operation writes `out` in stream order and sets *failed when a result leaves the profile's range.
// Interleaved values below have channel_step 1 and a position_step that is a multiple of 4.
struct Run final {
    cudaStream_t stream{nullptr};
    int cores{1};  // of the GPU
    std::uint32_t* failed{nullptr};
};

// Allows the kernels that much shared memory; once per process and device.
[[nodiscard]] cudaError_t prepare(int shared_bytes);
// How many inputs a product may have for the weights of its tile of rows to fit there.
[[nodiscard]] int resident_inputs(int fragments, int planes, int shared_bytes);
[[nodiscard]] cudaError_t product(const Product& layer, Digits x, const Values (&residuals)[2], const Target& out,
                                  const Run& run);
// `x` starts at the first row of `out`; one more row lies above or below it where the flags say so.
[[nodiscard]] cudaError_t depthwise(const DepthwiseRow* rows, bool check, Values x, bool above, bool below,
                                    const Target& out, const Run& run);

// `out` is the top left of `in`. Also converts between layouts and from values to digits.
[[nodiscard]] cudaError_t crop(Values in, int in_width, const Target& out, const Run& run);
// Between int32 values and bytes in planes, signed or not. A value that does not fit into a byte fails.
[[nodiscard]] cudaError_t widen(const void* bytes, bool with_sign, const Target& out, const Run& run);
[[nodiscard]] cudaError_t narrow(Values in, void* bytes, bool with_sign, int channels, int positions, const Run& run);
// Between them and binary16 numbers in planes, of which `one` is the value of 1.
[[nodiscard]] cudaError_t from_halves(const void* halves, float one, const Target& out, const Run& run);
[[nodiscard]] cudaError_t to_halves(Values in, void* halves, float one, int channels, int positions, const Run& run);
// Channels (c, i, j) of the kernel x kernel cells; zeros outside the picture. An unshuffle is its own stride's unfold.
[[nodiscard]] cudaError_t unfold(Values in, int in_height, int in_width, int kernel, int stride, int padding,
                                 const Target& out, const Run& run);
[[nodiscard]] cudaError_t shuffle(Values in, int in_width, int factor, const Target& out, const Run& run);
// `out` is larger than `in`, whose last row and column repeat.
[[nodiscard]] cudaError_t pad(Values in, int in_height, int in_width, const Target& out, const Run& run);
[[nodiscard]] cudaError_t multiply(Values a, Values b, int shift, const Target& out, const Run& run);
[[nodiscard]] cudaError_t affine(Values a, std::int64_t alpha, std::int64_t beta, int shift, const Target& out,
                                 const Run& run);
[[nodiscard]] cudaError_t add(Values a, Values b, const Target& out, const Run& run);
[[nodiscard]] cudaError_t clamp(Values a, int lo, int hi, const Target& out, const Run& run);
// table[a + reach] for -reach <= a < reach, 0 below and `top` above.
[[nodiscard]] cudaError_t saturating_table(Values a, const std::int32_t* table, std::int64_t reach, int top,
                                           const Target& out, const Run& run);
// max(a, 0), plus table[(a + reach) >> shift] for |a| <= reach.
[[nodiscard]] cudaError_t delta(Values a, const std::int16_t* table, int reach, int shift, const Target& out,
                                const Run& run);

// ---- nvcr.fx.v2 -----------------------------------------------------------------------------------------------------

// Tensors of signed bytes, in lines like digits. Of wide numbers, with 12 bits, those are the upper 8. The lower 4 are in
// a second plane with two channels to a byte: of every eight, channels 0 to 3 and 4 to 7 share four bytes, so that a line
// of 128 bytes is 8 positions by 32 channels. All of it is made for whole groups of 32 channels.
struct Small final {
    std::int8_t* data{nullptr};
    std::int64_t plane{0};  // bytes from the upper to the lower bits, or 0
    std::int64_t row{0};    // bytes from 8 positions to the next 8 in the first plane, twice those in the second
};
inline constexpr int small_channels = 32;
// A product reads this many positions and inputs at a time, so the first plane needs room up to the next multiple of
// the one and for the other beyond its end.
inline constexpr int small_positions = 32;
inline constexpr int small_slack = 256 * line_positions;

struct Scaled final {
    float factor{0};
    float constant{0};
};

// What a product of small numbers makes of its sums: bytes by way of the activation, or wide numbers. As a last layer it
// makes bytes from all 12 bits of wide numbers, or int32 numbers from bytes or from those.
enum class Way : std::uint8_t { curve, wide, last, number, number12 };

// How many warps multiply the rows of a tile, each this many blocks of 8.
struct Split final {
    int fragments{0};
    int warps{4};
    [[nodiscard]] constexpr int rows() const noexcept { return 8 * fragments * warps; }
};

// One gemm8 node, with its weights in the order the kernel loads them (see `arrange` in fx_executor.cpp).
struct SmallProduct final {
    const std::int8_t* weights{nullptr};
    const Scaled* rows{nullptr};
    const Scaled* scales{nullptr};      // with an activation: of the bytes that each 16 rows make,
    const float (*ratios)[2]{nullptr};  // for wide numbers: by row, of both residuals
    float slope{0};
    Way way{Way::wide};
    int inputs{0};     // rounded up to a multiple of 32
    int row_tiles{0};
    Split split;       // of the rows of a tile
    int group{1};
};
// The fastest one whose tile of weights fits into shared memory, or no fragments.
[[nodiscard]] Split split_rows(int rows, int inputs, Way way, int shared_bytes);
[[nodiscard]] cudaError_t prepare_small(int shared_bytes);
// Writes `numbers`, interleaved and in whole groups of 32 channels, if it makes int32 numbers, else `out`.
[[nodiscard]] cudaError_t product(const SmallProduct& layer, Small x, const Small (&residuals)[2], Small out, Values numbers,
                                  int channels, int positions, const Run& run);

struct SmallFilter final {
    std::int8_t weights[3][4]{};  // by column: its three rows, and 0
    Scaled scaled;
};
// `outside` has the bytes of whole groups of 16 channels.
[[nodiscard]] cudaError_t depthwise(const SmallFilter* filters, const std::int8_t* outside, Small x, Small out,
                                    int channels, int height, int width, const Run& run);

// Between small numbers and int32 values, scaled by channel or, if `scaled` is null, as they are. In the latter case one
// that does not fit fails.
[[nodiscard]] cudaError_t shrink(const Scaled* scaled, Values in, Small out, int channels, int positions, const Run& run);
[[nodiscard]] cudaError_t grow(const Scaled* scaled, Small in, const Target& out, const Run& run);
[[nodiscard]] cudaError_t rescale(const Scaled* scaled, Small in, Small out, int channels, int positions, const Run& run);
// `out` is the top left of `in`. Bytes of wide numbers are their upper bits.
[[nodiscard]] cudaError_t crop(Small in, int in_width, Small out, int channels, int positions, int width, const Run& run);
// Like those of int32 values. Around the picture lies what `outside` has for each channel of `in`.
[[nodiscard]] cudaError_t shuffle(Small in, int in_width, int factor, Small out, int channels, int positions, int width,
                                  const Run& run);
[[nodiscard]] cudaError_t unfold(Small in, const std::int32_t* outside, int in_height, int in_width, int kernel, int stride,
                                 int padding, Small out, int channels, int positions, int width, const Run& run);

// `count` pictures of factor times the size: plane j has the factor^2 channels from starts[j] on, as 0 ... 255. As bytes
// in planes, or as anything `out` has.
[[nodiscard]] cudaError_t pixels(Small in, const int* starts, int count, int factor, int height, int width,
                                 unsigned char* out, const Run& run);
[[nodiscard]] cudaError_t pixels(Small in, const int* starts, int factor, int width, const Target& out, const Run& run);
// The reverse, factor^2 channels of `out` from each of `count` pictures: bytes in planes, or `values` if there are none.
[[nodiscard]] cudaError_t from_pixels(const unsigned char* pictures, Values values, int count, int factor, int height,
                                      int width, Small out, const Run& run);

}  // namespace nvcr::cuda::fx
