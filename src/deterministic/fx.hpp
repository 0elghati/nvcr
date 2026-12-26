#pragma once

// nvcr.fx.v1 and nvcr.fx.v2 reference arithmetic (docs/spec/numerics-fx-v1.md, numerics-fx-v2.md). Plain loops:
// every provider implementation must produce these integers and fail on exactly the inputs these functions reject.

#include "nvcr/common/error.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace nvcr::deterministic::fx {

inline constexpr std::int64_t digit2_max = 32639;                    // two balanced int8 digits
inline constexpr std::int64_t stored_max = std::int64_t{1} << 30;    // |stored value| bound
inline constexpr std::int64_t gemm_limit = (std::int64_t{1} << 29) - 1;  // |r| must stay below

// Batch-1 NCHW int32 tensor.
struct Tensor final {
    std::int32_t channels{0};
    std::int32_t height{0};
    std::int32_t width{0};
    std::vector<std::int32_t> values;

    [[nodiscard]] std::size_t plane() const noexcept {
        return static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
    }
};

// floor((a + 2^(s-1)) / 2^s) for s >= 1; a for s = 0.
[[nodiscard]] std::int64_t rsr(std::int64_t a, int s) noexcept;

// act(r) = max(r, 0) + dc[(r + h) >> shift] on [-h, h], max(r, 0) outside.
struct DeltaTable final {
    std::int64_t h{0};
    int shift{0};
    std::vector<std::int16_t> dc;
};
[[nodiscard]] std::int64_t delta_act(std::int64_t r, const DeltaTable& table) noexcept;

struct Gemm final {
    std::int32_t in_channels{0};
    std::int32_t out_channels{0};       // before grouping
    std::vector<std::int32_t> weights;  // [out][in], |w| <= digit2_max
    std::vector<std::int64_t> bias;     // [out]
    std::vector<std::int32_t> shift;    // [out], 1..31
    int input_shift{0};
    const DeltaTable* activation{nullptr};
    int group{1};                       // 1, 2 or 4 adjacent rows summed
};

[[nodiscard]] Result<Tensor> gemm(const Gemm& op, const Tensor& x, std::span<const Tensor* const> residuals);
// gemm's integers, computed in pixel tiles on worker threads. On any failure it
// returns gemm's own error, so both fail on exactly the same inputs.
[[nodiscard]] Result<Tensor> gemm_tiled(const Gemm& op, const Tensor& x, std::span<const Tensor* const> residuals);

struct Depthwise final {
    std::vector<std::int32_t> weights;  // [channels][3][3]
    std::vector<std::int64_t> bias;
    std::vector<std::int32_t> shift;
};

[[nodiscard]] Result<Tensor> depthwise3x3(const Depthwise& op, const Tensor& x);
// depthwise3x3's integers, one channel per worker; same failures as depthwise3x3.
[[nodiscard]] Result<Tensor> depthwise3x3_tiled(const Depthwise& op, const Tensor& x);
// rsr(a * b, shift); b has a's channels or one, and a's size or 1x1 (broadcast).
[[nodiscard]] Result<Tensor> mul(const Tensor& a, const Tensor& b, int shift);
[[nodiscard]] Result<Tensor> affine(const Tensor& x, std::int64_t alpha, std::int64_t beta, int shift);
[[nodiscard]] Result<Tensor> add(const Tensor& a, const Tensor& b);
// T[x + n] on [-n, n), top above, 0 below; table holds 2n entries.
[[nodiscard]] Tensor sat_table(const Tensor& x, std::span<const std::int32_t> table, std::int32_t top);
[[nodiscard]] Tensor delta(const Tensor& x, const DeltaTable& table);
[[nodiscard]] Tensor clamp(const Tensor& x, std::int32_t lo, std::int32_t hi);

// ---- nvcr.fx.v2 -----------------------------------------------------------------------------------------------------
// Blocks on bytes. A tensor of type `wide` holds 12 bits, -2032 ... 2047, of which a product reads the upper byte v >> 4;
// a tensor of type `byte` holds -128 ... 127. Sums of products of bytes are exact. What follows is a fixed chain of
// binary32 operations, each rounded once to nearest even, so that it has one result everywhere too.

enum class Type : std::uint8_t { int32, wide, byte };

inline constexpr std::int32_t wide_min = -2032;
inline constexpr std::int32_t wide_max = 2047;
inline constexpr std::int32_t gemm8_inputs = 8192;  // at most, and
inline constexpr float gemm8_reach = 1073741824.0F;  // no factor or constant is larger: every result is a finite number
inline constexpr std::int32_t gemm8_shared = 16;    // neighbouring rows, before grouping, with one output scale

struct Gemm8 final {
    std::int32_t in_channels{0};
    std::int32_t out_channels{0};      // before grouping
    std::vector<std::int8_t> weights;  // [out][in]
    std::vector<float> factor;         // [out], of the sum,
    std::vector<float> constant;       // [out], added to it
    std::vector<float> ratio;          // [residuals][out], of the wide numbers added next
    // With an activation there are no residuals and bytes come out, else wide numbers. The last layer of a network has
    // neither: it reads all bits of its input and makes bytes or int32 numbers. It can have several sets of factors and
    // constants, one after the other, and of weights too.
    bool curve{false};
    float slope{0};
    std::vector<float> scale;   // [out / gemm8_shared], of the activated sums of a group,
    std::vector<float> offset;  // [out / gemm8_shared], added to them
    int group{1};               // 1, 2 or 4 adjacent rows summed
};
[[nodiscard]] Tensor gemm8(const Gemm8& op, std::size_t set, const Tensor& x, Type from, Type to,
                           std::span<const Tensor* const> residuals);

struct Depthwise8 final {
    std::vector<std::int8_t> weights;  // [channels][3][3]
    std::vector<float> factor;
    std::vector<float> constant;
    std::vector<std::int8_t> outside;  // what lies around the picture
};
[[nodiscard]] Tensor depthwise8(const Depthwise8& op, const Tensor& x);

// Per channel factor x + constant, between tensors of any type. A wide number counts as 16 of its units.
struct Rescale final {
    std::vector<float> factor;    // [rows][channels]: which row can depend on a second input
    std::vector<float> constant;
};
[[nodiscard]] Tensor rescale(const Rescale& op, std::size_t row, const Tensor& x, Type from, Type to);

// Pictures from bytes: of every input |starts| planes, factor times as high and wide, with numbers from 0 to 255. Pixel
// (factor y + r, factor x + c) of plane j is channel starts[j] + factor r + c at (y, x).
struct Pixels final {
    std::int32_t factor{0};            // 4, 8 or 16
    std::vector<std::int32_t> starts;  // multiples of 16
};
[[nodiscard]] Tensor pixels(const Pixels& op, std::span<const Tensor* const> inputs);
// Bytes from pictures, which fails for numbers that are not from 0 to 255: channel factor^2 j + factor r + c at (y, x) is
// pixel (factor y + r, factor x + c) of plane j.
[[nodiscard]] Result<Tensor> from_pixels(const Tensor& x, std::int32_t factor);
// As high and wide as the next multiples of `multiple`: the last row and column repeat.
[[nodiscard]] Tensor pad(const Tensor& x, std::int32_t multiple);

}  // namespace nvcr::deterministic::fx
