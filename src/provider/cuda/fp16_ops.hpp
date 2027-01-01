#pragma once

// The steps of FP16 programs that are not matrix products. Tensors are [channels, columns] with `stride`
// columns between channels; every stride is a multiple of 16 and a column is one picture position.

#include "fx_ops.hpp"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>

namespace nvcr::cuda::ops {

struct View final {
    const void* data{nullptr};
    int channels{0};
    int height{0};
    int width{0};
    int stride{0};
};

// All write `out` in stream order.
[[nodiscard]] cudaError_t copy_cropped(View in, View out, cudaStream_t stream);  // the top left of `in`
[[nodiscard]] cudaError_t scale(View in, const void* factors, View out, cudaStream_t stream);
[[nodiscard]] cudaError_t shuffle(View in, View out, int factor, bool clamped, cudaStream_t stream);
[[nodiscard]] cudaError_t unshuffle(View in, View out, int factor, cudaStream_t stream);
[[nodiscard]] cudaError_t unfold(View in, View out, int kernel, int step, int padding, cudaStream_t stream);
// 3x3 per channel plus bias. `in` starts at the first row of `out`; it has `above` and `below` more rows
// around it, and zeros lie beyond those.
[[nodiscard]] cudaError_t depthwise(View in, const void* weights, const void* bias, View out, int above, int below,
                                    cudaStream_t stream);


// Conversions at the edges of a program. Bytes and 16-bit integers are dense planes; 32-bit integers count 2^-shift and
// can be interleaved.
// Any number of pictures, each of one luma and two chroma planes; [0, 1] or, centered, [-1/2, 1/2].
[[nodiscard]] cudaError_t picture(const std::uint8_t* luma, const std::uint8_t* chroma, bool centered, View out,
                                  cudaStream_t stream);
// The same and then `unshuffle`.
[[nodiscard]] cudaError_t unshuffle_picture(const std::uint8_t* luma, const std::uint8_t* chroma, bool centered, View out,
                                            int factor, cudaStream_t stream);
[[nodiscard]] cudaError_t real(fx::Values in, int shift, View out, cudaStream_t stream);
// The channels of each picture from `first` on, or the means of their 2x2 cells, rounded to the nearest.
struct Bytes final {
    int first{0};
    int factor{1};
    bool centered{false};
};
[[nodiscard]] cudaError_t bytes(View in, const Bytes& how, View out, cudaStream_t stream);
// The same, exactly, from integers that count 2^-shift.
[[nodiscard]] cudaError_t bytes(fx::Values in, int channels, int shift, const Bytes& how, View out, cudaStream_t stream);
[[nodiscard]] cudaError_t pad(View in, View out, cudaStream_t stream);  // repeats the last row and column
[[nodiscard]] cudaError_t round(View in, int shift, fx::Values out, cudaStream_t stream);  // to -128 ... 127
// What is left of each value after its mean, in steps, as an integer from -128 to 127. Every position has one active
// value per output channel, in the group of channels that `groups` names for the parity of its row and column. Those
// with the index `skipped` or one below `lowest`, if there are indexes, become 0.
struct Choice final {
    fx::Values steps, means, indexes, before;
    int shift{0};
    std::array<int, 4> groups{};
    int skipped{0};
    int lowest{0};
};
[[nodiscard]] cudaError_t choose(View in, const Choice& by, int channels, fx::Values out, cudaStream_t stream);
// The same for all channels: the ones that are not active keep what `before` has, or become 0.
[[nodiscard]] cudaError_t update(View in, const Choice& by, fx::Values out, cudaStream_t stream);
// The reverse of `real`, rounded to the nearest and limited. Of the channels from `first` on, in the group of the
// output's channels that `groups` names for the parity of row and column.
struct Selection final {
    int first{0};
    std::array<int, 4> groups{};
    int shift{0};
    int least{0};
    int most{0};
};
[[nodiscard]] cudaError_t fixed(View in, const Selection& of, int channels, fx::Values out, cudaStream_t stream);
// The same as `fixed` and then `real`: halves, in dense planes or, where the size is a multiple of 8, in the place of `in`.
[[nodiscard]] cudaError_t rounded(View in, const Selection& of, View out, cudaStream_t stream);
// How many of the `count` ascending edges are not above each scale, or `skipped` for scales up to the threshold.
struct Edges final {
    const std::int32_t* values{nullptr};
    int count{0};
    int threshold{0};
    int skipped{0};
};
[[nodiscard]] cudaError_t index(View in, const Selection& of, const Edges& edges, int channels, fx::Values out,
                                cudaStream_t stream);
// `before`, or 0, with symbol + mean in place of the active values. Symbols and means have `given` channels: all of them
// or a group's worth. As halves they are multiplied by `steps`, if there are any.
struct Latent final {
    fx::Values symbols, means, before, steps;
    int given{0};
    int shift{0};
    std::array<int, 4> groups{};
};
[[nodiscard]] cudaError_t restore(const Latent& from, View out, cudaStream_t stream);
[[nodiscard]] cudaError_t restore(const Latent& from, int channels, int height, int width, fx::Values out, cudaStream_t stream);
// Integers from and to dense planes of bytes.
[[nodiscard]] cudaError_t widen(const std::uint8_t* in, bool with_sign, int channels, int height, int width, fx::Values out,
                                cudaStream_t stream);
[[nodiscard]] cudaError_t narrow(fx::Values in, int channels, int height, int width, std::uint8_t* out, cudaStream_t stream);
// symbol << 8 | index, as the entropy coder takes them
[[nodiscard]] cudaError_t rows(fx::Values symbols, fx::Values indexes, View out, cudaStream_t stream);

}  // namespace nvcr::cuda::ops
