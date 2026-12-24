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
[[nodiscard]] cudaError_t picture(const std::uint8_t* luma, const std::uint8_t* chroma, View out, cudaStream_t stream);
[[nodiscard]] cudaError_t real(fx::Values in, int shift, View out, cudaStream_t stream);
// Channels from `first` on of a picture in [0, 1], or the means of its 2x2 cells, rounded down.
[[nodiscard]] cudaError_t bytes(View in, int first, int factor, View out, cudaStream_t stream);
[[nodiscard]] cudaError_t pad(View in, View out, cudaStream_t stream);  // repeats the last row and column
[[nodiscard]] cudaError_t round(View in, int shift, fx::Values out, cudaStream_t stream);  // to -128 ... 127
// What is left of each value after its mean, in steps, as an integer from -128 to 127. Every position has one active
// value per output channel, in the group of channels that `groups` names for the parity of its row and column.
[[nodiscard]] cudaError_t choose(View in, fx::Values steps, fx::Values means, int shift, const std::array<int, 4>& groups,
                                 int channels, fx::Values out, cudaStream_t stream);
// symbol << 8 | index, as the entropy coder takes them
[[nodiscard]] cudaError_t rows(fx::Values symbols, fx::Values indexes, View out, cudaStream_t stream);

}  // namespace nvcr::cuda::ops
