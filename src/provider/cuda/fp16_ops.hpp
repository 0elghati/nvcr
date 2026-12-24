#pragma once

// The steps of FP16 programs that are not matrix products. Tensors are [channels, columns] with `stride`
// columns between channels; every stride is a multiple of 16 and a column is one picture position.

#include <cuda_runtime.h>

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

}  // namespace nvcr::cuda::ops
