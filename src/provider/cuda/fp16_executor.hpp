#pragma once

// Runs the programs of an FP16 pack on one CUDA stream.

#include "fp16_pack.hpp"

#include <memory>
#include <span>
#include <string_view>
#include <vector>

struct CUstream_st;

namespace nvcr::cuda {

// A batch-1 NCHW tensor in device memory, of the name and type its program gives it.
struct Fp16Tensor final {
    std::string_view name;
    int channels{0};
    Extent extent;
    void* data{nullptr};
    bool interleaved{false};  // 32-bit integers only: [row][column][channel], see FxTensor
    bool halves{false};       // 32-bit integers that only `fixed` makes and `real` reads: kept as the numbers they stand for
};

class Fp16Executor final {
public:
    // Uploads the weights and loads the kernels on the current device.
    [[nodiscard]] static Result<std::unique_ptr<Fp16Executor>> create(Fp16Pack pack, CUstream_st* stream);
    Fp16Executor(const Fp16Executor&) = delete;
    Fp16Executor& operator=(const Fp16Executor&) = delete;
    ~Fp16Executor();

    [[nodiscard]] std::span<const Fp16Program> programs() const noexcept;

    // Sizes of the wanted tensors for the given inputs, whose data may still be missing.
    [[nodiscard]] Result<std::vector<Extent>> extents(
        const Fp16Program& program, std::span<const Fp16Tensor> inputs, std::span<const std::string_view> wanted);

    // Enqueues the steps that `outputs` need, starting from `inputs`. Any tensor of the program can
    // be either, so a caller can stop halfway and carry on from there. Inputs that no step needs are
    // ignored. The outputs are complete in stream order.
    [[nodiscard]] Result<void> run(
        const Fp16Program& program, std::span<const Fp16Tensor> inputs, std::span<const Fp16Tensor> outputs);

private:
    struct Impl;
    explicit Fp16Executor(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace nvcr::cuda
