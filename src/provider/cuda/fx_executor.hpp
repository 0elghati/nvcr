#pragma once

// Runs nvcr.fx.v1 stage programs (docs/spec/numerics-fx-v1.md) on one CUDA stream. The program files are all it needs.

#include "workspace.hpp"

#include "../../deterministic/fx_program.hpp"
#include "nvcr/common/error.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>

struct CUstream_st;

namespace nvcr::cuda {

// A batch-1 tensor in memory the GPU can reach, named as in its program.
struct FxTensor final {
    // Bytes, for a caller who knows that the values fit, and binary16 numbers, of which 1 is the program's 2^fa, are always
    // [channel][row][column]. A tensor that its program holds as wide numbers or bytes can also stay as the kernels pack
    // it, in packed_bytes() of memory that only they can read, if it has whole groups of 32 channels.
    enum class Type : std::uint8_t { int32, int8, uint8, half, wide, byte };

    std::string_view name;
    int channels{0};
    Extent extent;
    void* data{nullptr};
    // [row][column][channel], the order the kernels work in, instead of [channel][row][column].
    bool interleaved{false};
    Type type{Type::int32};

    // Interleaved tensors have whole groups of 32 channels, so both orders take the same memory.
    [[nodiscard]] static bool can_interleave(int channels) noexcept { return channels % 32 == 0; }
    [[nodiscard]] static std::size_t packed_bytes(Type type, int channels, Extent extent) noexcept;
};

class FxExecutor final {
public:
    // The kernels use the tensor cores of compute capability 8.0 and newer.
    [[nodiscard]] static bool runs_on(int compute_major) noexcept { return compute_major >= 8; }

    [[nodiscard]] static Result<std::unique_ptr<FxExecutor>> create(CUstream_st* stream);
    FxExecutor(const FxExecutor&) = delete;
    FxExecutor& operator=(const FxExecutor&) = delete;
    ~FxExecutor();

    // Proves from the weights that the kernels compute every node exactly, uploads them, and returns the program's
    // number. A program they cannot compute exactly is refused. Several threads can load programs at the same time.
    [[nodiscard]] Result<std::size_t> load(deterministic::fx::Program program);

    // How a program holds a tensor: int32, wide or byte.
    [[nodiscard]] FxTensor::Type type(std::size_t program, std::string_view tensor) const;

    // Enqueues the nodes that `outputs` need, starting from `inputs`. Any tensor of the program can be either, so a
    // caller can stop halfway and carry on from there. Inputs that no node needs are ignored. The index of a parameter
    // row is read right away, everything else in stream order.
    [[nodiscard]] Result<void> run(std::size_t program, std::span<const FxTensor> inputs,
                                   std::span<const FxTensor> outputs);

    // Enqueues a copy of a tensor's int32 values, or of those that it is packed from, into memory for them in either order.
    [[nodiscard]] Result<void> copy(const FxTensor& from, const FxTensor& to);

    // A value that leaves the profile's range fails its stage. The failure stays on record until it is cleared, so
    // one look after the last stage of a picture is enough. Both take effect in stream order; `host` is pinned memory.
    [[nodiscard]] Result<void> report_failure(std::uint32_t* host);
    [[nodiscard]] Result<void> clear_failure();

private:
    struct Impl;
    explicit FxExecutor(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace nvcr::cuda
