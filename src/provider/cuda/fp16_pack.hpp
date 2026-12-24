#pragma once

// FP16 GPU programs (format nvcr.fp16-pack.v1, docs/spec/fp16-pack-v1.md): one file with a codec's
// networks as lists of GPU steps, their half-precision weights, and the compiled kernels that run
// them. Reading and checking a pack needs no GPU.

#include "nvcr/common/error.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace nvcr::cuda {

struct Extent final {
    int height{0};
    int width{0};
    bool operator==(const Extent&) const = default;
};

struct Fp16Kernel final {
    std::string entry;
    std::size_t code{0};  // offset of the zero-terminated kernel text or binary in the pack's data
    int shared_bytes{0};
    int warps{0};
    int block_rows{0};     // output channels of one thread block
    int block_columns{0};  // and its columns
};

struct Fp16Layer final {
    std::size_t weights{0};  // offsets in the pack's data
    std::size_t bias{0};
    int kernel{0};  // of the pack; a block's depthwise layer has none
};

struct Fp16Step final {
    enum class Op : std::uint8_t { conv, block, unfold, shuffle, unshuffle, scale, concat };
    Op op{Op::conv};
    // A conv reads one tensor or two as if concatenated. A scaled step and `scale` end with the factors.
    std::vector<std::size_t> inputs;
    std::size_t output{0};
    bool scaled{false};             // conv, block
    bool clamped{false};            // shuffle: to [0, 1]
    int inner{0};                   // block: channels of its depthwise filter
    int hidden{0};                  // block: channels between the two products of its second half ...
    int chunks{1};                  // ... each the sum of this many
    int factor{1};                  // shuffle, unshuffle
    int kernel{1};                  // unfold
    int stride{1};
    int padding{0};
    std::vector<Fp16Layer> layers;  // conv: one; block: five
};

struct Fp16Program final {
    std::string name;
    std::vector<std::string> tensor_names;
    std::vector<int> channels;
    std::vector<std::size_t> inputs;
    std::vector<std::size_t> outputs;
    std::vector<Fp16Step> steps;

    // The tensor's index, or tensor_names.size().
    [[nodiscard]] std::size_t find(std::string_view tensor) const noexcept;
};

struct Fp16Pack final {
    // Reads a pack and checks every reference in it, so running a program needs no further checks.
    [[nodiscard]] static Result<Fp16Pack> load(const std::filesystem::path& path);

    std::vector<Fp16Kernel> kernels;
    std::vector<Fp16Program> programs;
    std::vector<std::byte> data;  // weights and kernels
};

using GivenExtent = std::pair<std::size_t, Extent>;

// The steps, in order, that `wanted` needs when `given` is available.
[[nodiscard]] Result<std::vector<std::size_t>> needed_steps(
    const Fp16Program& program, std::span<const std::size_t> given, std::span<const std::size_t> wanted);

// The size of every tensor those steps read or write.
[[nodiscard]] Result<std::vector<Extent>> infer_extents(
    const Fp16Program& program, std::span<const std::size_t> steps, std::span<const GivenExtent> given);

}  // namespace nvcr::cuda
