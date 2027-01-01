#pragma once

// FP16 GPU programs (format nvcr.fp16-pack.v4, docs/spec/fp16-pack.md): one file with a codec's
// networks as lists of GPU steps, their half-precision weights, and the compiled kernels that run
// them. Reading and checking a pack needs no GPU.

#include "workspace.hpp"

#include "nvcr/common/error.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace nvcr::cuda {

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

enum class Fp16Type : std::uint8_t { half, int32, uint8, int16 };

struct Fp16Step final {
    // From `picture` on: conversions at the edges of a program, and the integers an encoder decides on.
    enum class Op : std::uint8_t {
        conv, block, unfold, shuffle, unshuffle, scale, concat, picture, real, bytes, pad, round, choose, update, rows,
        fixed, index, restore, crop
    };
    Op op{Op::conv};
    // A conv reads one tensor or two as if concatenated. A scaled step and `scale` end with the factors.
    std::vector<std::size_t> inputs;
    std::size_t output{0};
    bool scaled{false};             // conv, block
    bool clamped{false};            // shuffle: to [0, 1]
    int inner{0};                   // block: channels of its depthwise filter
    int hidden{0};                  // block: channels between the two products of its second half ...
    int chunks{1};                  // ... each the sum of this many
    int factor{1};                  // shuffle, unshuffle, bytes; pad: what the size becomes a multiple of
    int first{0};                   // bytes: the first channel of each picture; fixed, index: the first channel
    bool centered{false};           // picture, bytes: the pictures lie in [-1/2, 1/2] instead of [0, 1]
    int shift{0};                   // of integers, which count 2^-shift
    std::array<int, 4> groups{};    // the channel group that is active at each parity of row and column
    int skipped{0};                 // choose, update, index: the index of values that are not coded,
    int lowest{0};                  // like all below this one
    int least{0};                   // fixed: limits
    int most{0};
    std::size_t edges{0};           // index: offset of the int32 scales from which on the index is one more,
    int edge_count{0};
    int threshold{0};               // and the largest scale that is not coded
    int kernel{1};                  // unfold
    int stride{1};
    int padding{0};
    std::vector<Fp16Layer> layers;  // conv: one; block: five
};

struct Fp16Program final {
    std::string name;
    std::vector<std::string> tensor_names;
    std::vector<int> channels;
    std::vector<Fp16Type> types;  // all but `half` only as inputs and outputs of the program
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
    std::span<const std::byte> data;  // weights and kernels
    std::shared_ptr<const void> file;  // what load() keeps them in
};

using GivenExtent = std::pair<std::size_t, Extent>;

// The steps, in order, that `wanted` needs when `given` is available.
[[nodiscard]] Result<std::vector<std::size_t>> needed_steps(
    const Fp16Program& program, std::span<const std::size_t> given, std::span<const std::size_t> wanted);

// The size of every tensor those steps read or write.
[[nodiscard]] Result<std::vector<Extent>> infer_extents(
    const Fp16Program& program, std::span<const std::size_t> steps, std::span<const GivenExtent> given);

}  // namespace nvcr::cuda
