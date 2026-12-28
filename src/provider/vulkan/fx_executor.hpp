#pragma once

// Runs programs of nvcr.fx.v1 and nvcr.fx.v2 (docs/spec/numerics-fx-v1.md, numerics-fx-v2.md) on a Vulkan device.

#include "device.hpp"

#include "../../deterministic/fx_program.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <shared_mutex>
#include <span>
#include <string>
#include <vector>

namespace nvcr::vulkan {

namespace fx = deterministic::fx;

enum class HostType : std::int32_t { int32, int8, uint8, half };  // as in host_load.comp and host_store.comp

// A batch-1 tensor that goes into a program or comes out of it.
struct FxTensor final {
    std::string name;
    int channels{0};
    int height{0};
    int width{0};
    bool output{false};
    std::shared_ptr<Buffer> memory;
    // In memory that the host sees: [channel][row][column] from `offset` bytes on, a multiple of 4. Of halves, 1 is the
    // program's 2^fa. Otherwise as the shaders hold it, in `form`.
    bool host{false};
    HostType type{HostType::int32};
    std::size_t offset{0};
    fx::Type form{fx::Type::int32};
};

// How much memory the shaders need for a tensor.
[[nodiscard]] std::size_t held_bytes(fx::Type form, int channels, int height, int width);

// What the GPU gets to do for one stage, and all that it uses meanwhile. Can be used again.
class Run final {
public:
    [[nodiscard]] static Result<std::unique_ptr<Run>> create(std::shared_ptr<Device> device);
    ~Run();
    Run(const Run&) = delete;
    Run& operator=(const Run&) = delete;

    [[nodiscard]] bool done() const;
    [[nodiscard]] Result<void> wait() const;
    // What the shaders reported: see common.glsl.
    [[nodiscard]] Result<std::uint32_t> report() const;

private:
    friend class FxExecutor;
    explicit Run(std::shared_ptr<Device> device) : device_(std::move(device)) {}
    [[nodiscard]] Result<void> begin();
    [[nodiscard]] Result<VkCommandBuffer> commands();  // what is being recorded
    [[nodiscard]] Result<void> send(bool last);
    [[nodiscard]] Result<VkDescriptorSet> descriptors();

    std::shared_ptr<Device> device_;
    VkCommandPool pool_{};
    std::vector<VkCommandBuffer> commands_;
    std::size_t sent_{0};
    bool recording_{false};
    std::vector<VkDescriptorPool> descriptor_pools_;
    std::size_t descriptor_count_{0};
    VkFence fence_{};
    std::shared_ptr<Buffer> report_;
    std::vector<std::shared_ptr<Buffer>> kept_;
};

inline constexpr std::uint32_t out_of_range = 1, check_failed = 2, list_full = 4;  // the bits of a report

class FxExecutor final {
public:
    explicit FxExecutor(std::shared_ptr<Device> device);
    ~FxExecutor();
    FxExecutor(const FxExecutor&) = delete;
    FxExecutor& operator=(const FxExecutor&) = delete;

    // Refuses a program that the shaders cannot compute exactly. Several threads can load programs at the same time.
    // `change` is for tests: it can damage the constants on their way to the device, of which the first node's weights
    // come first.
    [[nodiscard]] Result<std::size_t> load(fx::Program program, void (*change)(std::span<std::byte>) = nullptr);
    // How a program holds a tensor; int32 if it has none of that name.
    [[nodiscard]] fx::Type form(std::size_t program, std::string_view tensor) const;

    // Starts the nodes that the outputs need, from the inputs; any tensor of the program can be either. The index of a row
    // or set of parameters is read from the host's memory right away. `quick` allows the shaders whose results are only
    // right if the run's report says nothing else.
    [[nodiscard]] Result<void> start(std::size_t program, std::span<const FxTensor> tensors, bool quick, Run& run);

private:
    struct Loaded;
    [[nodiscard]] const Loaded& loaded(std::size_t program) const;
    [[nodiscard]] Result<void> record(std::size_t program, std::span<const FxTensor> tensors, bool quick, Run& run);
    std::shared_ptr<Device> device_;
    mutable std::shared_mutex mutex_;
    std::vector<std::unique_ptr<Loaded>> programs_;
    std::shared_ptr<Buffer> workspace_;
};

}  // namespace nvcr::vulkan
