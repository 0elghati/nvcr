#pragma once

// A Vulkan device for compute: what the provider's shaders need of one, its memory, and their pipelines. The Vulkan loader
// is opened at run time, so that NVCR also starts where there is none.

#include "nvcr/common/error.hpp"

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace nvcr::vulkan {

#define NVCR_VULKAN_INSTANCE_FUNCTIONS(X)                                                                              \
    X(DestroyInstance) X(EnumeratePhysicalDevices) X(GetPhysicalDeviceProperties2) X(GetPhysicalDeviceFeatures2)       \
    X(GetPhysicalDeviceMemoryProperties) X(GetPhysicalDeviceQueueFamilyProperties) X(EnumerateDeviceExtensionProperties) \
    X(CreateDevice) X(GetDeviceProcAddr)
#define NVCR_VULKAN_DEVICE_FUNCTIONS(X)                                                                                \
    X(DestroyDevice) X(GetDeviceQueue) X(DeviceWaitIdle) X(QueueSubmit) X(AllocateMemory) X(FreeMemory) X(MapMemory)   \
    X(FlushMappedMemoryRanges) X(InvalidateMappedMemoryRanges) X(CreateBuffer) X(DestroyBuffer)                        \
    X(GetBufferMemoryRequirements) X(BindBufferMemory) X(CreateBufferView) X(DestroyBufferView) X(CreateShaderModule)  \
    X(DestroyShaderModule) X(CreatePipelineLayout) X(DestroyPipelineLayout) X(CreateComputePipelines) X(DestroyPipeline) \
    X(CreateDescriptorSetLayout) X(DestroyDescriptorSetLayout) X(CreateDescriptorPool) X(DestroyDescriptorPool)        \
    X(ResetDescriptorPool) X(AllocateDescriptorSets) X(UpdateDescriptorSets) X(CreateCommandPool) X(DestroyCommandPool) \
    X(AllocateCommandBuffers) X(BeginCommandBuffer) X(EndCommandBuffer) X(CreateFence) X(DestroyFence) X(ResetFences)  \
    X(WaitForFences) X(GetFenceStatus) X(CmdBindPipeline) X(CmdBindDescriptorSets) X(CmdPushConstants) X(CmdDispatch)  \
    X(CmdDispatchIndirect) X(CmdPipelineBarrier) X(CmdCopyBuffer) X(CmdUpdateBuffer)

struct Functions final {
#define NVCR_VULKAN_FUNCTION(name) PFN_vk##name name{};
    NVCR_VULKAN_INSTANCE_FUNCTIONS(NVCR_VULKAN_FUNCTION)
    NVCR_VULKAN_DEVICE_FUNCTIONS(NVCR_VULKAN_FUNCTION)
#undef NVCR_VULKAN_FUNCTION
};

enum class Shader : std::uint8_t {
    quick_curve1, quick_curve2, quick_curve4, quick_wide0, quick_wide1, quick_wide2,  // gemm8, and in the same order
    quick_last_bytes, quick_last_numbers,                                              // that need no second pass
    fix_curve1, fix_curve2, fix_curve4, fix_wide0, fix_wide1, fix_wide2,              // what those were not sure about
    plain, depthwise8, rescale, digits, gemm, depthwise3x3, integers, move, host_load, host_store,
};
inline constexpr std::size_t shader_count = static_cast<std::size_t>(Shader::host_store) + 1U;
// What a pipeline is made for. A quick shader is much faster if the compiler knows how many inputs a layer has.
struct Kind final {
    Shader shader{};
    std::int32_t steps{0};  // inputs / 4 for the quick shaders, else 0
    auto operator<=>(const Kind&) const = default;
};

inline constexpr std::size_t alignment = 256;     // no device asks for more
inline constexpr std::uint32_t tensor_slots = 12;  // bindings of set 0; one of them is the texel buffer
inline constexpr std::uint32_t texel_slot = 9;
inline constexpr std::uint32_t layer_slots = 8;    // bindings of set 1, a layer's constants for the quick shaders
inline constexpr std::uint32_t weight_windows = 32;
inline constexpr std::uint32_t push_bytes = 128;

class Device;

class Buffer final {
public:
    ~Buffer();
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    [[nodiscard]] VkBuffer handle() const noexcept { return buffer_; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] std::byte* data() const noexcept { return data_; }  // null unless the host can see it
    // Makes what one side has written visible to the other. Nothing to do on most devices.
    [[nodiscard]] Result<void> flush() const;
    [[nodiscard]] Result<void> invalidate() const;
    // Texels of four 32-bit integers in a part of the buffer.
    [[nodiscard]] Result<VkBufferView> texels(std::size_t offset, std::size_t bytes);

private:
    friend class Device;
    explicit Buffer(std::shared_ptr<Device> device) : device_(std::move(device)) {}
    std::shared_ptr<Device> device_;
    VkBuffer buffer_{};
    VkDeviceMemory memory_{};
    std::size_t size_{0};
    std::byte* data_{nullptr};
    bool coherent_{true};
    std::mutex mutex_;
    std::map<std::pair<std::size_t, std::size_t>, VkBufferView> views_;
};

struct Pipeline final {
    VkPipeline handle{};
    VkPipelineLayout layout{};
};

class Device final : public std::enable_shared_from_this<Device> {
public:
    // The index counts the devices that the system lists. Fails when the shaders cannot run there, and says what is missing.
    [[nodiscard]] static Result<std::shared_ptr<Device>> open(std::int32_t index);
    ~Device();
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    [[nodiscard]] const std::string& name() const noexcept { return name_; }  // with its driver
    [[nodiscard]] const VkPhysicalDeviceLimits& limits() const noexcept { return limits_; }
    // Whether the quick shaders can run here.
    [[nodiscard]] bool quick() const noexcept { return quick_; }

    [[nodiscard]] Result<std::shared_ptr<Buffer>> allocate(std::size_t bytes, bool host);
    // Compiles what is not compiled yet, side by side.
    [[nodiscard]] Result<void> prepare(std::span<const Kind> kinds);
    [[nodiscard]] Pipeline pipeline(Kind kind) const;
    [[nodiscard]] VkDescriptorSetLayout tensor_layout() const noexcept { return tensor_layout_; }
    [[nodiscard]] VkDescriptorSetLayout layer_layout() const noexcept { return layer_layout_; }
    [[nodiscard]] std::uint32_t queue_family() const noexcept { return family_; }

    [[nodiscard]] Result<void> submit(VkCommandBuffer commands, VkFence fence);
    void wait_idle();
    [[nodiscard]] Error error(std::string_view operation, VkResult status) const;

    Functions vk;
    VkDevice handle{};

private:
    Device() = default;
    [[nodiscard]] Result<void> initialize(std::int32_t index);
    [[nodiscard]] Result<Pipeline> compile(Kind kind) const;

    void* library_{nullptr};
    VkInstance instance_{};
    VkPhysicalDevice physical_{};
    VkPhysicalDeviceMemoryProperties memory_{};
    VkPhysicalDeviceLimits limits_{};
    std::string name_;
    bool quick_{false};
    std::uint32_t family_{0};
    VkQueue queue_{};
    std::mutex queue_mutex_;
    mutable std::mutex pipeline_mutex_;
    VkDescriptorSetLayout tensor_layout_{};
    VkDescriptorSetLayout layer_layout_{};
    VkPipelineLayout general_layout_{};
    VkPipelineLayout quick_layout_{};
    std::map<Kind, Pipeline> pipelines_;
};

[[nodiscard]] std::span<const std::uint32_t> shader_code(Shader shader);

}  // namespace nvcr::vulkan
