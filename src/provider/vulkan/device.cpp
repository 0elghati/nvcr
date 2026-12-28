#include "device.hpp"

#include "../../deterministic/parallel.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <cstring>
#include <string_view>

namespace nvcr::vulkan {
namespace {

constexpr std::string_view subsystem = "vulkan";

Error unavailable(std::string message) { return Error(ErrorCode::dependency_unavailable, std::move(message), std::string(subsystem)); }

// The bindings of set 1 that are uniform buffers, and their sizes in the shaders.
constexpr std::size_t window_bytes = 65536;

bool is_quick(Shader shader) { return shader <= Shader::quick_last_numbers; }
bool has_layer(Shader shader) { return shader <= Shader::fix_wide2; }

}  // namespace

// ---- buffers --------------------------------------------------------------------------------------------------------

Buffer::~Buffer() {
    const auto& vk = device_->vk;
    for (const auto& [part, view] : views_) vk.DestroyBufferView(device_->handle, view, nullptr);
    if (buffer_ != VK_NULL_HANDLE) vk.DestroyBuffer(device_->handle, buffer_, nullptr);
    if (memory_ != VK_NULL_HANDLE) vk.FreeMemory(device_->handle, memory_, nullptr);  // which also unmaps it
}

Result<void> Buffer::flush() const {
    if (coherent_ || data_ == nullptr) return {};
    VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, memory_, 0, VK_WHOLE_SIZE};
    const auto status = device_->vk.FlushMappedMemoryRanges(device_->handle, 1, &range);
    return status == VK_SUCCESS ? Result<void>{} : device_->error("vkFlushMappedMemoryRanges", status);
}

Result<void> Buffer::invalidate() const {
    if (coherent_ || data_ == nullptr) return {};
    VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, memory_, 0, VK_WHOLE_SIZE};
    const auto status = device_->vk.InvalidateMappedMemoryRanges(device_->handle, 1, &range);
    return status == VK_SUCCESS ? Result<void>{} : device_->error("vkInvalidateMappedMemoryRanges", status);
}

Result<VkBufferView> Buffer::texels(std::size_t offset, std::size_t bytes) {
    const std::scoped_lock lock(mutex_);
    auto& view = views_[{offset, bytes}];
    if (view != VK_NULL_HANDLE) return view;
    VkBufferViewCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO;
    info.buffer = buffer_;
    info.format = VK_FORMAT_R32G32B32A32_UINT;
    info.offset = offset;
    info.range = bytes;
    const auto status = device_->vk.CreateBufferView(device_->handle, &info, nullptr, &view);
    if (status != VK_SUCCESS) return device_->error("vkCreateBufferView", status);
    return view;
}

// ---- the device -----------------------------------------------------------------------------------------------------

Error Device::error(std::string_view operation, VkResult status) const {
    const bool memory = status == VK_ERROR_OUT_OF_HOST_MEMORY || status == VK_ERROR_OUT_OF_DEVICE_MEMORY;
    const char* why = memory ? "out of memory" : status == VK_ERROR_DEVICE_LOST ? "the device is lost"
        : status == VK_TIMEOUT ? "the GPU does not finish" : nullptr;
    return Error(memory ? ErrorCode::resource_exhausted : ErrorCode::backend_error,
                 std::string(operation) + " failed on " + name_ + ": " +
                     (why != nullptr ? std::string(why) : "VkResult " + std::to_string(static_cast<int>(status))),
                 std::string(subsystem));
}

Result<std::shared_ptr<Device>> Device::open(std::int32_t index) {
    std::shared_ptr<Device> device(new Device);
    if (auto done = device->initialize(index); !done) return done.error();
    return device;
}

Device::~Device() {
    if (handle != VK_NULL_HANDLE) {
        static_cast<void>(vk.DeviceWaitIdle(handle));
        for (const auto& [kind, pipeline] : pipelines_) {
            if (pipeline.handle != VK_NULL_HANDLE) vk.DestroyPipeline(handle, pipeline.handle, nullptr);
        }
        for (auto layout : {general_layout_, quick_layout_}) {
            if (layout != VK_NULL_HANDLE) vk.DestroyPipelineLayout(handle, layout, nullptr);
        }
        for (auto layout : {tensor_layout_, layer_layout_}) {
            if (layout != VK_NULL_HANDLE) vk.DestroyDescriptorSetLayout(handle, layout, nullptr);
        }
        vk.DestroyDevice(handle, nullptr);
    }
    if (instance_ != VK_NULL_HANDLE) vk.DestroyInstance(instance_, nullptr);
    // The library stays open: some drivers leave threads or exit handlers behind.
}

Result<void> Device::initialize(std::int32_t index) {
    for (const char* file : {"libvulkan.so.1", "libvulkan.so"}) {
        if (library_ == nullptr) library_ = dlopen(file, RTLD_NOW | RTLD_LOCAL);
    }
    if (library_ == nullptr) return unavailable("this system has no Vulkan loader (libvulkan.so)");
    const auto instance_function = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(library_, "vkGetInstanceProcAddr"));
    if (instance_function == nullptr) return unavailable("the Vulkan loader has no vkGetInstanceProcAddr");
    const auto version_of = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(instance_function(nullptr, "vkEnumerateInstanceVersion"));
    const auto create = reinterpret_cast<PFN_vkCreateInstance>(instance_function(nullptr, "vkCreateInstance"));
    std::uint32_t version = VK_API_VERSION_1_0;
    if (version_of != nullptr) static_cast<void>(version_of(&version));
    if (create == nullptr || version < VK_API_VERSION_1_1) return unavailable("the provider needs Vulkan 1.1 or newer");
    VkApplicationInfo application{};
    application.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    application.pApplicationName = "NVCR";
    application.apiVersion = std::min(version, static_cast<std::uint32_t>(VK_API_VERSION_1_3));
    VkInstanceCreateInfo instance{};
    instance.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instance.pApplicationInfo = &application;
    if (const auto status = create(&instance, nullptr, &instance_); status != VK_SUCCESS) return error("vkCreateInstance", status);
#define NVCR_VULKAN_FUNCTION(function)                                                                                 \
    vk.function = reinterpret_cast<PFN_vk##function>(instance_function(instance_, "vk" #function));                    \
    if (vk.function == nullptr) return unavailable("the Vulkan driver has no vk" #function);
    NVCR_VULKAN_INSTANCE_FUNCTIONS(NVCR_VULKAN_FUNCTION)
#undef NVCR_VULKAN_FUNCTION

    std::uint32_t count = 0;
    if (const auto status = vk.EnumeratePhysicalDevices(instance_, &count, nullptr); status != VK_SUCCESS) {
        return error("vkEnumeratePhysicalDevices", status);
    }
    std::vector<VkPhysicalDevice> devices(count);
    if (const auto status = vk.EnumeratePhysicalDevices(instance_, &count, devices.data()); status < VK_SUCCESS) {
        return error("vkEnumeratePhysicalDevices", status);
    }
    if (index < 0 || static_cast<std::uint32_t>(index) >= count) {
        return unavailable("there is no Vulkan device " + std::to_string(index) + " (of " + std::to_string(count) + ")");
    }
    physical_ = devices[static_cast<std::size_t>(index)];
    VkPhysicalDeviceProperties2 properties{};
    properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    vk.GetPhysicalDeviceProperties2(physical_, &properties);
    limits_ = properties.properties.limits;
    const auto api = properties.properties.apiVersion, driver = properties.properties.driverVersion;
    name_ = std::string(properties.properties.deviceName) + " (Vulkan " + std::to_string(VK_API_VERSION_MAJOR(api)) + "." +
        std::to_string(VK_API_VERSION_MINOR(api)) + ", driver " + std::to_string(driver) + ")";
    if (api < VK_API_VERSION_1_1) return unavailable(name_ + ": the provider needs Vulkan 1.1 or newer");
    vk.GetPhysicalDeviceMemoryProperties(physical_, &memory_);

    // What the shaders need, all of it or a clear refusal.
    std::uint32_t extension_count = 0;
    static_cast<void>(vk.EnumerateDeviceExtensionProperties(physical_, nullptr, &extension_count, nullptr));
    std::vector<VkExtensionProperties> extensions(extension_count);
    static_cast<void>(vk.EnumerateDeviceExtensionProperties(physical_, nullptr, &extension_count, extensions.data()));
    const bool products_extension = std::any_of(extensions.begin(), extensions.end(), [](const auto& extension) {
        return std::string_view(extension.extensionName) == VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME;
    });
    const bool products_core = api >= VK_API_VERSION_1_3 && application.apiVersion >= VK_API_VERSION_1_3;
    VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR products{};
    products.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR;
    VkPhysicalDeviceFeatures2 features{};
    features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    if (products_extension || products_core) features.pNext = &products;
    vk.GetPhysicalDeviceFeatures2(physical_, &features);
    std::string missing;
    const auto need = [&](bool there, const std::string& what) {
        if (!there) missing += (missing.empty() ? "" : ", ") + what;
    };
    need(products.shaderIntegerDotProduct == VK_TRUE, "integer dot products (VK_KHR_shader_integer_dot_product)");
    need(features.features.shaderInt64 == VK_TRUE, "64-bit integers in shaders (shaderInt64)");
    need(limits_.maxPerStageDescriptorStorageBuffers >= tensor_slots, "12 storage buffers per shader");
    need(limits_.maxBoundDescriptorSets >= 2U, "2 descriptor sets");
    need(limits_.maxComputeWorkGroupInvocations >= 64U && limits_.maxComputeWorkGroupSize[0] >= 64U &&
             limits_.maxComputeWorkGroupSize[1] >= 64U, "groups of 64 threads");
    std::uint32_t family_count = 0;
    vk.GetPhysicalDeviceQueueFamilyProperties(physical_, &family_count, nullptr);
    std::vector<VkQueueFamilyProperties> families(family_count);
    vk.GetPhysicalDeviceQueueFamilyProperties(physical_, &family_count, families.data());
    const auto computes = std::find_if(families.begin(), families.end(), [](const auto& f) { return (f.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0U; });
    need(computes != families.end(), "a compute queue");
    if (!missing.empty()) {
        return Error(ErrorCode::incompatible_target, name_ + " cannot run the vulkan provider; it has no " + missing, std::string(subsystem));
    }
    family_ = static_cast<std::uint32_t>(computes - families.begin());
    quick_ = features.features.shaderUniformBufferArrayDynamicIndexing == VK_TRUE && limits_.maxUniformBufferRange >= window_bytes &&
        limits_.maxPerStageDescriptorUniformBuffers >= weight_windows + layer_slots &&
        limits_.maxDescriptorSetUniformBuffers >= weight_windows + layer_slots &&
        limits_.maxPerStageDescriptorStorageBuffers >= tensor_slots + 2U && limits_.maxPerStageDescriptorSampledImages >= 2U &&
        limits_.maxPerStageResources >= tensor_slots + weight_windows + layer_slots;

    const float priority = 1.0F;
    VkDeviceQueueCreateInfo queue{};
    queue.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue.queueFamilyIndex = family_;
    queue.queueCount = 1;
    queue.pQueuePriorities = &priority;
    VkPhysicalDeviceFeatures2 wanted{};
    wanted.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    products.pNext = nullptr;
    wanted.pNext = &products;
    wanted.features.shaderInt64 = VK_TRUE;
    wanted.features.shaderUniformBufferArrayDynamicIndexing = quick_ ? VK_TRUE : VK_FALSE;
    const char* const extension = VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME;
    VkDeviceCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    info.pNext = &wanted;
    info.queueCreateInfoCount = 1;
    info.pQueueCreateInfos = &queue;
    info.enabledExtensionCount = products_extension ? 1U : 0U;
    info.ppEnabledExtensionNames = &extension;
    // A desktop driver now and then loses a device while it creates it; the next one works.
    auto created = VK_ERROR_DEVICE_LOST;
    for (int tries = 0; created == VK_ERROR_DEVICE_LOST && tries < 3; ++tries) created = vk.CreateDevice(physical_, &info, nullptr, &handle);
    if (created != VK_SUCCESS) return error("vkCreateDevice", created);
#define NVCR_VULKAN_FUNCTION(function)                                                                                 \
    vk.function = reinterpret_cast<PFN_vk##function>(vk.GetDeviceProcAddr(handle, "vk" #function));                    \
    if (vk.function == nullptr) return unavailable(name_ + " has no vk" #function);
    NVCR_VULKAN_DEVICE_FUNCTIONS(NVCR_VULKAN_FUNCTION)
#undef NVCR_VULKAN_FUNCTION
    vk.GetDeviceQueue(handle, family_, 0, &queue_);

    const auto describe = [&](std::span<const VkDescriptorSetLayoutBinding> bindings, VkDescriptorSetLayout& layout) -> Result<void> {
        VkDescriptorSetLayoutCreateInfo set{};
        set.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        set.bindingCount = static_cast<std::uint32_t>(bindings.size());
        set.pBindings = bindings.data();
        const auto status = vk.CreateDescriptorSetLayout(handle, &set, nullptr, &layout);
        return status == VK_SUCCESS ? Result<void>{} : error("vkCreateDescriptorSetLayout", status);
    };
    const auto binding = [](std::uint32_t slot, VkDescriptorType type, std::uint32_t descriptors) {
        return VkDescriptorSetLayoutBinding{slot, type, descriptors, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    };
    std::vector<VkDescriptorSetLayoutBinding> tensors, constants;
    for (std::uint32_t slot = 0; slot < tensor_slots; ++slot) {
        tensors.push_back(binding(slot, slot == texel_slot ? VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1));
    }
    if (auto done = describe(tensors, tensor_layout_); !done) return done;
    if (quick_) {  // the weights' windows, pairs, starts, scales, ratios, check rows, rows, shared scales
        constants.push_back(binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, weight_windows));
        for (std::uint32_t slot = 1; slot < 5U; ++slot) constants.push_back(binding(slot, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1));
        constants.push_back(binding(5, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1));
        for (std::uint32_t slot = 6; slot < layer_slots; ++slot) constants.push_back(binding(slot, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1));
        if (auto done = describe(constants, layer_layout_); !done) return done;
    }
    const std::array sets{tensor_layout_, layer_layout_};
    const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes};
    for (const bool layered : {false, true}) {
        if (layered && !quick_) continue;
        VkPipelineLayoutCreateInfo layout{};
        layout.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        layout.setLayoutCount = layered ? 2U : 1U;
        layout.pSetLayouts = sets.data();
        layout.pushConstantRangeCount = 1;
        layout.pPushConstantRanges = &push;
        const auto status = vk.CreatePipelineLayout(handle, &layout, nullptr, layered ? &quick_layout_ : &general_layout_);
        if (status != VK_SUCCESS) return error("vkCreatePipelineLayout", status);
    }
    return {};
}

Result<Pipeline> Device::compile(Kind kind) const {
    const auto shader = kind.shader;
    const auto code = shader_code(shader);
    VkShaderModuleCreateInfo source{};
    source.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    source.codeSize = code.size_bytes();
    source.pCode = code.data();
    VkShaderModule module{};
    if (const auto status = vk.CreateShaderModule(handle, &source, nullptr, &module); status != VK_SUCCESS) {
        return error("vkCreateShaderModule", status);
    }
    // The size of the quick shaders' array of windows is a constant that the device has already shown to have room for.
    Pipeline made{VK_NULL_HANDLE, has_layer(shader) ? quick_layout_ : general_layout_};
    VkComputePipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    info.stage.module = module;
    info.stage.pName = "main";
    info.layout = made.layout;
    const VkSpecializationMapEntry entry{0, 0, sizeof kind.steps};
    const VkSpecializationInfo constants{1, &entry, sizeof kind.steps, &kind.steps};
    if (kind.steps != 0) info.stage.pSpecializationInfo = &constants;
    const auto status = vk.CreateComputePipelines(handle, VK_NULL_HANDLE, 1, &info, nullptr, &made.handle);
    vk.DestroyShaderModule(handle, module, nullptr);
    if (status != VK_SUCCESS) return error("vkCreateComputePipelines (shader " + std::to_string(static_cast<int>(shader)) + ")", status);
    return made;
}

Pipeline Device::pipeline(Kind kind) const {
    const std::scoped_lock lock(pipeline_mutex_);
    const auto found = pipelines_.find(kind);
    return found == pipelines_.end() ? Pipeline{} : found->second;
}

Result<void> Device::prepare(std::span<const Kind> kinds) {
    std::vector<Kind> wanted;
    for (const auto kind : kinds) {
        if (pipeline(kind).handle == VK_NULL_HANDLE && (quick_ || !has_layer(kind.shader)) &&
            std::find(wanted.begin(), wanted.end(), kind) == wanted.end()) {
            wanted.push_back(kind);
        }
    }
    // The ones that take a compiler longest come first.
    std::stable_partition(wanted.begin(), wanted.end(), [](Kind kind) { return is_quick(kind.shader); });
    std::vector<Result<Pipeline>> made(wanted.size(), Pipeline{});
    deterministic::parallel_for(static_cast<std::int32_t>(wanted.size()), [&](std::int32_t item) {
        const auto at = static_cast<std::size_t>(item);
        made[at] = compile(wanted[at]);
    });
    Result<void> done;
    const std::scoped_lock lock(pipeline_mutex_);
    for (std::size_t k = 0; k < wanted.size(); ++k) {
        if (!made[k]) done = made[k].error();
        else if (!pipelines_.emplace(wanted[k], made[k].value()).second) vk.DestroyPipeline(handle, made[k].value().handle, nullptr);  // another thread's is there
    }
    return done;
}

Result<std::shared_ptr<Buffer>> Device::allocate(std::size_t bytes, bool host) {
    std::shared_ptr<Buffer> made(new Buffer(shared_from_this()));
    made->size_ = (std::max<std::size_t>(bytes, 1) + alignment - 1) / alignment * alignment;
    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = made->size_;
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT |
        VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (const auto status = vk.CreateBuffer(handle, &info, nullptr, &made->buffer_); status != VK_SUCCESS) return error("vkCreateBuffer", status);
    VkMemoryRequirements needs{};
    vk.GetBufferMemoryRequirements(handle, made->buffer_, &needs);
    // The host reads results, which takes very long from memory that its caches do not hold.
    constexpr VkMemoryPropertyFlags seen = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, coherent = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                    cached = VK_MEMORY_PROPERTY_HOST_CACHED_BIT, local = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    const auto choices = host ? std::vector<VkMemoryPropertyFlags>{seen | coherent | cached, seen | cached, seen | coherent}
                              : std::vector<VkMemoryPropertyFlags>{local, 0};
    VkResult status = VK_ERROR_OUT_OF_DEVICE_MEMORY;
    for (const auto choice : choices) {
        for (std::uint32_t type = 0; type < memory_.memoryTypeCount && made->memory_ == VK_NULL_HANDLE; ++type) {
            const auto flags = memory_.memoryTypes[type].propertyFlags;
            if ((needs.memoryTypeBits >> type & 1U) == 0U || (flags & choice) != choice) continue;
            if ((flags & (VK_MEMORY_PROPERTY_PROTECTED_BIT | VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT)) != 0U) continue;
            VkMemoryAllocateInfo memory{};
            memory.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            memory.allocationSize = needs.size;
            memory.memoryTypeIndex = type;
            status = vk.AllocateMemory(handle, &memory, nullptr, &made->memory_);
            made->coherent_ = (flags & coherent) != 0U;
        }
    }
    if (made->memory_ == VK_NULL_HANDLE) return error("vkAllocateMemory of " + std::to_string(needs.size) + " bytes", status);
    status = vk.BindBufferMemory(handle, made->buffer_, made->memory_, 0);
    if (status != VK_SUCCESS) return error("vkBindBufferMemory", status);
    if (host) {
        void* data = nullptr;
        status = vk.MapMemory(handle, made->memory_, 0, VK_WHOLE_SIZE, 0, &data);
        if (status != VK_SUCCESS) return error("vkMapMemory", status);
        made->data_ = static_cast<std::byte*>(data);
    }
    return made;
}

Result<void> Device::submit(VkCommandBuffer commands, VkFence fence) {
    VkSubmitInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    info.commandBufferCount = 1;
    info.pCommandBuffers = &commands;
    const std::scoped_lock lock(queue_mutex_);
    const auto status = vk.QueueSubmit(queue_, 1, &info, fence);
    return status == VK_SUCCESS ? Result<void>{} : error("vkQueueSubmit", status);
}

void Device::wait_idle() {
    const std::scoped_lock lock(queue_mutex_);
    static_cast<void>(vk.DeviceWaitIdle(handle));
}

}  // namespace nvcr::vulkan
