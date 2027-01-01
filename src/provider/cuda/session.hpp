#pragma once

// A provider session that runs nvcr.fx.v1 stages and the programs of FP16 packs with NVCR's own kernels, on one CUDA
// stream. A provider that also runs other kinds of stages derives its session from it.

#include "fp16_executor.hpp"
#include "fx_executor.hpp"
#include "memory.hpp"

#include "nvcr/common/error.hpp"
#include "nvcr/provider/experimental/session.hpp"
#include "nvcr/runtime/packet.hpp"

#include <cuda_runtime_api.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace nvcr::cuda {

namespace fs = std::filesystem;
namespace session_api = provider::experimental;

[[nodiscard]] Error cuda_error(std::string_view operation, cudaError_t status);

struct ProfileStage final {
    std::string name;
    double cpu_ms{};
    double cuda_ms{};
    bool has_cuda{};
};

struct ProfileCounters final {
    std::size_t allocations{};
    std::size_t allocation_bytes{};
    std::size_t h2d_copies{};
    std::size_t h2d_bytes{};
    std::size_t d2h_copies{};
    std::size_t d2h_bytes{};
    std::size_t d2d_copies{};
    std::size_t d2d_bytes{};
    std::size_t synchronizations{};
};

struct PendingCudaStage final {
    std::string name;
    cudaEvent_t start{};
    cudaEvent_t stop{};
};

class BackendProfiler final {
public:
    explicit BackendProfiler(bool enabled) : enabled_(enabled) {}

    [[nodiscard]] bool enabled() const noexcept { return enabled_; }

    void begin(std::string operation, FrameType frame_type, std::uint64_t frame_index) {
        operation_ = std::move(operation);
        frame_type_ = frame_type;
        frame_index_ = frame_index;
        counters_ = {};
        stages_.clear();
        pending_cuda_stages_.clear();
    }

    void record_allocation(std::size_t bytes) noexcept {
        if (!enabled_) return;
        ++counters_.allocations;
        counters_.allocation_bytes += bytes;
    }

    void record_transfer(cudaMemcpyKind kind, std::size_t bytes) noexcept {
        if (!enabled_) return;
        switch (kind) {
        case cudaMemcpyHostToDevice:
            ++counters_.h2d_copies;
            counters_.h2d_bytes += bytes;
            break;
        case cudaMemcpyDeviceToHost:
            ++counters_.d2h_copies;
            counters_.d2h_bytes += bytes;
            break;
        case cudaMemcpyDeviceToDevice:
            ++counters_.d2d_copies;
            counters_.d2d_bytes += bytes;
            break;
        default:
            break;
        }
    }

    void record_synchronization() noexcept {
        if (enabled_) ++counters_.synchronizations;
    }

    void record_cpu_stage(std::string name, double cpu_ms) {
        if (!enabled_) return;
        stages_.push_back(ProfileStage{std::move(name), cpu_ms, 0.0, false});
    }

    void record_cuda_stage(std::string name, cudaEvent_t start, cudaEvent_t stop) {
        if (!enabled_) return;
        pending_cuda_stages_.push_back(PendingCudaStage{std::move(name), start, stop});
    }

    void finish() noexcept {
        if (!enabled_) return;
        for (auto& pending : pending_cuda_stages_) {
            const auto synchronized = cudaEventSynchronize(pending.stop);
            float elapsed_ms = 0.0F;
            if (synchronized == cudaSuccess) {
                static_cast<void>(cudaEventElapsedTime(&elapsed_ms, pending.start, pending.stop));
            }
            static_cast<void>(cudaEventDestroy(pending.start));
            static_cast<void>(cudaEventDestroy(pending.stop));
            stages_.push_back(ProfileStage{
                std::move(pending.name), 0.0, static_cast<double>(elapsed_ms),
                synchronized == cudaSuccess});
        }
        pending_cuda_stages_.clear();

        const char type = frame_type_ == FrameType::intra ? 'I' : 'P';
        std::clog << "[nvcr.profile] " << operation_ << " frame=" << frame_index_
                  << " type=" << type
                  << " allocs=" << counters_.allocations
                  << " alloc_bytes=" << counters_.allocation_bytes
                  << " h2d=" << counters_.h2d_copies << '/' << counters_.h2d_bytes
                  << " d2h=" << counters_.d2h_copies << '/' << counters_.d2h_bytes
                  << " d2d=" << counters_.d2d_copies << '/' << counters_.d2d_bytes
                  << " syncs=" << counters_.synchronizations << '\n';
        for (const auto& stage : stages_) {
            std::clog << "[nvcr.profile] stage " << stage.name;
            if (stage.cpu_ms > 0.0) {
                std::clog << " cpu_ms=" << std::fixed << std::setprecision(3)
                          << stage.cpu_ms;
            }
            if (stage.has_cuda) {
                std::clog << " cuda_ms=" << std::fixed << std::setprecision(3)
                          << stage.cuda_ms;
            }
            std::clog << '\n';
        }
    }

private:
    bool enabled_{};
    std::string operation_;
    FrameType frame_type_{FrameType::intra};
    std::uint64_t frame_index_{};
    ProfileCounters counters_;
    std::vector<ProfileStage> stages_;
    std::vector<PendingCudaStage> pending_cuda_stages_;
};

struct CudaStreamOwner final {
    ~CudaStreamOwner() {
        if (stream == nullptr) return;
        static_cast<void>(cudaStreamSynchronize(stream));
        static_cast<void>(cudaStreamDestroy(stream));
    }

    cudaStream_t stream{};
};

extern thread_local cudaStream_t allocation_stream;
extern thread_local BackendProfiler* active_profiler;
extern thread_local std::shared_ptr<CudaStreamOwner> allocation_stream_owner;

// Routes this thread's CUDA allocations to a stream, whose owner the buffers keep alive.
class AllocationScope final {
public:
    AllocationScope(cudaStream_t stream, BackendProfiler* profiler, std::shared_ptr<CudaStreamOwner> stream_owner)
        : previous_stream_(std::exchange(allocation_stream, stream)),
          previous_profiler_(std::exchange(active_profiler, profiler)),
          previous_stream_owner_(
              std::exchange(allocation_stream_owner, std::move(stream_owner))) {}
    ~AllocationScope() {
        allocation_stream = previous_stream_;
        active_profiler = previous_profiler_;
        allocation_stream_owner = std::move(previous_stream_owner_);
    }
    AllocationScope(const AllocationScope&) = delete;
    AllocationScope& operator=(const AllocationScope&) = delete;

private:
    cudaStream_t previous_stream_{};
    BackendProfiler* previous_profiler_{};
    std::shared_ptr<CudaStreamOwner> previous_stream_owner_;
};

inline void release_cuda(void* pointer, cudaStream_t stream) noexcept {
    if (pointer == nullptr) return;
    if (stream != nullptr) {
        static_cast<void>(cudaFreeAsync(pointer, stream));
    } else {
        static_cast<void>(cudaFree(pointer));
    }
}

struct CudaAllocation final {
    CudaAllocation() = default;
    CudaAllocation(void* pointer, std::size_t byte_count, cudaStream_t owner_stream, bool owned_allocation = true)
        : data(pointer), bytes(byte_count), stream(owner_stream), owned(owned_allocation) {}
    ~CudaAllocation() { if (owned) release_cuda(data, stream); }
    CudaAllocation(CudaAllocation&& other) noexcept
        : data(std::exchange(other.data, nullptr)),
          bytes(std::exchange(other.bytes, 0)),
          stream(std::exchange(other.stream, nullptr)),
          owned(std::exchange(other.owned, true)) {}
    CudaAllocation& operator=(CudaAllocation&& other) noexcept {
        if (this != &other) {
            if (owned) release_cuda(data, stream);
            data = std::exchange(other.data, nullptr);
            bytes = std::exchange(other.bytes, 0);
            stream = std::exchange(other.stream, nullptr);
            owned = std::exchange(other.owned, true);
        }
        return *this;
    }
    CudaAllocation(const CudaAllocation&) = delete;
    CudaAllocation& operator=(const CudaAllocation&) = delete;

    void* data{};
    std::size_t bytes{};
    cudaStream_t stream{};
    bool owned{true};
};

// For events that the host waits for: its thread sleeps. Otherwise a processor core would only spin for as long as the
// GPU works.
inline constexpr unsigned int waited_event_flags = cudaEventDisableTiming | cudaEventBlockingSync;

struct CudaEvent final {
    CudaEvent() = default;
    ~CudaEvent() {
        if (data != nullptr) static_cast<void>(cudaEventDestroy(data));
    }
    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;
    cudaEvent_t data{};
};

[[nodiscard]] std::size_t tensor_element_bytes(session_api::TensorDataType type);  // 0: unsupported
[[nodiscard]] Result<CudaAllocation> allocate_cuda(std::size_t bytes);
[[nodiscard]] Result<void> copy_async(
    void* destination,
    const void* source,
    std::size_t bytes,
    cudaMemcpyKind kind,
    cudaStream_t stream,
    std::string_view operation);
[[nodiscard]] Result<void> synchronize_stream(cudaStream_t stream, std::string_view operation);
[[nodiscard]] Result<void> synchronize_event(cudaEvent_t event, std::string_view operation);
[[nodiscard]] Result<void> record_cuda_event(cudaEvent_t event, cudaStream_t stream, std::string_view operation);
[[nodiscard]] Result<std::pair<cudaEvent_t, cudaEvent_t>> create_profile_events(std::string_view operation);

class SessionBuffer final : public session_api::IProviderBuffer {
public:
    SessionBuffer(CudaAllocation allocation, std::string owner_id)
        : stream_owner_(allocation_stream_owner),
          device_allocation_(std::move(allocation)),
          size_bytes_(device_allocation_->bytes),
          domain_(session_api::MemoryDomain::provider_device),
          owner_id_(std::move(owner_id)) {}

    SessionBuffer(
        std::unique_ptr<std::byte[]> storage,
        std::size_t size_bytes,
        std::string owner_id)
        : host_storage_(std::move(storage)),
          size_bytes_(size_bytes),
          domain_(session_api::MemoryDomain::host),
          owner_id_(std::move(owner_id)) {}

    SessionBuffer(void* storage, std::size_t size_bytes, std::string owner_id)
        : pinned_storage_(storage),
          size_bytes_(size_bytes),
          domain_(session_api::MemoryDomain::pinned_host),
          owner_id_(std::move(owner_id)) {}

    ~SessionBuffer() override {
        if (pinned_storage_ != nullptr) {
            static_cast<void>(cudaFreeHost(pinned_storage_));
        }
    }

    SessionBuffer(const SessionBuffer&) = delete;
    SessionBuffer& operator=(const SessionBuffer&) = delete;

    [[nodiscard]] std::size_t size_bytes() const noexcept override {
        return size_bytes_;
    }

    [[nodiscard]] session_api::MemoryDomain domain() const noexcept override {
        return domain_;
    }

    [[nodiscard]] std::string_view owner_id() const noexcept override {
        return owner_id_;
    }

    [[nodiscard]] void* data() noexcept {
        if (device_allocation_.has_value()) return device_allocation_->data;
        if (pinned_storage_ != nullptr) return pinned_storage_;
        return host_storage_.get();
    }

    [[nodiscard]] std::span<std::byte> host_bytes() noexcept override {
        if (device_allocation_.has_value()) return {};
        return {static_cast<std::byte*>(data()), size_bytes_};
    }

    // How the device memory holds an int32 tensor: in planes, or in one of the exact kernels' own ways (FxTensor).
    enum class Layout : std::uint8_t { planar, interleaved, wide, byte };
    [[nodiscard]] Layout layout() const noexcept { return layout_; }
    void set_layout(Layout layout) noexcept { layout_ = layout; }

private:
    std::shared_ptr<CudaStreamOwner> stream_owner_;
    std::optional<CudaAllocation> device_allocation_;
    std::unique_ptr<std::byte[]> host_storage_;
    void* pinned_storage_{};
    std::size_t size_bytes_{};
    session_api::MemoryDomain domain_{};
    std::string owner_id_;
    Layout layout_{Layout::planar};
};

extern thread_local bool cuda_graphs_allowed;  // whether TensorRT plans may be captured as graphs
extern thread_local std::string_view allocation_owner_id;
class DeviceScratchArena;
extern thread_local DeviceScratchArena* active_scratch_arena;

class CpuProfileScope final {
public:
    explicit CpuProfileScope(std::string_view name)
        : profiler_(active_profiler),
          enabled_(profiler_ != nullptr && profiler_->enabled()) {
        if (enabled_) {
            name_ = name;
            start_ = std::chrono::steady_clock::now();
        }
    }
    ~CpuProfileScope() {
        if (!enabled_) return;
        const auto elapsed = std::chrono::steady_clock::now() - start_;
        profiler_->record_cpu_stage(
            std::move(name_), std::chrono::duration<double, std::milli>(elapsed).count());
    }
    CpuProfileScope(const CpuProfileScope&) = delete;
    CpuProfileScope& operator=(const CpuProfileScope&) = delete;

private:
    BackendProfiler* profiler_{};
    std::string name_;
    bool enabled_{};
    std::chrono::steady_clock::time_point start_;
};

class CudaAllocationScope final {
public:
    CudaAllocationScope(
        cudaStream_t stream, BackendProfiler* profiler, DeviceScratchArena* arena,
        bool allow_cuda_graphs = false, std::string_view owner_id = {},
        std::shared_ptr<CudaStreamOwner> stream_owner = {})
        : stream_scope_(stream, profiler, std::move(stream_owner)),
          previous_arena_(std::exchange(active_scratch_arena, arena)),
          previous_cuda_graphs_allowed_(
              std::exchange(cuda_graphs_allowed, allow_cuda_graphs)),
          previous_owner_id_(std::exchange(allocation_owner_id, owner_id)) {}
    ~CudaAllocationScope() {
        active_scratch_arena = previous_arena_;
        cuda_graphs_allowed = previous_cuda_graphs_allowed_;
        allocation_owner_id = previous_owner_id_;
    }
    CudaAllocationScope(const CudaAllocationScope&) = delete;
    CudaAllocationScope& operator=(const CudaAllocationScope&) = delete;

private:
    AllocationScope stream_scope_;
    DeviceScratchArena* previous_arena_{};
    bool previous_cuda_graphs_allowed_{};
    std::string_view previous_owner_id_;
};

class DeviceScratchArena final {
public:
    ~DeviceScratchArena() {
        if (data_ != nullptr) static_cast<void>(cudaFree(data_));
    }
    DeviceScratchArena() = default;
    DeviceScratchArena(DeviceScratchArena&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)),
          capacity_(std::exchange(other.capacity_, 0)),
          reserved_(std::exchange(other.reserved_, 0)),
          offset_(std::exchange(other.offset_, 0)),
          expected_(std::exchange(other.expected_, 0)) {}
    DeviceScratchArena& operator=(DeviceScratchArena&& other) noexcept {
        if (this != &other) {
            if (data_ != nullptr) static_cast<void>(cudaFree(data_));
            data_ = std::exchange(other.data_, nullptr);
            capacity_ = std::exchange(other.capacity_, 0);
            reserved_ = std::exchange(other.reserved_, 0);
            offset_ = std::exchange(other.offset_, 0);
            expected_ = std::exchange(other.expected_, 0);
        }
        return *this;
    }
    DeviceScratchArena(const DeviceScratchArena&) = delete;
    DeviceScratchArena& operator=(const DeviceScratchArena&) = delete;

    Result<void> initialize(std::size_t byte_count) {
        if (byte_count == 0) return {};
        void* pointer = nullptr;
        const auto status = device_malloc(&pointer, byte_count);
        if (status != cudaSuccess) return cuda_error("cudaMalloc device scratch arena", status);
        data_ = static_cast<std::byte*>(pointer);
        capacity_ = byte_count;
        reserved_ = 0;
        offset_ = 0;
        return {};
    }

    // The same once something is allocated here, which not every codec does.
    void expect(std::size_t byte_count) noexcept { expected_ = byte_count; }

    Result<void*> reserve(std::size_t bytes) noexcept {
        constexpr std::size_t alignment = 256;
        const auto aligned_bytes = (bytes + alignment - 1) & ~(alignment - 1);
        if (data_ == nullptr || aligned_bytes > capacity_) {
            return Error(
                ErrorCode::resource_exhausted,
                "device scratch arena cannot reserve TensorRT context workspace",
                "cuda");
        }
        reserved_ = aligned_bytes;
        offset_ = reserved_;
        return data_;
    }

    void reset() noexcept { offset_ = reserved_; }

    Result<CudaAllocation> allocate(std::size_t bytes) noexcept {
        if (expected_ > 0) {
            if (auto ready = initialize(std::exchange(expected_, 0)); !ready) return ready.error();
        }
        constexpr std::size_t alignment = 256;
        const auto aligned = (offset_ + alignment - 1) & ~(alignment - 1);
        if (data_ == nullptr || bytes > capacity_ || aligned > capacity_ - bytes) {
            return Error(
                ErrorCode::resource_exhausted,
                "device scratch arena capacity exceeded",
                "cuda");
        }
        offset_ = aligned + bytes;
        return CudaAllocation(data_ + aligned, bytes, nullptr, false);
    }

    [[nodiscard]] bool initialized() const noexcept { return data_ != nullptr || expected_ > 0; }

private:
    std::byte* data_{};
    std::size_t capacity_{};
    std::size_t reserved_{};
    std::size_t offset_{};
    std::size_t expected_{};
};

template <typename T>
struct PinnedHostBuffer final {
    ~PinnedHostBuffer() {
        if (data != nullptr) static_cast<void>(cudaFreeHost(data));
    }
    PinnedHostBuffer(const PinnedHostBuffer&) = delete;
    PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;
    PinnedHostBuffer() = default;
    PinnedHostBuffer(PinnedHostBuffer&& other) noexcept
        : data(std::exchange(other.data, nullptr)),
          capacity(std::exchange(other.capacity, 0)) {}
    PinnedHostBuffer& operator=(PinnedHostBuffer&& other) noexcept {
        if (this != &other) {
            if (data != nullptr) static_cast<void>(cudaFreeHost(data));
            data = std::exchange(other.data, nullptr);
            capacity = std::exchange(other.capacity, 0);
        }
        return *this;
    }

    Result<void> ensure(std::size_t required_count, std::string_view name) {
        if (required_count <= capacity) return {};
        if (data != nullptr) {
            static_cast<void>(cudaFreeHost(data));
            data = nullptr;
            capacity = 0;
        }
        void* pointer = nullptr;
        const auto status = pinned_malloc(&pointer, required_count * sizeof(T));
        if (status != cudaSuccess) {
            return cuda_error("cudaMallocHost for " + std::string(name), status);
        }
        data = static_cast<T*>(pointer);
        capacity = required_count;
        return {};
    }

    T* data{};
    std::size_t capacity{};
};

// A tensor's shape, with the members of TensorRT's type of that name.
struct Dims final {
    static constexpr std::int32_t MAX_DIMS = 8;
    std::int32_t nbDims{};
    std::int64_t d[MAX_DIMS]{};
};

inline Dims make_dims(
    std::int32_t channels, std::int32_t height, std::int32_t width) {
    Dims shape{};
    shape.nbDims = 4;
    shape.d[0] = 1;
    shape.d[1] = channels;
    shape.d[2] = height;
    shape.d[3] = width;
    return shape;
}

inline std::size_t element_count(const Dims& shape) {
    std::size_t count = 1;
    for (std::int32_t index = 0; index < shape.nbDims; ++index) {
        count *= static_cast<std::size_t>(shape.d[index]);
    }
    return count;
}

struct DeviceTensor final {
    std::string name;
    Dims shape;
    struct Storage final {
        explicit Storage(CudaAllocation allocation)
            : buffer(std::make_shared<SessionBuffer>(
                  std::move(allocation), std::string(allocation_owner_id))),
              data(buffer->data()),
              bytes(buffer->size_bytes()) {}

        std::shared_ptr<SessionBuffer> buffer;
        void* data{};
        std::size_t bytes{};
    } storage;
    session_api::TensorDataType data_type{session_api::TensorDataType::float16};
};

enum class EngineOutputStorage {
    owned,
    scratch,
};

[[nodiscard]] Result<CudaAllocation> allocate_cuda_scratch(std::size_t bytes);
[[nodiscard]] Result<std::size_t> tensor_bytes(
    const Dims& shape,
    session_api::TensorDataType data_type = session_api::TensorDataType::float16);
[[nodiscard]] const DeviceTensor* find_device_tensor(
    std::span<const DeviceTensor* const> tensors, std::string_view name);
[[nodiscard]] Result<DeviceTensor> allocate_device_tensor(
    std::string name, Dims shape,
    session_api::TensorDataType data_type = session_api::TensorDataType::float16);
[[nodiscard]] Result<DeviceTensor> allocate_device_tensor_scratch(
    std::string name, Dims shape,
    session_api::TensorDataType data_type = session_api::TensorDataType::float16);

// A stage of an FP16 pack: a GPU program run on the session's stream instead of a TensorRT plan.
// It can stop at any tensor the program names and carry on from there.
class Fp16Stage final : public session_api::IExecutableStage {
public:
    Fp16Stage(
        session_api::ExecutableStageDescriptor descriptor,
        std::string owner_id,
        std::shared_ptr<Fp16Executor> executor,
        std::shared_ptr<const Fp16Program> program)
        : descriptor_(std::move(descriptor)),
          owner_id_(std::move(owner_id)),
          executor_(std::move(executor)),
          program_(std::move(program)) {}

    [[nodiscard]] const session_api::ExecutableStageDescriptor& descriptor()
        const noexcept override {
        return descriptor_;
    }
    [[nodiscard]] std::string_view owner_id() const noexcept override { return owner_id_; }
    [[nodiscard]] const Fp16Program& program() const noexcept { return *program_; }
    [[nodiscard]] Fp16Executor& executor() const noexcept { return *executor_; }

    // The same stage with symbols of 0 wherever the entropy index is below `lowest`.
    [[nodiscard]] Result<session_api::ExecutableStage> without_indexes_below(int lowest) const;

private:
    session_api::ExecutableStageDescriptor descriptor_;
    std::string owner_id_;
    std::shared_ptr<Fp16Executor> executor_;
    std::shared_ptr<const Fp16Program> program_;
};

// An nvcr.fx.v1 stage: its program, run by the exact kernels on the session's stream instead of a TensorRT plan.
class FxStage final : public session_api::IExecutableStage {
public:
    FxStage(session_api::ExecutableStageDescriptor descriptor, std::string owner_id, std::size_t program)
        : descriptor_(std::move(descriptor)), owner_id_(std::move(owner_id)), program_(program) {}

    [[nodiscard]] const session_api::ExecutableStageDescriptor& descriptor()
        const noexcept override {
        return descriptor_;
    }
    [[nodiscard]] std::string_view owner_id() const noexcept override { return owner_id_; }
    [[nodiscard]] std::size_t program() const noexcept { return program_; }  // of the session's executor

private:
    session_api::ExecutableStageDescriptor descriptor_;
    std::string owner_id_;
    std::size_t program_{};
};

class StreamCompletion final : public session_api::ICompletion {
public:
    // `verify` tells whether the finished work is any good.
    StreamCompletion(
        std::string owner_id,
        cudaEvent_t event,
        std::vector<session_api::BufferHandle> retained_buffers,
        std::function<Result<void>()> verify = {})
        : owner_id_(std::move(owner_id)),
          retained_buffers_(std::move(retained_buffers)),
          verify_(std::move(verify)) {
        event_.data = event;
    }

    [[nodiscard]] std::string_view owner_id() const noexcept override {
        return owner_id_;
    }

    [[nodiscard]] bool ready() const noexcept override {
        return event_.data != nullptr && cudaEventQuery(event_.data) == cudaSuccess;
    }

    [[nodiscard]] Result<void> wait() override {
        if (event_.data != nullptr) {
            auto finished = synchronize_event(event_.data, "cudaEventSynchronize completion");
            if (!finished) return finished;
        }
        return verify_ ? verify_() : Result<void>{};
    }

    [[nodiscard]] cudaEvent_t event() const noexcept { return event_.data; }

private:
    std::string owner_id_;
    CudaEvent event_;
    std::vector<session_api::BufferHandle> retained_buffers_;
    std::function<Result<void>()> verify_;
};

class SessionExecutionScope;

class ProgramSession : public session_api::IProviderSession {
public:
    // `provider` names the session in its owner ID and its errors.
    explicit ProgramSession(std::string provider);
    ~ProgramSession() override;

    ProgramSession(const ProgramSession&) = delete;
    ProgramSession& operator=(const ProgramSession&) = delete;

    // Loads an FP16 pack that the bundle's checksums list. Its programs become stages named after the plans
    // they replace. Needs an NVIDIA GPU from Ampere (SM 8.0) on; see runs_fp16_packs().
    [[nodiscard]] Result<std::vector<session_api::ExecutableStage>> load_fp16_pack(
        const std::string& filename);
    [[nodiscard]] bool runs_fp16_packs() const noexcept { return compute_major_ >= 8; }

    [[nodiscard]] const fs::path& bundle_root() const noexcept { return bundle_root_; }
    // File name to SHA-256 for every file the bundle's checksums list, all verified.
    [[nodiscard]] const std::map<std::string, std::string>& bundle_files() const noexcept {
        return bundle_files_;
    }
    [[nodiscard]] cudaStream_t stream() const noexcept { return stream_; }
    // Copies the result of the stages so far to the host while later ones run. Before the device memory is freed or
    // used again, the caller waits for `done`.
    [[nodiscard]] Result<void> copy_out(void* host, const void* device, std::size_t bytes, cudaEvent_t done);
    // The reverse: later stages can read the device memory. Once those that do are submitted, the caller records `turn`
    // on stream(), so that the next copy into the same memory waits for them.
    [[nodiscard]] Result<void> copy_in(void* device, const void* host, std::size_t bytes, cudaEvent_t turn);
    // Routes CUDA allocations made outside a submission to this session.
    [[nodiscard]] CudaAllocationScope allocation_scope() {
        return CudaAllocationScope(
            stream_, nullptr, &scratch_arena_, false, owner_id_, stream_owner_);
    }

    [[nodiscard]] std::string_view owner_id() const noexcept override {
        return owner_id_;
    }

    [[nodiscard]] Result<session_api::BufferHandle> allocate(
        std::size_t size_bytes,
        session_api::MemoryDomain domain) override;

    [[nodiscard]] Result<session_api::ExecutableStage> load_stage(
        session_api::ExecutableStageDescriptor descriptor) override;
    [[nodiscard]] Result<std::vector<session_api::ExecutableStage>> load_stages(
        std::vector<session_api::ExecutableStageDescriptor> descriptors) override;

    // nvcr.fx.v1 on SM 8.0 and newer.
    [[nodiscard]] bool supports_numerics_profile(std::string_view profile) const noexcept override;
    [[nodiscard]] bool splits_stages() const noexcept override { return true; }

    void begin_unit(std::string_view operation, bool intra, std::uint64_t index) override {
        if (!profiler_.enabled()) return;
        profiler_.begin(std::string(operation), intra ? FrameType::intra : FrameType::predicted, index);
        active_profiler = &profiler_;
    }
    void end_unit() noexcept override {
        if (!profiler_.enabled()) return;
        active_profiler = nullptr;
        profiler_.finish();
    }
    void record_host_time(std::string_view name, double milliseconds) override {
        profiler_.record_cpu_stage(std::string(name), milliseconds);
    }

    [[nodiscard]] Result<session_api::Completion> submit(
        const session_api::ExecutableStage& stage,
        std::span<const session_api::TensorView> tensors,
        std::span<const session_api::ExecutionDependency> dependencies) override;

    // Runs a stage on device tensors. `wanted` names the outputs to compute; empty means all. Only stages of
    // an FP16 pack can compute a part: others return all their outputs, so callers look at what they got.
    [[nodiscard]] virtual Result<std::vector<DeviceTensor>> run_stage(
        const session_api::ExecutableStage& stage,
        std::span<const DeviceTensor* const> inputs,
        EngineOutputStorage output_storage = EngineOutputStorage::owned,
        std::span<const std::string_view> wanted = {});

    [[nodiscard]] Result<void> reset() override;

protected:
    friend class SessionExecutionScope;

    // Selects the device and creates the stream.
    [[nodiscard]] Result<void> open(std::int32_t device_id);
    // The program for a component in one of the bundle's FP16 packs, or null.
    [[nodiscard]] Result<session_api::ExecutableStage> find_program(
        const session_api::ExecutableStageDescriptor& descriptor);
    // Stages run in the order they are submitted; `copies`: also wait until the host has the outputs of these.
    [[nodiscard]] Result<void> wait_for(std::span<const session_api::ExecutionDependency> dependencies, bool copies = true);
    // Device memory of at least that size which stands in for a stage's tensor in host memory or in another order.
    [[nodiscard]] Result<std::byte*> staging(const std::string& key, std::size_t bytes);
    // The int32 values of a device tensor that lies in one of the exact kernels' own ways, in planes or interleaved.
    [[nodiscard]] Result<std::byte*> unpacked(const std::string& key, const FxTensor& tensor, SessionBuffer::Layout layout,
                                              bool interleaved);

    fs::path bundle_root_;
    std::map<std::string, std::string> bundle_files_;
    int compute_major_{0};
    bool has_fp16_stages_{false};
    BackendProfiler profiler_{false};
    DeviceScratchArena scratch_arena_;  // empty unless the provider sizes it
    std::shared_ptr<CudaStreamOwner> stream_owner_;
    cudaStream_t stream_{};
    std::shared_ptr<FxExecutor> fx_executor_;  // of the nvcr.fx.v1 stages, if there are any
    std::string provider_;
    std::string owner_id_;

private:
    [[nodiscard]] Result<session_api::ExecutableStage> load_fx_stage(
        session_api::ExecutableStageDescriptor descriptor);  // once there is an executor
    [[nodiscard]] Result<session_api::ExecutableStage> load_fx_program(
        session_api::ExecutableStageDescriptor descriptor, deterministic::fx::Program program);
    [[nodiscard]] Result<void> create_fx_executor();

    std::optional<std::map<std::string, session_api::ExecutableStage, std::less<>>> pack_programs_;  // see find_program()
    std::deque<std::string> unread_packs_;
    std::vector<std::shared_ptr<std::uint32_t>> fx_reports_;  // pinned: whether a stage failed; free when only listed here
    // Large ones are copied on copies_ while stream_ goes on with other stages. `turn` is recorded by the stream that
    // used the memory last, and the other one waits for it.
    struct Staging final { CudaAllocation memory; CudaEvent turn; };
    std::map<std::string, Staging> staging_;  // see staging(), per stage and tensor
    CudaStreamOwner copies_;
};

class SessionExecutionScope final {
public:
    SessionExecutionScope(
        ProgramSession& session,
        std::string operation,
        FrameType frame_type,
        std::uint64_t frame_index,
        bool allow_cuda_graphs)
        : session_(session),
          allocation_scope_(
              session.stream_, &session.profiler_, &session.scratch_arena_,
              allow_cuda_graphs, session.owner_id_, session.stream_owner_) {
        session_.scratch_arena_.reset();
        session_.profiler_.begin(std::move(operation), frame_type, frame_index);
    }

    ~SessionExecutionScope() { finish(); }

    SessionExecutionScope(const SessionExecutionScope&) = delete;
    SessionExecutionScope& operator=(const SessionExecutionScope&) = delete;

    void finish() noexcept {
        if (finished_) return;
        session_.profiler_.finish();
        finished_ = true;
    }

private:
    ProgramSession& session_;
    CudaAllocationScope allocation_scope_;
    bool finished_{};
};

inline Result<std::vector<DeviceTensor>> run_device_stage(
    ProgramSession& session,
    const session_api::ExecutableStage& stage,
    std::span<const DeviceTensor* const> inputs,
    EngineOutputStorage output_storage = EngineOutputStorage::owned,
    std::span<const std::string_view> wanted = {}) {
    return session.run_stage(stage, inputs, output_storage, wanted);
}

}  // namespace nvcr::cuda
