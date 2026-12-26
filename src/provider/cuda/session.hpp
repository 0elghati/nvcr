#pragma once

// A provider session that runs nvcr.fx.v1 stages and the programs of FP16 packs with NVCR's own kernels, on one CUDA
// stream. A provider that also runs other kinds of stages derives its session from it.

#include "fp16_executor.hpp"
#include "fx_executor.hpp"

#include "nvcr/common/error.hpp"
#include "nvcr/provider/experimental/session.hpp"
#include "nvcr/runtime/packet.hpp"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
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

struct CudaEvent final {
    CudaEvent() = default;
    ~CudaEvent() {
        if (data != nullptr) static_cast<void>(cudaEventDestroy(data));
    }
    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;
    cudaEvent_t data{};
};

// Checks the SHA-256 of files in a bundle, given by name.
[[nodiscard]] Result<void> verify_files(
    const fs::path& root, const std::map<std::string, std::string>& digests, std::string_view subsystem);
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

    [[nodiscard]] Result<session_api::Completion> submit(
        const session_api::ExecutableStage& stage,
        std::span<const session_api::TensorView> tensors,
        std::span<const session_api::ExecutionDependency> dependencies) override;

    [[nodiscard]] Result<void> reset() override;

protected:
    // Selects the device and creates the stream.
    [[nodiscard]] Result<void> open(std::int32_t device_id);
    // The program for a component in one of the bundle's FP16 packs, or null.
    [[nodiscard]] Result<session_api::ExecutableStage> find_program(
        const session_api::ExecutableStageDescriptor& descriptor);
    [[nodiscard]] Result<void> wait_for(std::span<const session_api::ExecutionDependency> dependencies);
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
    std::vector<std::shared_ptr<std::uint32_t>> fx_reports_;  // pinned: whether a stage failed; free when only listed here
    std::map<std::string, CudaAllocation> staging_;  // see staging(), per stage and tensor
};

}  // namespace nvcr::cuda
