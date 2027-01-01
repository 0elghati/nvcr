#include "session.hpp"

#include "../../deterministic/parallel.hpp"
#include "../program_bundle.hpp"
#include "fp16_ops.hpp"
#include "memory.hpp"
#include "nvcr/numerics/profiles.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <limits>

namespace nvcr::cuda {

thread_local cudaStream_t allocation_stream = nullptr;
thread_local BackendProfiler* active_profiler = nullptr;
thread_local std::shared_ptr<CudaStreamOwner> allocation_stream_owner;
thread_local bool cuda_graphs_allowed = false;
thread_local std::string_view allocation_owner_id;
thread_local DeviceScratchArena* active_scratch_arena = nullptr;

Error cuda_error(std::string_view operation, cudaError_t status) {
    return Error(ErrorCode::backend_error,
                 std::string(operation) + " failed: " + cudaGetErrorString(status), "cuda");
}

std::size_t tensor_element_bytes(session_api::TensorDataType type) {
    switch (type) {
    case session_api::TensorDataType::int16:
    case session_api::TensorDataType::float16: return sizeof(__half);
    case session_api::TensorDataType::int32:
    case session_api::TensorDataType::float32: return sizeof(std::uint32_t);
    case session_api::TensorDataType::int8:
    case session_api::TensorDataType::uint8: return 1;
    default: return 0;
    }
}

Result<CudaAllocation> allocate_cuda(std::size_t bytes) {
    void* pointer = nullptr;
    const auto stream = allocation_stream;
    take_from_file_cache(bytes);
    if (stream != nullptr) {
        auto status = cudaMallocAsync(&pointer, bytes, stream);
        if (status == cudaErrorMemoryAllocation) {
            // Give stream-ordered frees a chance to retire before retrying.
            const auto synchronized = cudaStreamSynchronize(stream);
            if (synchronized == cudaSuccess) {
                status = cudaMallocAsync(&pointer, bytes, stream);
            }
            if (status == cudaErrorMemoryAllocation) {
                // Fallback for devices where async-pool growth/fragmentation is constrained.
                status = cudaMalloc(&pointer, bytes);
                if (status == cudaSuccess) {
                    if (active_profiler != nullptr) active_profiler->record_allocation(bytes);
                    return CudaAllocation(pointer, bytes, nullptr);
                }
                return cuda_error("cudaMalloc (fallback after cudaMallocAsync)", status);
            }
        }
        if (status != cudaSuccess) return cuda_error("cudaMallocAsync", status);
    } else {
        const auto status = cudaMalloc(&pointer, bytes);
        if (status != cudaSuccess) return cuda_error("cudaMalloc", status);
    }
    if (active_profiler != nullptr) active_profiler->record_allocation(bytes);
    return CudaAllocation(pointer, bytes, stream);
}

Result<CudaAllocation> allocate_cuda_scratch(std::size_t bytes) {
    if (active_scratch_arena != nullptr && active_scratch_arena->initialized()) {
        auto allocation = active_scratch_arena->allocate(bytes);
        if (allocation) return allocation;
    }
    return allocate_cuda(bytes);
}

Result<std::size_t> tensor_bytes(
    const Dims& shape, session_api::TensorDataType data_type) {
    const auto size_error = [](const std::string& problem) {
        return Error(ErrorCode::backend_error, "device tensor: " + problem, "cuda");
    };
    std::size_t elements = 1;
    for (std::int32_t index = 0; index < shape.nbDims; ++index) {
        if (shape.d[index] <= 0) return size_error("unresolved shape");
        const auto dimension = static_cast<std::size_t>(shape.d[index]);
        if (elements > std::numeric_limits<std::size_t>::max() / dimension) {
            return size_error("size overflow");
        }
        elements *= dimension;
    }
    const auto element_bytes = tensor_element_bytes(data_type);
    if (element_bytes == 0U) return size_error("unsupported data type");
    if (elements > std::numeric_limits<std::size_t>::max() / element_bytes) {
        return size_error("size overflow");
    }
    return elements * element_bytes;
}

const DeviceTensor* find_device_tensor(
    std::span<const DeviceTensor* const> tensors, std::string_view name) {
    for (const auto* tensor : tensors) {
        if (tensor != nullptr && tensor->name == name) return tensor;
    }
    return nullptr;
}

Result<DeviceTensor> allocate_device_tensor(
    std::string name, Dims shape, session_api::TensorDataType data_type) {
    auto bytes = tensor_bytes(shape, data_type);
    if (!bytes) return bytes.error();
    auto storage = allocate_cuda(bytes.value());
    if (!storage) return storage.error();
    return DeviceTensor{
        std::move(name), shape,
        DeviceTensor::Storage(std::move(storage.value())), data_type};
}

Result<DeviceTensor> allocate_device_tensor_scratch(
    std::string name, Dims shape, session_api::TensorDataType data_type) {
    auto bytes = tensor_bytes(shape, data_type);
    if (!bytes) return bytes.error();
    auto storage = allocate_cuda_scratch(bytes.value());
    if (!storage) return storage.error();
    return DeviceTensor{
        std::move(name), shape,
        DeviceTensor::Storage(std::move(storage.value())), data_type};
}

Result<void> copy_async(
    void* destination,
    const void* source,
    std::size_t bytes,
    cudaMemcpyKind kind,
    cudaStream_t stream,
    std::string_view operation) {
    const auto copied = cudaMemcpyAsync(destination, source, bytes, kind, stream);
    if (copied != cudaSuccess) return cuda_error(operation, copied);
    if (active_profiler != nullptr) active_profiler->record_transfer(kind, bytes);
    return {};
}

Result<void> synchronize_stream(cudaStream_t stream, std::string_view operation) {
    if (active_profiler != nullptr) active_profiler->record_synchronization();
    const auto synchronized = cudaStreamSynchronize(stream);
    if (synchronized != cudaSuccess) return cuda_error(operation, synchronized);
    return {};
}

Result<void> synchronize_event(cudaEvent_t event, std::string_view operation) {
    if (active_profiler != nullptr) active_profiler->record_synchronization();
    const CpuProfileScope waiting("gpu_wait");
    const auto synchronized = cudaEventSynchronize(event);
    if (synchronized != cudaSuccess) return cuda_error(operation, synchronized);
    return {};
}

Result<void> record_cuda_event(cudaEvent_t event, cudaStream_t stream, std::string_view operation) {
    const auto status = cudaEventRecord(event, stream);
    if (status != cudaSuccess) return cuda_error(operation, status);
    return {};
}

Result<std::pair<cudaEvent_t, cudaEvent_t>> create_profile_events(std::string_view operation) {
    cudaEvent_t start{};
    cudaEvent_t stop{};
    auto status = cudaEventCreate(&start);
    if (status != cudaSuccess) return cuda_error(operation, status);
    status = cudaEventCreate(&stop);
    if (status != cudaSuccess) {
        static_cast<void>(cudaEventDestroy(start));
        return cuda_error(operation, status);
    }
    return std::pair<cudaEvent_t, cudaEvent_t>{start, stop};
}

namespace {

session_api::TensorDataType data_type_of(Fp16Type type) {
    switch (type) {
    case Fp16Type::int32: return session_api::TensorDataType::int32;
    case Fp16Type::uint8: return session_api::TensorDataType::uint8;
    case Fp16Type::int16: return session_api::TensorDataType::int16;
    case Fp16Type::half: break;
    }
    return session_api::TensorDataType::float16;
}

}  // namespace

Result<session_api::ExecutableStage> Fp16Stage::without_indexes_below(int lowest) const {
    auto program = std::make_shared<Fp16Program>(*program_);
    auto& steps = program->steps;
    bool chooses = false;
    for (auto& step : steps) {
        if (step.op != Fp16Step::Op::choose && step.op != Fp16Step::Op::update) continue;
        if (step.inputs.size() < 4U) {  // a pack can leave that to the indexes the symbols are coded with
            const auto coded = std::find_if(steps.begin(), steps.end(), [&](const auto& other) {
                return other.op == Fp16Step::Op::rows && other.inputs[0] == step.output;
            });
            if (coded == steps.end()) break;
            step.inputs.push_back(coded->inputs[1]);
            step.skipped = -1;
        }
        step.lowest = lowest;
        chooses = true;
    }
    if (!chooses) {
        return Error(ErrorCode::invalid_argument, program->name + " chooses no symbols with entropy indexes", "cuda");
    }
    return std::static_pointer_cast<const session_api::IExecutableStage>(
        std::make_shared<const Fp16Stage>(descriptor_, owner_id_, executor_, std::move(program)));
}

ProgramSession::ProgramSession(std::string provider) : provider_(std::move(provider)) {
    static std::atomic<std::uint64_t> next_session_id{1U};
    owner_id_ = provider_ + "-session-" +
        std::to_string(next_session_id.fetch_add(1U, std::memory_order_relaxed));
}

ProgramSession::~ProgramSession() {
    if (stream_ != nullptr) {
        static_cast<void>(cudaStreamSynchronize(stream_));
        static_cast<void>(cudaStreamSynchronize(copies_.stream));
    }
    // These use the stream until they are gone.
    pack_programs_.reset();
    fx_executor_.reset();
    staging_.clear();
}

Result<void> ProgramSession::open(std::int32_t device_id) {
    const auto device_status = cudaSetDevice(device_id);
    if (device_status != cudaSuccess) return cuda_error("cudaSetDevice", device_status);
    const auto major_status = cudaDeviceGetAttribute(
        &compute_major_, cudaDevAttrComputeCapabilityMajor, device_id);
    if (major_status != cudaSuccess) return cuda_error("cudaDeviceGetAttribute", major_status);
    stream_owner_ = std::make_shared<CudaStreamOwner>();
    const auto stream_status = cudaStreamCreateWithFlags(
        &stream_owner_->stream, cudaStreamNonBlocking);
    if (stream_status != cudaSuccess) {
        stream_owner_.reset();
        return cuda_error("cudaStreamCreateWithFlags", stream_status);
    }
    if (const auto status = cudaStreamCreateWithFlags(&copies_.stream, cudaStreamNonBlocking); status != cudaSuccess) {
        return cuda_error("cudaStreamCreateWithFlags copies", status);
    }
    stream_ = stream_owner_->stream;
    return {};
}

Result<session_api::BufferHandle> ProgramSession::allocate(
    std::size_t size_bytes,
    session_api::MemoryDomain domain) {
    if (stream_ == nullptr) {
        return Error(
            ErrorCode::invalid_state,
            "the provider session is not initialized",
            provider_);
    }
    if (size_bytes == 0U) {
        return Error(
            ErrorCode::invalid_argument,
            "provider buffer size must be non-zero",
            provider_);
    }
    try {
        if (domain == session_api::MemoryDomain::host) {
            return std::static_pointer_cast<session_api::IProviderBuffer>(
                std::make_shared<SessionBuffer>(
                    std::make_unique<std::byte[]>(size_bytes), size_bytes, owner_id_));
        }
        if (domain == session_api::MemoryDomain::pinned_host) {
            void* storage = nullptr;
            const auto status = pinned_malloc(&storage, size_bytes);
            if (status != cudaSuccess) return cuda_error("cudaMallocHost", status);
            return std::static_pointer_cast<session_api::IProviderBuffer>(
                std::make_shared<SessionBuffer>(storage, size_bytes, owner_id_));
        }
        const AllocationScope allocation_scope(stream_, &profiler_, stream_owner_);
        auto allocation = allocate_cuda(size_bytes);
        if (!allocation) return allocation.error();
        return std::static_pointer_cast<session_api::IProviderBuffer>(
            std::make_shared<SessionBuffer>(
                std::move(allocation.value()), owner_id_));
    } catch (const std::bad_alloc&) {
        return Error(
            ErrorCode::resource_exhausted,
            "provider buffer allocation failed",
            provider_);
    }
}

bool ProgramSession::supports_numerics_profile(std::string_view profile) const noexcept {
    return numerics::is_fx(profile) && FxExecutor::runs_on(compute_major_);
}

// An exact stage runs its program, <component>.fxprog.json in the directory the artifact names.
Result<session_api::ExecutableStage> ProgramSession::load_fx_stage(
    session_api::ExecutableStageDescriptor descriptor) {
    if (!supports_numerics_profile(descriptor.numerics_profile)) {
        return Error(ErrorCode::incompatible_precision,
                     descriptor.stage_id + " requires " + descriptor.numerics_profile +
                         ", which needs an NVIDIA GPU from Ampere on",
                     provider_);
    }
    auto program = provider::exact_program(descriptor, provider_);
    if (!program) return program.error();
    return load_fx_program(std::move(descriptor), std::move(program.value()));
}

Result<session_api::ExecutableStage> ProgramSession::load_fx_program(
    session_api::ExecutableStageDescriptor descriptor, deterministic::fx::Program program) {
    if (auto complete = provider::has_tensors(program, descriptor, provider_); !complete) return complete.error();
    auto loaded = fx_executor_->load(std::move(program));
    if (!loaded) return loaded.error();
    return session_api::ExecutableStage(
        std::make_shared<const FxStage>(std::move(descriptor), owner_id_, loaded.value()));
}

Result<std::vector<session_api::ExecutableStage>> ProgramSession::load_stages(
    std::vector<session_api::ExecutableStageDescriptor> descriptors) {
    const bool exact = std::all_of(descriptors.begin(), descriptors.end(), [](const auto& descriptor) {
        return numerics::is_fx(descriptor.numerics_profile);
    });
    if (!exact || !FxExecutor::runs_on(compute_major_)) return IProviderSession::load_stages(std::move(descriptors));
    if (auto created = create_fx_executor(); !created) return created.error();
    // Exact programs are read, checked and rearranged by the CPU, which takes longer than anything else at the start.
    std::vector<session_api::ExecutableStage> stages(descriptors.size());
    std::vector<Result<void>> loaded(descriptors.size());
    deterministic::parallel_for(static_cast<std::int32_t>(descriptors.size()), [&](std::int32_t item) {
        const auto index = static_cast<std::size_t>(item);
        try {
            auto stage = load_fx_stage(std::move(descriptors[index]));
            if (stage) stages[index] = std::move(stage.value());
            else loaded[index] = stage.error();
        } catch (const std::exception& exception) {  // must not leave its thread
            loaded[index] = Error(ErrorCode::resource_exhausted, std::string("cannot load an exact stage: ") + exception.what(),
                                  provider_);
        }
    });
    for (const auto& stage : loaded) {
        if (!stage) return stage.error();
    }
    return stages;
}

Result<void> ProgramSession::create_fx_executor() {
    if (fx_executor_) return {};
    auto created = FxExecutor::create(stream_);
    if (!created) return created.error();
    fx_executor_ = std::move(created.value());
    return {};
}

Result<std::vector<session_api::ExecutableStage>> ProgramSession::load_fp16_pack(
    const std::string& filename) {
    if (stream_ == nullptr || !bundle_files_.contains(filename)) {
        return Error(ErrorCode::invalid_state, "the engine bundle has no " + filename, provider_);
    }
    if (!runs_fp16_packs()) {
        return Error(ErrorCode::incompatible_target, filename + " needs an Ampere GPU or newer",
                     provider_);
    }
    auto pack = Fp16Pack::load(bundle_root_ / filename);
    if (!pack) return pack.error();
    auto created = Fp16Executor::create(std::move(pack.value()), stream_);
    if (!created) return created.error();
    const std::shared_ptr<Fp16Executor> executor = std::move(created.value());
    std::vector<session_api::ExecutableStage> stages;
    for (const auto& program : executor->programs()) {
        session_api::ExecutableStageDescriptor descriptor;
        descriptor.stage_id = program.name + ".plan";
        descriptor.artifact.component_id = filename;
        stages.push_back(std::make_shared<const Fp16Stage>(
            std::move(descriptor), owner_id_, executor, std::shared_ptr<const Fp16Program>(executor, &program)));
    }
    has_fp16_stages_ = !stages.empty();
    return stages;
}

Result<session_api::ExecutableStage> ProgramSession::find_program(
    const session_api::ExecutableStageDescriptor& descriptor) {
    // A bundle can have a stage that is not normative as a program for the exact kernels too.
    const auto& component = descriptor.artifact.component_id;
    if (bundle_files_.contains(component + ".fxprog.json") && FxExecutor::runs_on(compute_major_)) {
        if (auto created = create_fx_executor(); !created) return created.error();
        auto program = deterministic::fx::load_program(bundle_root_, component);
        if (!program) return program.error();
        return load_fx_program(descriptor, std::move(program.value()));
    }
    if (!pack_programs_) {
        pack_programs_.emplace();
        for (const auto& [file, digest] : bundle_files_) {
            if (file.ends_with(".fp16") && runs_fp16_packs()) unread_packs_.push_back(file);
        }
    }
    // One pack after the other, so that one with stages nobody asks for takes no memory.
    while (!pack_programs_->contains(component) && !unread_packs_.empty()) {
        auto stages = load_fp16_pack(unread_packs_.front());
        if (!stages) return stages.error();
        unread_packs_.pop_front();
        for (auto& stage : stages.value()) {
            const auto name = std::dynamic_pointer_cast<const Fp16Stage>(stage)->program().name;
            pack_programs_->emplace(name, std::move(stage));
        }
    }
    const auto found = pack_programs_->find(descriptor.artifact.component_id);
    if (found == pack_programs_->end()) return session_api::ExecutableStage{};
    const auto stage = std::dynamic_pointer_cast<const Fp16Stage>(found->second);
    const auto& program = stage->program();
    for (const auto& contract : descriptor.tensors) {
        const auto id = program.find(contract.name);
        if (id == program.types.size() || data_type_of(program.types[id]) != contract.data_type) {
            return Error(ErrorCode::invalid_argument,
                         program.name + " has no tensor " + contract.name + " of the type the codec expects",
                         provider_);
        }
    }
    const auto lowest = descriptor.provider_options.find(session_api::lowest_index_option);
    if (lowest != descriptor.provider_options.end()) return stage->without_indexes_below(std::atoi(lowest->second.c_str()));
    return found->second;
}

Result<session_api::ExecutableStage> ProgramSession::load_stage(
    session_api::ExecutableStageDescriptor descriptor) {
    if (numerics::is_fx(descriptor.numerics_profile)) {
        if (FxExecutor::runs_on(compute_major_)) {
            if (auto created = create_fx_executor(); !created) return created.error();
        }
        return load_fx_stage(std::move(descriptor));
    }
    if (!descriptor.numerics_profile.empty()) {
        return Error(ErrorCode::incompatible_precision,
                     descriptor.stage_id + " requires " + descriptor.numerics_profile +
                         ", which this provider does not implement",
                     provider_);
    }
    auto program = find_program(descriptor);
    if (program && !program.value()) {
        return Error(ErrorCode::missing_artifact,
                     "no program for " + descriptor.artifact.component_id + " in " + bundle_root_.string(),
                     provider_);
    }
    return program;
}

Result<void> ProgramSession::reset() {
    auto synchronized = synchronize_stream(stream_, "cudaStreamSynchronize session reset");
    if (synchronized) synchronized = synchronize_stream(copies_.stream, "cudaStreamSynchronize copies reset");
    if (synchronized) scratch_arena_.reset();
    return synchronized;
}

Result<void> ProgramSession::wait_for(std::span<const session_api::ExecutionDependency> dependencies, bool copies) {
    for (const auto& dependency : dependencies) {
        if (!dependency.completion || dependency.completion->owner_id() != owner_id_) {
            return Error(
                ErrorCode::invalid_argument,
                "the dependency belongs to another provider session",
                provider_);
        }
        auto concrete_completion =
            std::dynamic_pointer_cast<StreamCompletion>(dependency.completion);
        if (!concrete_completion) {
            return Error(
                ErrorCode::invalid_argument,
                "the dependency has an incompatible completion handle",
                provider_);
        }
        if (!copies) continue;
        const auto waited = cudaStreamWaitEvent(stream_, concrete_completion->event(), 0);
        if (waited != cudaSuccess) {
            return cuda_error("cudaStreamWaitEvent dependency", waited);
        }
    }
    return {};
}

namespace {

constexpr std::size_t overlapped_bytes = 256 * 1024;  // smaller copies take less time than handing them over

// What `to` does from now on waits for what `from` has done so far.
Result<void> pass(cudaEvent_t turn, cudaStream_t from, cudaStream_t to) {
    auto status = cudaEventRecord(turn, from);
    if (status == cudaSuccess) status = cudaStreamWaitEvent(to, turn, 0);
    if (status != cudaSuccess) return cuda_error("handing memory to another stream", status);
    return {};
}

}  // namespace

Result<void> ProgramSession::copy_out(void* host, const void* device, std::size_t bytes, cudaEvent_t done) {
    if (auto passed = pass(done, stream_, copies_.stream); !passed) return passed;
    if (auto copied = copy_async(host, device, bytes, cudaMemcpyDeviceToHost, copies_.stream, "copy to the host"); !copied) {
        return copied;
    }
    return record_cuda_event(done, copies_.stream, "cudaEventRecord copy to the host");
}

Result<void> ProgramSession::copy_in(void* device, const void* host, std::size_t bytes, cudaEvent_t turn) {
    if (const auto status = cudaStreamWaitEvent(copies_.stream, turn, 0); status != cudaSuccess) {
        return cuda_error("cudaStreamWaitEvent copy to the device", status);
    }
    auto copied = copy_async(device, host, bytes, cudaMemcpyHostToDevice, copies_.stream, "copy to the device");
    return copied ? pass(turn, copies_.stream, stream_) : copied;
}

Result<std::byte*> ProgramSession::staging(const std::string& key, std::size_t bytes) {
    auto& [memory, turn] = staging_[key];
    if (memory.bytes < bytes) {
        auto allocated = allocate_cuda(bytes);
        if (!allocated) return allocated.error();
        if (turn.data == nullptr) {
            const auto status = cudaEventCreateWithFlags(&turn.data, cudaEventDisableTiming);
            if (status != cudaSuccess) return cuda_error("cudaEventCreateWithFlags staging", status);
        }
        // The old memory is freed, and the new one allocated, in the order of stream_.
        if (auto waited = pass(turn.data, copies_.stream, stream_); !waited) return waited.error();
        memory = std::move(allocated.value());
        if (const auto status = cudaEventRecord(turn.data, stream_); status != cudaSuccess) {
            return cuda_error("cudaEventRecord staging", status);
        }
    }
    return static_cast<std::byte*>(memory.data);
}

Result<std::byte*> ProgramSession::unpacked(const std::string& key, const FxTensor& tensor, SessionBuffer::Layout layout,
                                            bool interleaved) {
    using Layout = SessionBuffer::Layout;
    auto device = staging(key, static_cast<std::size_t>(tensor.channels) * static_cast<std::size_t>(tensor.extent.height) *
                                   static_cast<std::size_t>(tensor.extent.width) * sizeof(std::int32_t));
    if (!device) return device.error();
    auto from = tensor, to = tensor;
    from.interleaved = layout == Layout::interleaved;
    from.type = layout == Layout::wide ? FxTensor::Type::wide : layout == Layout::byte ? FxTensor::Type::byte : FxTensor::Type::int32;
    to.data = device.value();
    to.interleaved = interleaved;
    if (auto copied = fx_executor_->copy(from, to); !copied) return copied.error();
    return device;
}

Result<std::vector<DeviceTensor>> ProgramSession::run_stage(
    const session_api::ExecutableStage& stage,
    std::span<const DeviceTensor* const> inputs,
    EngineOutputStorage output_storage,
    std::span<const std::string_view> wanted) {
    const auto half = std::dynamic_pointer_cast<const Fp16Stage>(stage);
    if (!half || half->owner_id() != owner_id_) {
        return Error(ErrorCode::invalid_argument, "the stage belongs to another provider session", provider_);
    }
    const auto& program = half->program();
    std::vector<Fp16Tensor> given;
    for (const auto* input : inputs) {
        const auto& shape = input->shape;
        if (shape.nbDims != 4 || shape.d[0] != 1 || input->data_type != session_api::TensorDataType::float16) {
            return Error(ErrorCode::backend_error, program.name + " needs rank-4 batch-1 FP16 inputs", provider_);
        }
        given.push_back({input->name, static_cast<int>(shape.d[1]),
                         {static_cast<int>(shape.d[2]), static_cast<int>(shape.d[3])}, input->storage.data});
    }
    std::vector<std::string_view> names(wanted.begin(), wanted.end());
    if (names.empty()) {
        for (const auto id : program.outputs) names.push_back(program.tensor_names[id]);
    }
    auto extents = half->executor().extents(program, given, names);
    if (!extents) return extents.error();
    std::vector<DeviceTensor> outputs;
    std::vector<Fp16Tensor> views;
    for (std::size_t index = 0; index < names.size(); ++index) {
        const auto& extent = extents.value()[index];
        const int channels = program.channels[program.find(names[index])];
        const auto shape = make_dims(channels, extent.height, extent.width);
        auto output = output_storage == EngineOutputStorage::scratch ?
            allocate_device_tensor_scratch(std::string(names[index]), shape) :
            allocate_device_tensor(std::string(names[index]), shape);
        if (!output) return output.error();
        views.push_back({names[index], channels, extent, output.value().storage.data});
        outputs.push_back(std::move(output.value()));
    }

    const bool profiled = active_profiler != nullptr && active_profiler->enabled();
    std::pair<cudaEvent_t, cudaEvent_t> events{};
    if (profiled) {
        auto created = create_profile_events("cudaEventCreate program profile");
        if (!created) return created.error();
        events = created.value();
        static_cast<void>(cudaEventRecord(events.first, stream_));
    }
    auto ran = half->executor().run(program, given, views);
    if (profiled) {
        static_cast<void>(cudaEventRecord(events.second, stream_));
        active_profiler->record_cuda_stage(program.name + ".fp16", events.first, events.second);
    }
    if (!ran) return ran.error();
    return outputs;
}

// Programs leave tensors of 32-bit integers in device memory in the exact kernels' own ways, which only this session can see.
Result<session_api::Completion> ProgramSession::submit(
    const session_api::ExecutableStage& stage,
    std::span<const session_api::TensorView> tensors,
    std::span<const session_api::ExecutionDependency> dependencies) {
    const auto* exact = dynamic_cast<const FxStage*>(stage.get());
    const auto* half = dynamic_cast<const Fp16Stage*>(stage.get());
    if ((exact == nullptr && half == nullptr) || stage->owner_id() != owner_id_) {
        return Error(ErrorCode::invalid_argument, "the stage belongs to another provider session", provider_);
    }
    const auto stage_id = stage->descriptor().stage_id + (exact != nullptr ? ".fx" : ".fp16");
    const auto invalid = [&](const session_api::TensorView& tensor, std::string_view problem) {
        return Error(ErrorCode::invalid_argument,
                     stage_id + ", " + std::string(tensor.name) + ": " + std::string(problem), provider_);
    };
    const bool reads_host = std::any_of(tensors.begin(), tensors.end(), [](const session_api::TensorView& tensor) {
        return tensor.access == session_api::TensorAccess::read && tensor.storage.buffer != nullptr &&
            tensor.storage.buffer->domain() == session_api::MemoryDomain::pinned_host;
    });
    if (auto waited = wait_for(dependencies, reads_host); !waited) return waited.error();
    std::vector<Fp16Tensor> inputs;
    std::vector<Fp16Tensor> outputs;
    std::map<const void*, FxTensor::Type> special;  // the tensors of an exact program that are not int32
    std::vector<session_api::BufferHandle> retained;
    struct Download final { void* host; const void* device; std::size_t bytes; cudaEvent_t turn; };
    std::vector<Download> downloads;
    std::vector<cudaEvent_t> uploaded;  // on copies_
    struct Bytes final { int channels; Extent extent; std::int32_t* numbers; std::uint8_t* bytes; };
    std::vector<Bytes> narrowed;  // the outputs of a program of halves that the host takes as bytes
    for (const auto& tensor : tensors) {
        const auto buffer = std::dynamic_pointer_cast<SessionBuffer>(tensor.storage.buffer);
        if (!buffer || buffer->owner_id() != owner_id_ || buffer->domain() == session_api::MemoryDomain::host) {
            return invalid(tensor, "needs a device or pinned buffer of this session");
        }
        auto expected = session_api::TensorDataType::int32;
        if (half != nullptr) {
            const auto id = half->program().find(tensor.name);
            if (id == half->program().types.size()) return invalid(tensor, "no such tensor");
            expected = data_type_of(half->program().types[id]);
        }
        // The host can exchange the integers of a stage as bytes.
        const bool bytes_only = expected == session_api::TensorDataType::int32 &&
            buffer->domain() == session_api::MemoryDomain::pinned_host &&
            (tensor.data_type == session_api::TensorDataType::int8 || tensor.data_type == session_api::TensorDataType::uint8);
        // A stage that is not normative can exchange FP16 numbers with others.
        const bool halves = (half != nullptr ? expected == session_api::TensorDataType::int32
                                             : stage->descriptor().numerics_profile.empty()) &&
            tensor.data_type == session_api::TensorDataType::float16;
        if ((tensor.data_type != expected && !bytes_only && !halves) || tensor.shape.size() != 4U || tensor.shape[0] != 1 ||
            !std::all_of(tensor.shape.begin(), tensor.shape.end(),
                         [](std::int64_t size) { return size > 0 && size <= 65535; })) {
            return invalid(tensor, "wrong type or shape");
        }
        std::size_t elements = 1;
        for (const auto size : tensor.shape) elements *= static_cast<std::size_t>(size);
        const auto bytes = elements * tensor_element_bytes(tensor.data_type);
        const auto offset = tensor.storage.offset_bytes;
        if (offset > buffer->size_bytes() || tensor.storage.size_bytes > buffer->size_bytes() - offset ||
            tensor.storage.size_bytes < bytes) {
            return invalid(tensor, "its buffer is too small");
        }
        const bool reads = tensor.access == session_api::TensorAccess::read;
        auto* address = static_cast<std::byte*>(buffer->data()) + offset;
        const int channels = static_cast<int>(tensor.shape[1]);
        const Extent extent{static_cast<int>(tensor.shape[2]), static_cast<int>(tensor.shape[3])};
        bool interleaved = false;
        if (buffer->domain() == session_api::MemoryDomain::provider_device) {
            using Layout = SessionBuffer::Layout;
            const auto held = exact != nullptr ? fx_executor_->type(exact->program(), tensor.name) : FxTensor::Type::int32;
            const auto packed = held == FxTensor::Type::wide ? Layout::wide : Layout::byte;
            if (!reads) {
                // Planes suit programs of halves better, so without exact stages there is nothing else.
                const bool whole = fx_executor_ != nullptr && tensor.data_type == session_api::TensorDataType::int32 &&
                    offset == 0U && FxTensor::can_interleave(channels);
                buffer->set_layout(!whole ? Layout::planar : held != FxTensor::Type::int32 &&
                                   FxTensor::packed_bytes(held, channels, extent) <= buffer->size_bytes() ? packed : Layout::interleaved);
            }
            const auto layout = buffer->layout();
            interleaved = layout != Layout::planar;
            if (layout == Layout::wide || layout == Layout::byte) {
                if (held != FxTensor::Type::int32 && layout == packed) {
                    interleaved = false;
                    special[address] = held;
                } else {
                    auto device = unpacked(stage_id + "/" + std::string(tensor.name), {tensor.name, channels, extent, address}, layout, true);
                    if (!device) return device.error();
                    address = device.value();
                }
            }
        } else if (elements > 1U || half != nullptr || bytes_only || halves) {  // the exact executor reads single values, such as a QP, from the host
            // By size alone, so that copies into and out of the same host buffer keep their order.
            const bool apart = bytes >= overlapped_bytes;
            const auto key = stage_id + "/" + std::string(tensor.name) + (apart ? "/copies" : "");
            auto device = staging(key, bytes);
            if (!device) return device.error();
            const auto turn = apart ? staging_.at(key).turn.data : nullptr;
            if (turn != nullptr && !reads) {
                const auto status = cudaStreamWaitEvent(stream_, turn, 0);
                if (status != cudaSuccess) return cuda_error("cudaStreamWaitEvent staging", status);
            }
            if (reads) {
                auto copied = turn != nullptr
                    ? copy_in(device.value(), address, bytes, turn)
                    : copy_async(device.value(), address, bytes, cudaMemcpyHostToDevice, stream_, "stage input");
                if (!copied) return copied.error();
                if (turn != nullptr) uploaded.push_back(turn);
            } else {
                downloads.push_back({address, device.value(), bytes, turn});
            }
            address = device.value();
            if (half != nullptr && bytes_only) {
                auto numbers = staging(stage_id + "/" + std::string(tensor.name) + "/int32", elements * sizeof(std::int32_t));
                if (!numbers) return numbers.error();
                auto* values = reinterpret_cast<std::int32_t*>(numbers.value());
                auto* packed = reinterpret_cast<std::uint8_t*>(address);
                if (reads) {
                    const auto status = ops::widen(packed, tensor.data_type == session_api::TensorDataType::int8, channels,
                                                   extent.height, extent.width, {values, 1, extent.height * extent.width}, stream_);
                    if (status != cudaSuccess) return cuda_error("bytes of a stage input", status);
                } else {
                    narrowed.push_back({channels, extent, values, packed});
                }
                address = numbers.value();
            }
        }
        if (halves) special[address] = FxTensor::Type::half;
        if (bytes_only) {
            special[address] = tensor.data_type == session_api::TensorDataType::int8 ? FxTensor::Type::int8
                                                                                     : FxTensor::Type::uint8;
        }
        (reads ? inputs : outputs).push_back({tensor.name, channels, extent, address, interleaved, half != nullptr && halves});
        retained.push_back(tensor.storage.buffer);
    }

    const bool profiled = active_profiler != nullptr && active_profiler->enabled();
    std::pair<cudaEvent_t, cudaEvent_t> events{};
    if (profiled) {
        auto created = create_profile_events("cudaEventCreate program profile");
        if (!created) return created.error();
        events = created.value();
        static_cast<void>(cudaEventRecord(events.first, stream_));
    }
    Result<void> ran;
    if (exact != nullptr) {
        const auto integers = [&](const std::vector<Fp16Tensor>& views) {
            std::vector<FxTensor> all;
            for (const auto& t : views) {
                const auto found = special.find(t.data);
                all.push_back({t.name, t.channels, t.extent, t.data, t.interleaved,
                               found == special.end() ? FxTensor::Type::int32 : found->second});
            }
            return all;
        };
        ran = fx_executor_->run(exact->program(), integers(inputs), integers(outputs));
    } else {
        ran = half->executor().run(half->program(), inputs, outputs);
    }
    if (profiled) {
        static_cast<void>(cudaEventRecord(events.second, stream_));
        active_profiler->record_cuda_stage(stage_id, events.first, events.second);
    }
    for (const auto turn : uploaded) {
        if (const auto status = cudaEventRecord(turn, stream_); status != cudaSuccess) {
            return cuda_error("cudaEventRecord staging", status);
        }
    }
    if (!ran) return ran.error();
    for (const auto& [channels, extent, numbers, bytes] : narrowed) {
        const auto status = ops::narrow({numbers, 1, extent.height * extent.width}, channels, extent.height, extent.width,
                                        bytes, stream_);
        if (status != cudaSuccess) return cuda_error("bytes of a stage output", status);
    }
    bool overlapped = false;
    for (const auto& output : downloads) {
        const bool apart = output.turn != nullptr;
        overlapped = overlapped || apart;
        auto copied = apart ? copy_out(output.host, output.device, output.bytes, output.turn)
                            : copy_async(output.host, output.device, output.bytes, cudaMemcpyDeviceToHost, stream_, "stage output");
        if (!copied) return copied.error();
    }

    std::function<Result<void>()> verify;
    if (exact != nullptr) {
        auto free = std::find_if(fx_reports_.begin(), fx_reports_.end(), [](const auto& word) { return word.use_count() == 1; });
        if (free == fx_reports_.end()) {
            void* word = nullptr;
            const auto status = pinned_malloc(&word, sizeof(std::uint32_t));
            if (status != cudaSuccess) return cuda_error("cudaMallocHost failure report", status);
            fx_reports_.emplace_back(static_cast<std::uint32_t*>(word),
                                     [](std::uint32_t* pinned) { static_cast<void>(cudaFreeHost(pinned)); });
            free = std::prev(fx_reports_.end());
        }
        const auto report = *free;
        *report = 0;
        if (auto reported = fx_executor_->report_failure(report.get()); !reported) return reported.error();
        verify = [executor = fx_executor_, report, stage_id, provider = provider_, cleared = false]() mutable -> Result<void> {
            if (*report == 0U) return {};
            if (!cleared) {
                if (auto status = executor->clear_failure(); !status) return status;
                cleared = true;
            }
            return Error(ErrorCode::malformed_bitstream, stage_id + ": a value left the range of exact numerics", provider);
        };
    }
    cudaEvent_t finished{};
    if (const auto status = cudaEventCreateWithFlags(&finished, waited_event_flags); status != cudaSuccess) {
        return cuda_error("cudaEventCreateWithFlags completion", status);
    }
    auto status = cudaEventRecord(finished, stream_);
    if (status == cudaSuccess && overlapped) {  // the stage is done when both streams are
        status = cudaStreamWaitEvent(copies_.stream, finished, 0);
        if (status == cudaSuccess) status = cudaEventRecord(finished, copies_.stream);
    }
    if (status != cudaSuccess) {
        static_cast<void>(cudaEventDestroy(finished));
        return cuda_error("cudaEventRecord completion", status);
    }
    return std::static_pointer_cast<session_api::ICompletion>(
        std::make_shared<StreamCompletion>(owner_id_, finished, std::move(retained), std::move(verify)));
}

}  // namespace nvcr::cuda
