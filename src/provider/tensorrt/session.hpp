#pragma once

// Codec-agnostic TensorRT execution-provider session, internal to NVCR.
// Codecs describe their stages; the session validates each stage against its
// deserialized engine and owns the runtime, execution contexts, CUDA graphs,
// stream, device memory and bundle identity checks. Codec semantics (stage
// order, quantization, entropy, references) stay in the codec.

#include "nvcr/common/error.hpp"
#include "nvcr/configuration/configuration.hpp"
#include "nvcr/provider/experimental/session.hpp"
#include "nvcr/provider/provider_api.hpp"

#include "../../deterministic/cuda_executor.hpp"
#include "../../deterministic/normative_stage.hpp"
#include "../cuda/session.hpp"

#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace nvcr::tensorrt {

namespace fs = std::filesystem;
namespace session_api = provider::experimental;

inline constexpr std::string_view subsystem = "tensorrt";

using cuda::active_profiler;
using cuda::allocate_cuda;
using cuda::allocate_device_tensor;
using cuda::allocate_device_tensor_scratch;
using cuda::copy_async;
using cuda::create_profile_events;
using cuda::cuda_error;
using cuda::cuda_graphs_allowed;
using cuda::CudaAllocation;
using cuda::CudaEvent;
using cuda::DeviceTensor;
using cuda::Dims;
using cuda::EngineOutputStorage;
using cuda::find_device_tensor;
using cuda::make_dims;
using cuda::record_cuda_event;
using cuda::synchronize_event;
using cuda::synchronize_stream;
using cuda::tensor_bytes;
using cuda::tensor_element_bytes;

[[nodiscard]] Error backend_error(std::string message);

[[nodiscard]] inline Dims device_shape(const nvinfer1::Dims& shape) {
    static_assert(Dims::MAX_DIMS == nvinfer1::Dims::MAX_DIMS);
    Dims result{shape.nbDims, {}};
    std::copy_n(shape.d, Dims::MAX_DIMS, result.d);
    return result;
}

[[nodiscard]] inline nvinfer1::Dims plan_shape(const Dims& shape) {
    nvinfer1::Dims result{};
    result.nbDims = shape.nbDims;
    std::copy_n(shape.d, Dims::MAX_DIMS, result.d);
    return result;
}

class TensorRTLogger final : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* message) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::clog << "[TensorRT] " << (message != nullptr ? message : "") << '\n';
        }
    }
};

struct CudaGraphInvocation final {
    ~CudaGraphInvocation() {
        if (executable != nullptr) static_cast<void>(cudaGraphExecDestroy(executable));
        if (graph != nullptr) static_cast<void>(cudaGraphDestroy(graph));
    }
    CudaGraphInvocation() = default;
    CudaGraphInvocation(const CudaGraphInvocation&) = delete;
    CudaGraphInvocation& operator=(const CudaGraphInvocation&) = delete;
    CudaGraphInvocation(CudaGraphInvocation&& other) noexcept
        : signature(std::move(other.signature)),
          graph(std::exchange(other.graph, nullptr)),
          executable(std::exchange(other.executable, nullptr)) {}
    CudaGraphInvocation& operator=(CudaGraphInvocation&& other) noexcept {
        if (this != &other) {
            if (executable != nullptr) static_cast<void>(cudaGraphExecDestroy(executable));
            if (graph != nullptr) static_cast<void>(cudaGraphDestroy(graph));
            signature = std::move(other.signature);
            graph = std::exchange(other.graph, nullptr);
            executable = std::exchange(other.executable, nullptr);
        }
        return *this;
    }

    std::vector<std::uintptr_t> signature;
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
};

struct EngineInstance final {
    fs::path path;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
    std::vector<CudaGraphInvocation> graph_invocations;
    // Execution mode is owned by this backend session, never process-global.
    bool low_memory_mode{true};
    void* shared_context_memory{};
    std::int64_t shared_context_memory_bytes{};
    bool use_cuda_graphs{};
    std::size_t graph_hits{};
    std::size_t graph_captures{};
};

constexpr std::size_t max_cuda_graph_invocations_per_engine = 16;

enum class ContextPolicy : std::uint8_t {
    per_engine,
    shared_workspace_persistent,
    persistent,
};

[[nodiscard]] std::string_view context_policy_name(ContextPolicy policy) noexcept;

// Codec-supplied TensorRT stage contract. The session validates it against the
// deserialized engine. Warm-up dimensions resolve dynamic input axes; zero
// selects the engine's optimization-profile minimum.
struct TensorRTTensorSpec final {
    std::string name;
    nvinfer1::TensorIOMode mode{};
    std::array<std::int64_t, 4> dimensions{};
    std::array<std::int64_t, 4> warmup_dimensions{};
    session_api::TensorDataType data_type{session_api::TensorDataType::float16};
    std::size_t rank{4};
};

struct TensorRTStageSpec final {
    std::string filename;
    std::vector<TensorRTTensorSpec> tensors;
};

[[nodiscard]] Result<std::string> read_text_file(const fs::path& path);
[[nodiscard]] Result<std::string> read_json_string(std::string_view text, std::string_view key);
bool valid_sha256(std::string_view value);
class TensorRTStage final : public session_api::IExecutableStage {
public:
    TensorRTStage(
        session_api::ExecutableStageDescriptor descriptor,
        std::string owner_id,
        std::size_t engine_index)
        : descriptor_(std::move(descriptor)),
          owner_id_(std::move(owner_id)),
          engine_index_(engine_index) {}

    [[nodiscard]] const session_api::ExecutableStageDescriptor& descriptor()
        const noexcept override {
        return descriptor_;
    }

    [[nodiscard]] std::string_view owner_id() const noexcept override {
        return owner_id_;
    }

    [[nodiscard]] std::size_t engine_index() const noexcept { return engine_index_; }

private:
    session_api::ExecutableStageDescriptor descriptor_;
    std::string owner_id_;
    std::size_t engine_index_{};
};

// A normative stage: a portable program run by the exact CUDA executor on the
// session's stream instead of a TensorRT plan.
class TensorRTExactStage final : public session_api::IExecutableStage {
public:
    TensorRTExactStage(
        session_api::ExecutableStageDescriptor descriptor,
        std::string owner_id,
        deterministic::NormativeProgram program,
        std::shared_ptr<deterministic::CudaExecutor> executor)
        : descriptor_(std::move(descriptor)),
          owner_id_(std::move(owner_id)),
          program_(std::move(program)),
          executor_(std::move(executor)) {}

    [[nodiscard]] const session_api::ExecutableStageDescriptor& descriptor()
        const noexcept override {
        return descriptor_;
    }
    [[nodiscard]] std::string_view owner_id() const noexcept override { return owner_id_; }
    [[nodiscard]] const deterministic::Program& program() const noexcept { return *program_.program; }
    [[nodiscard]] deterministic::CudaExecutor& executor() const noexcept { return *executor_; }

private:
    session_api::ExecutableStageDescriptor descriptor_;
    std::string owner_id_;
    deterministic::NormativeProgram program_;  // owns the program the executor reads
    std::shared_ptr<deterministic::CudaExecutor> executor_;
};

// Adds TensorRT plans and nvcr.intconv.v1 stages to what a program session runs.
class TensorRTExecutionSession final : public cuda::ProgramSession {
public:
    TensorRTExecutionSession();
    ~TensorRTExecutionSession() override;

    // Prepares the runtime, stream and scratch arena and validates the bundle
    // identity, target and file digests. Codecs then load their stages with
    // load_stage() and call finalize_stages() before executing; a codec that
    // holds only the generic IProviderSession is finalized by its first submit().
    [[nodiscard]] Result<void> initialize(const RuntimeConfiguration& configuration);
    [[nodiscard]] Result<session_api::ExecutableStage> load_stage(
        TensorRTStageSpec specification, std::string codec_id);
    [[nodiscard]] Result<void> finalize_stages();

    [[nodiscard]] std::string_view execution_mode() const noexcept {
        return context_policy_name(context_policy_);
    }

    [[nodiscard]] Result<session_api::ExecutableStage> load_stage(
        session_api::ExecutableStageDescriptor descriptor) override;

    // nvcr.intconv.v1 and nvcr.fx.v1 on SM 8.0 and newer.
    [[nodiscard]] bool supports_numerics_profile(std::string_view profile) const noexcept override;

    [[nodiscard]] Result<session_api::Completion> submit(
        const session_api::ExecutableStage& stage,
        std::span<const session_api::TensorView> tensors,
        std::span<const session_api::ExecutionDependency> dependencies) override;

    [[nodiscard]] Result<void> reset() override;

    [[nodiscard]] Result<std::vector<DeviceTensor>> run_stage(
        std::size_t engine_index,
        std::span<const DeviceTensor* const> inputs,
        EngineOutputStorage output_storage = EngineOutputStorage::owned);

    [[nodiscard]] Result<std::vector<DeviceTensor>> run_stage(
        const session_api::ExecutableStage& stage,
        std::span<const DeviceTensor* const> inputs,
        EngineOutputStorage output_storage = EngineOutputStorage::owned,
        std::span<const std::string_view> wanted = {}) override;

    [[nodiscard]] std::vector<session_api::ExecutableStage> loaded_stages() const {
        return {stages_.begin(), stages_.end()};
    }

private:
    [[nodiscard]] Result<session_api::Completion> submit_impl(
        const std::shared_ptr<const TensorRTStage>& stage,
        std::span<const session_api::TensorView> tensors,
        std::span<const session_api::ExecutionDependency> dependencies,
        nvinfer1::IExecutionContext* prepared_context = nullptr,
        std::chrono::steady_clock::time_point setup_start = {});
    [[nodiscard]] Result<session_api::ExecutableStage> load_validated_stage(
        session_api::ExecutableStageDescriptor descriptor, TensorRTStageSpec specification);
    [[nodiscard]] Result<session_api::ExecutableStage> load_exact_stage(
        session_api::ExecutableStageDescriptor descriptor);
    [[nodiscard]] Result<std::vector<DeviceTensor>> run_exact_stage(
        const TensorRTExactStage& stage,
        std::span<const DeviceTensor* const> inputs,
        EngineOutputStorage output_storage);

    TensorRTLogger logger_;
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::vector<EngineInstance> engines_;
    std::vector<TensorRTStageSpec> stage_specs_;
    std::vector<std::shared_ptr<const TensorRTStage>> stages_;
    std::vector<std::shared_ptr<const TensorRTExactStage>> exact_stages_;
    ContextPolicy context_policy_{ContextPolicy::per_engine};
    bool ready_{};
    bool initialized_{};
    bool profiling_enabled_{};
    bool fixed_shape_profile_{};
};

[[nodiscard]] provider::ProviderDescriptor provider_descriptor();
// Creates a session with a validated bundle and no stages; the codec loads its
// stages and finalizes it.
[[nodiscard]] Result<std::shared_ptr<session_api::IProviderSession>> make_provider_session(
    const RuntimeConfiguration& configuration);

}  // namespace nvcr::tensorrt
