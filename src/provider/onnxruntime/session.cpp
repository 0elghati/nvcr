#include "session.hpp"

#include "nvcr/provider/experimental/session.hpp"
#include "nvcr/runtime/registry.hpp"

#include "../../common/sha256.hpp"
#include "../../deterministic/fx_program.hpp"
#include "../../deterministic/normative_stage.hpp"
#include "nvcr/numerics/profiles.hpp"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__ANDROID__)
#include <sys/system_properties.h>
#endif
#if !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace nvcr::provider::onnxruntime {
namespace {

namespace fs = std::filesystem;
namespace session_api = provider::experimental;

constexpr std::string_view subsystem = "provider.onnxruntime";

struct ExecutionTarget final {
    std::string_view provider_id;
    std::string_view runtime_name;  // as reported by Ort::GetAvailableProviders()
    std::string_view target_device;
    std::string_view display_name;
    bool dynamic_shapes;
};

constexpr std::array<ExecutionTarget, 3> execution_targets{{
    {"onnxruntime-cpu", "CPUExecutionProvider", "cpu", "ONNX Runtime CPU", true},
    {"onnxruntime-cuda", "CUDAExecutionProvider", "cuda", "ONNX Runtime CUDA", true},
    // QNN HTP compiles fixed shapes, so artifacts must be exported per profile.
    {"onnxruntime-qnn", "QNNExecutionProvider", "qnn-htp", "ONNX Runtime QNN HTP", false},
}};

#if defined(_WIN32)
constexpr const char* qnn_htp_backend = "QnnHtp.dll";
#else
constexpr const char* qnn_htp_backend = "libQnnHtp.so";
#endif

Error session_error(ErrorCode code, std::string message) {
    return Error(code, std::move(message), std::string(subsystem));
}

std::string environment_value(const char* name) {
    const char* value = std::getenv(name);
    return value == nullptr ? std::string{} : std::string(value);
}

std::optional<GraphOptimizationLevel> optimization_level(std::string_view level) {
    if (level == "disable") return GraphOptimizationLevel::ORT_DISABLE_ALL;
    if (level == "basic") return GraphOptimizationLevel::ORT_ENABLE_BASIC;
    if (level == "extended") return GraphOptimizationLevel::ORT_ENABLE_EXTENDED;
    if (level == "all") return GraphOptimizationLevel::ORT_ENABLE_ALL;
    return std::nullopt;
}

struct QnnSettings final {
    GraphOptimizationLevel level{GraphOptimizationLevel::ORT_ENABLE_ALL};
    std::map<std::string, std::string> options{{"backend_path", qnn_htp_backend}};
};

// Settings a codec requested for a stage ("qnn.*"); NVCR_QNN_* variables override them.
Result<QnnSettings> qnn_settings(const session_api::ExecutableStageDescriptor& descriptor) {
    QnnSettings settings;
    for (const auto& [key, value] : descriptor.provider_options) {
        if (!key.starts_with("qnn.")) continue;
        const auto name = key.substr(4);
        if (name == "graph_optimization" && optimization_level(value)) {
            settings.level = *optimization_level(value);
        } else if (name == "htp_performance_mode" ||
                   name == "htp_graph_finalization_optimization_mode") {
            settings.options[name] = value;
        } else {
            return session_error(ErrorCode::invalid_argument,
                                 "unsupported provider option: " + key + "=" + value);
        }
    }
    if (const auto mode = environment_value("NVCR_QNN_HTP_PERFORMANCE_MODE"); !mode.empty()) {
        settings.options["htp_performance_mode"] = mode;
    }
    if (const auto mode = environment_value("NVCR_QNN_HTP_FINALIZATION_MODE"); !mode.empty()) {
        settings.options["htp_graph_finalization_optimization_mode"] = mode;
    }
    return settings;
}

// External data files named by an ONNX model: each TensorProto.external_data
// entry serializes as 0a 08 "location" 12 <length> <file>.
std::optional<std::vector<std::string>> external_data_files(std::string_view model) {
    constexpr std::string_view marker{"\x0a\x08location\x12", 11};
    std::vector<std::string> files;
    for (auto at = model.find(marker); at != std::string_view::npos;
         at = model.find(marker, at + 1)) {
        const auto start = at + marker.size() + 1;
        if (start > model.size()) return std::nullopt;
        const auto length = static_cast<unsigned char>(model[start - 1]);
        if (length == 0U || length >= 0x80U || start + length > model.size()) return std::nullopt;
        std::string name(model.substr(start, length));
        if (name.find_first_of("/\\") != std::string::npos || name.starts_with("..")) {
            return std::nullopt;
        }
        if (std::find(files.begin(), files.end(), name) == files.end()) files.push_back(name);
    }
    return files;
}

// The SoC, OS build and QNN libraries a compiled graph was built for; empty
// when the QNN libraries cannot be located.
const std::string& qnn_target_identity() {
    static const std::string identity = [] {
        std::string result;
#if defined(__ANDROID__)
        for (const char* property : {"ro.soc.model", "ro.build.fingerprint"}) {
            char value[PROP_VALUE_MAX]{};
            __system_property_get(property, value);
            result += std::string(property) + "=" + value + "\n";
        }
#endif
#if !defined(_WIN32)
        void* handle = dlopen(qnn_htp_backend, RTLD_LAZY | RTLD_LOCAL);
        if (handle == nullptr) return std::string{};
        Dl_info info{};
        void* symbol = dlsym(handle, "QnnInterface_getProviders");
        if (symbol == nullptr || dladdr(symbol, &info) == 0 || info.dli_fname == nullptr) {
            dlclose(handle);
            return std::string{};
        }
        std::vector<fs::path> libraries;
        std::error_code error;
        for (const auto& entry : fs::directory_iterator(fs::path(info.dli_fname).parent_path(), error)) {
            if (entry.path().filename().string().starts_with("libQnn")) libraries.push_back(entry.path());
        }
        dlclose(handle);
        std::sort(libraries.begin(), libraries.end());
        for (const auto& library : libraries) {
            const auto modified = fs::last_write_time(library, error).time_since_epoch().count();
            result += library.filename().string() + "=" + std::to_string(fs::file_size(library, error)) +
                ":" + std::to_string(static_cast<long long>(modified)) + "\n";
        }
#endif
        return result;
    }();
    return identity;
}

// Compiled QNN graphs are cached as EPContext models in <bundle>/.nvcr-cache
// (NVCR_ONNXRUNTIME_CACHE_DIR, or "off"). The file name hashes everything that
// shapes the compiled graph, so a changed input never reuses an old one.
std::optional<fs::path> context_cache_path(
    const fs::path& model, const std::string& component_id, const std::string& bundle,
    const QnnSettings& settings) {
    const auto configured = environment_value("NVCR_ONNXRUNTIME_CACHE_DIR");
    if (configured == "off" || qnn_target_identity().empty()) return std::nullopt;
    const fs::path directory = configured.empty() ? fs::path(bundle) / ".nvcr-cache" : fs::path(configured);
    std::error_code error;
    fs::create_directories(directory, error);
    if (!fs::is_directory(directory, error)) return std::nullopt;

    std::ifstream input(model, std::ios::binary);
    const std::string bytes{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    const auto data = external_data_files(bytes);
    if (!input || !data) return std::nullopt;

    std::string key = std::string("onnxruntime=") + OrtGetApiBase()->GetVersionString() + "\n" +
        "graph=" + std::to_string(static_cast<int>(settings.level)) + "\n" + qnn_target_identity() +
        "model=" + detail::sha256_text(bytes) + "\n";
    for (const auto& [name, value] : settings.options) key += name + "=" + value + "\n";
    for (const auto& name : *data) {
        auto digest = detail::sha256_file(model.parent_path() / name, subsystem);
        if (!digest) return std::nullopt;
        key += name + "=" + digest.value() + "\n";
    }
    return directory / (component_id + "-" + detail::sha256_text(key).substr(0, 32) + ".onnx");
}

Ort::Env& environment() {
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "nvcr");
    return env;
}

std::string next_owner_id() {
    static std::atomic<std::uint64_t> next{0};
    return "onnxruntime-session-" + std::to_string(++next);
}

// A plain file stem: codec bundles name parts such as "i_analysis" or
// "MLVCEncoder_320x192"; separators and dots are never accepted.
bool simple_component_id(std::string_view id) {
    return !id.empty() && std::all_of(id.begin(), id.end(), [](char character) {
        return (character >= 'a' && character <= 'z') ||
            (character >= 'A' && character <= 'Z') ||
            (character >= '0' && character <= '9') || character == '_';
    });
}

std::optional<ONNXTensorElementDataType> onnx_type(session_api::TensorDataType type) {
    switch (type) {
    case session_api::TensorDataType::uint8: return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
    case session_api::TensorDataType::int8: return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
    case session_api::TensorDataType::int32: return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
    case session_api::TensorDataType::float16: return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
    case session_api::TensorDataType::float32: return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    case session_api::TensorDataType::int16: return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16;
    }
    return std::nullopt;
}

std::size_t element_bytes(session_api::TensorDataType type) {
    switch (type) {
    case session_api::TensorDataType::uint8:
    case session_api::TensorDataType::int8: return 1;
    case session_api::TensorDataType::int16:
    case session_api::TensorDataType::float16: return 2;
    case session_api::TensorDataType::int32:
    case session_api::TensorDataType::float32: return 4;
    }
    return 0;
}

std::string hex(std::span<const std::byte> bytes) {
    constexpr std::string_view digits = "0123456789abcdef";
    std::string output;
    output.reserve(bytes.size() * 2);
    for (const auto byte : bytes) {
        const auto value = std::to_integer<unsigned>(byte);
        output.push_back(digits[value >> 4U]);
        output.push_back(digits[value & 0xfU]);
    }
    return output;
}

class OrtBuffer final : public session_api::IProviderBuffer {
public:
    OrtBuffer(std::size_t size, session_api::MemoryDomain domain, std::string owner_id)
        : storage_(std::make_unique<std::byte[]>(size)),
          size_(size),
          domain_(domain),
          owner_id_(std::move(owner_id)) {}

    [[nodiscard]] std::size_t size_bytes() const noexcept override { return size_; }
    [[nodiscard]] session_api::MemoryDomain domain() const noexcept override { return domain_; }
    [[nodiscard]] std::string_view owner_id() const noexcept override { return owner_id_; }
    [[nodiscard]] std::span<std::byte> host_bytes() noexcept override {
        return {storage_.get(), size_};
    }

private:
    std::unique_ptr<std::byte[]> storage_;
    std::size_t size_;
    session_api::MemoryDomain domain_;
    std::string owner_id_;
};

class OrtStage final : public session_api::IExecutableStage {
public:
    OrtStage(
        session_api::ExecutableStageDescriptor descriptor,
        std::string owner_id,
        Ort::Session session)
        : descriptor_(std::move(descriptor)),
          owner_id_(std::move(owner_id)),
          session_(std::move(session)) {
        Ort::AllocatorWithDefaultOptions allocator;
        for (std::size_t index = 0; index < session_.GetInputCount(); ++index) {
            input_names_.emplace_back(session_.GetInputNameAllocated(index, allocator).get());
            input_types_.push_back(
                session_.GetInputTypeInfo(index).GetTensorTypeAndShapeInfo().GetElementType());
        }
        for (std::size_t index = 0; index < session_.GetOutputCount(); ++index) {
            output_names_.emplace_back(session_.GetOutputNameAllocated(index, allocator).get());
            output_types_.push_back(
                session_.GetOutputTypeInfo(index).GetTensorTypeAndShapeInfo().GetElementType());
        }
    }

    [[nodiscard]] const session_api::ExecutableStageDescriptor& descriptor() const noexcept override {
        return descriptor_;
    }
    [[nodiscard]] std::string_view owner_id() const noexcept override { return owner_id_; }

    // Every floating-point input and output uses the declared precision;
    // integer tensors (for example a quality index) are unaffected.
    [[nodiscard]] bool float_tensors_are(ONNXTensorElementDataType precision) const noexcept {
        const auto matches = [precision](ONNXTensorElementDataType type) {
            const bool floating = type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 ||
                type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
                type == ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE ||
                type == ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16;
            return !floating || type == precision;
        };
        return std::all_of(input_types_.begin(), input_types_.end(), matches) &&
            std::all_of(output_types_.begin(), output_types_.end(), matches);
    }

    [[nodiscard]] std::optional<ONNXTensorElementDataType> type_of(
        std::string_view name, bool output) const noexcept {
        const auto& names = output ? output_names_ : input_names_;
        const auto& types = output ? output_types_ : input_types_;
        for (std::size_t index = 0; index < names.size(); ++index) {
            if (names[index] == name) return types[index];
        }
        return std::nullopt;
    }

    const std::vector<std::string>& input_names() const noexcept { return input_names_; }
    const std::vector<std::string>& output_names() const noexcept { return output_names_; }
    Ort::Session& session() const noexcept { return session_; }

private:
    session_api::ExecutableStageDescriptor descriptor_;
    std::string owner_id_;
    mutable Ort::Session session_;
    std::vector<std::string> input_names_;
    std::vector<std::string> output_names_;
    std::vector<ONNXTensorElementDataType> input_types_;
    std::vector<ONNXTensorElementDataType> output_types_;
};

// A normative stage: a portable program run by the exact CPU reference.
class ExactStage final : public session_api::IExecutableStage {
public:
    ExactStage(session_api::ExecutableStageDescriptor descriptor, std::string owner_id,
               deterministic::NormativeProgram program)
        : descriptor_(std::move(descriptor)), owner_id_(std::move(owner_id)),
          program_(std::move(program)) {}

    [[nodiscard]] const session_api::ExecutableStageDescriptor& descriptor() const noexcept override {
        return descriptor_;
    }
    [[nodiscard]] std::string_view owner_id() const noexcept override { return owner_id_; }
    [[nodiscard]] const deterministic::NormativeProgram& program() const noexcept { return program_; }

private:
    session_api::ExecutableStageDescriptor descriptor_;
    std::string owner_id_;
    deterministic::NormativeProgram program_;
};

// An nvcr.fx.v1 stage: a program run by the CPU reference executor.
class FxStage final : public session_api::IExecutableStage {
public:
    FxStage(session_api::ExecutableStageDescriptor descriptor, std::string owner_id,
            deterministic::fx::Program program)
        : descriptor_(std::move(descriptor)), owner_id_(std::move(owner_id)), program_(std::move(program)) {}

    [[nodiscard]] const session_api::ExecutableStageDescriptor& descriptor() const noexcept override {
        return descriptor_;
    }
    [[nodiscard]] std::string_view owner_id() const noexcept override { return owner_id_; }
    [[nodiscard]] const deterministic::fx::Program& program() const noexcept { return program_; }

private:
    session_api::ExecutableStageDescriptor descriptor_;
    std::string owner_id_;
    deterministic::fx::Program program_;
};

// Run() returns after the outputs are written, so every completion is ready.
class OrtCompletion final : public session_api::ICompletion {
public:
    explicit OrtCompletion(std::string_view owner_id) : owner_id_(owner_id) {}

    [[nodiscard]] std::string_view owner_id() const noexcept override { return owner_id_; }
    [[nodiscard]] bool ready() const noexcept override { return true; }
    [[nodiscard]] Result<void> wait() override { return {}; }

private:
    std::string owner_id_;
};

class OrtExecutionSession final : public session_api::IProviderSession {
public:
    OrtExecutionSession(const ExecutionTarget& target, std::int32_t device_id)
        : target_(target), device_id_(device_id), owner_id_(next_owner_id()) {}

    [[nodiscard]] std::string_view owner_id() const noexcept override { return owner_id_; }

    [[nodiscard]] Result<session_api::BufferHandle> allocate(
        std::size_t size_bytes, session_api::MemoryDomain domain) override {
        if (size_bytes == 0) {
            return session_error(ErrorCode::invalid_argument, "buffer size must be non-zero");
        }
        if (domain == session_api::MemoryDomain::provider_device) {
            return session_error(
                ErrorCode::not_implemented,
                "ONNX Runtime sessions allocate host buffers only");
        }
        try {
            return session_api::BufferHandle(
                std::make_shared<OrtBuffer>(size_bytes, domain, owner_id_));
        } catch (const std::bad_alloc&) {
            return session_error(ErrorCode::resource_exhausted, "unable to allocate host buffer");
        }
    }

    // The CPU target runs nvcr.intconv.v1, nvcr.fx.v1 and v2 through their CPU
    // references. Other execution providers (CUDA, QNN) do not implement them.
    [[nodiscard]] bool supports_numerics_profile(std::string_view profile) const noexcept override {
        return target_.runtime_name == "CPUExecutionProvider" &&
            (profile == deterministic::intconv_profile || numerics::is_fx(profile));
    }

    [[nodiscard]] Result<session_api::ExecutableStage> load_stage(
        session_api::ExecutableStageDescriptor descriptor) override {
        if (numerics::is_fx(descriptor.numerics_profile)) return load_fx_stage(std::move(descriptor));
        auto normative = deterministic::is_normative(descriptor);
        if (!normative) return normative.error();
        if (normative.value()) {
            if (!supports_numerics_profile(descriptor.numerics_profile)) {
                return session_error(
                    ErrorCode::incompatible_precision,
                    descriptor.stage_id + " requires " + descriptor.numerics_profile + ", which the " +
                        std::string(target_.runtime_name) + " target does not implement");
            }
            auto program = deterministic::load_normative_program(descriptor);
            if (!program) return program.error();
            return session_api::ExecutableStage(std::make_shared<ExactStage>(
                std::move(descriptor), owner_id_, std::move(program.value())));
        }
        const auto& artifact = descriptor.artifact;
        if (!simple_component_id(artifact.component_id)) {
            return session_error(
                ErrorCode::invalid_argument,
                "stage component id must be a lowercase identifier: " + artifact.component_id);
        }
        auto qnn_requested = qnn_settings(descriptor);
        if (!qnn_requested) return qnn_requested.error();
        const auto path = fs::path(artifact.path) / (artifact.component_id + ".onnx");
        std::error_code error;
        if (!fs::is_regular_file(path, error)) {
            return session_error(
                ErrorCode::missing_artifact, "ONNX stage is missing: " + path.string());
        }
        if (!artifact.expected_digest.empty()) {
            auto digest = detail::sha256_file(path, subsystem);
            if (!digest) return digest.error();
            if (digest.value() != hex(artifact.expected_digest)) {
                return session_error(
                    ErrorCode::digest_mismatch, "ONNX stage digest mismatch: " + path.string());
            }
        }
        try {
            // Execution providers load shared libraries that log through the
            // default logger, which exists only once an Env does.
            (void)environment();
            const bool qnn = target_.runtime_name == "QNNExecutionProvider";
            auto settings = qnn_requested.value();
            if (!qnn) settings.level = GraphOptimizationLevel::ORT_ENABLE_ALL;
            settings.level = optimization_level(environment_value("NVCR_ONNXRUNTIME_GRAPH_OPTIMIZATION"))
                                 .value_or(settings.level);
            const auto level = settings.level;
            const auto make_options = [&](const fs::path* context_output) {
                Ort::SessionOptions options;
                options.SetGraphOptimizationLevel(level);
                if (target_.runtime_name == "CUDAExecutionProvider") {
                    OrtCUDAProviderOptions cuda{};
                    cuda.device_id = device_id_;
                    options.AppendExecutionProvider_CUDA(cuda);
                } else if (qnn) {
                    // Every node must run on the HTP; a silent CPU fallback would
                    // misreport where the codec executes.
                    options.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
                    if (context_output != nullptr) {
                        options.AddConfigEntry("ep.context_enable", "1");
                        options.AddConfigEntry("ep.context_embed_mode", "1");
                        options.AddConfigEntry("ep.context_file_path", context_output->c_str());
                    }
                    options.AppendExecutionProvider(
                        "QNN", std::unordered_map<std::string, std::string>(
                                   settings.options.begin(), settings.options.end()));
                }
                return options;
            };

            std::optional<Ort::Session> session;
            const auto cached = qnn ?
                context_cache_path(path, artifact.component_id, artifact.path, settings) : std::nullopt;
            if (cached && fs::is_regular_file(*cached, error)) {
                try {
                    session.emplace(environment(), cached->c_str(), make_options(nullptr));
                } catch (const Ort::Exception&) {
                    fs::remove(*cached, error);  // stale or damaged; rebuilt below
                }
            }
            if (!session && cached) {
                auto temporary = *cached;
                temporary += "." + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
                try {
                    session.emplace(environment(), path.c_str(), make_options(&temporary));
                    fs::rename(temporary, *cached, error);
                } catch (const Ort::Exception&) {
                    // Caching is optional; the plain load below reports real errors.
                }
                fs::remove(temporary, error);
            }
            if (!session) session.emplace(environment(), path.c_str(), make_options(nullptr));
            const auto precision = declared_precision(descriptor.artifact.precision);
            if (!precision) {
                return session_error(
                    ErrorCode::incompatible_precision,
                    "ONNX stage precision must be fp16 or fp32: " + path.string());
            }
            auto stage = std::make_shared<const OrtStage>(
                std::move(descriptor), owner_id_, std::move(*session));
            if (!stage->float_tensors_are(*precision)) {
                return session_error(
                    ErrorCode::incompatible_precision,
                    std::string("ONNX stage must use ") +
                        (*precision == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ? "fp32" : "fp16") +
                        " floating-point inputs and outputs: " + path.string());
            }
            for (const auto& contract : stage->descriptor().tensors) {
                const auto expected = onnx_type(contract.data_type);
                const auto actual = stage->type_of(
                    contract.name, contract.access != session_api::TensorAccess::read);
                if (!expected || actual != expected) {
                    return session_error(
                        ErrorCode::invalid_argument,
                        "ONNX stage tensor " + contract.name +
                            " is missing or has another type: " + path.string());
                }
            }
            return session_api::ExecutableStage(std::move(stage));
        } catch (const Ort::Exception& exception) {
            return session_error(
                ErrorCode::backend_error,
                "ONNX Runtime could not load " + path.string() + ": " + exception.what());
        } catch (const std::bad_alloc&) {
            return session_error(ErrorCode::resource_exhausted, "unable to load ONNX stage");
        }
    }

    [[nodiscard]] Result<session_api::Completion> submit(
        const session_api::ExecutableStage& stage,
        std::span<const session_api::TensorView> tensors,
        std::span<const session_api::ExecutionDependency> dependencies) override {
        if (const auto exact = std::dynamic_pointer_cast<const ExactStage>(stage)) {
            return submit_exact(*exact, tensors, dependencies);
        }
        if (const auto fx = std::dynamic_pointer_cast<const FxStage>(stage)) {
            return submit_fx(*fx, tensors, dependencies);
        }
        const auto concrete = std::dynamic_pointer_cast<const OrtStage>(stage);
        if (!concrete || concrete->owner_id() != owner_id_) {
            return session_error(
                ErrorCode::invalid_argument, "stage belongs to another provider session");
        }
        for (const auto& dependency : dependencies) {
            if (!dependency.completion || dependency.completion->owner_id() != owner_id_) {
                return session_error(
                    ErrorCode::invalid_argument, "dependency belongs to another provider session");
            }
            auto waited = dependency.completion->wait();
            if (!waited) return waited.error();
        }

        try {
            const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            std::size_t bound = 0;
            const auto bind = [&](const std::vector<std::string>& names, bool writable,
                                  std::vector<Ort::Value>& values) -> Result<void> {
                for (const auto& name : names) {
                    const auto tensor = std::find_if(
                        tensors.begin(), tensors.end(),
                        [&](const session_api::TensorView& view) { return view.name == name; });
                    if (tensor == tensors.end()) {
                        return session_error(
                            ErrorCode::invalid_argument, "missing stage tensor " + name);
                    }
                    const auto expected = concrete->type_of(name, writable);
                    auto checked = validate(*tensor, writable, expected);
                    if (!checked) return checked.error();
                    auto bytes = tensor->storage.buffer->host_bytes().subspan(
                        tensor->storage.offset_bytes, tensor->storage.size_bytes);
                    values.push_back(Ort::Value::CreateTensor(
                        memory, bytes.data(), bytes.size(), tensor->shape.data(),
                        tensor->shape.size(), *expected));
                    ++bound;
                }
                return {};
            };
            std::vector<Ort::Value> inputs;
            std::vector<Ort::Value> outputs;
            auto inputs_bound = bind(concrete->input_names(), false, inputs);
            if (!inputs_bound) return inputs_bound.error();
            auto outputs_bound = bind(concrete->output_names(), true, outputs);
            if (!outputs_bound) return outputs_bound.error();
            if (bound != tensors.size()) {
                return session_error(
                    ErrorCode::invalid_argument, "submission names tensors the stage does not use");
            }

            std::vector<const char*> input_names;
            std::vector<const char*> output_names;
            for (const auto& name : concrete->input_names()) input_names.push_back(name.c_str());
            for (const auto& name : concrete->output_names()) output_names.push_back(name.c_str());
            concrete->session().Run(
                Ort::RunOptions{nullptr}, input_names.data(), inputs.data(), inputs.size(),
                output_names.data(), outputs.data(), outputs.size());
            return session_api::Completion(std::make_shared<OrtCompletion>(owner_id_));
        } catch (const Ort::Exception& exception) {
            return session_error(
                ErrorCode::backend_error,
                concrete->descriptor().stage_id + " failed in ONNX Runtime: " + exception.what());
        } catch (const std::bad_alloc&) {
            return session_error(ErrorCode::resource_exhausted, "unable to submit ONNX stage");
        }
    }

    // Execution is synchronous, so no work is outstanding.
    [[nodiscard]] Result<void> reset() override { return {}; }

private:
    [[nodiscard]] Result<session_api::ExecutableStage> load_fx_stage(session_api::ExecutableStageDescriptor descriptor) {
        if (!supports_numerics_profile(descriptor.numerics_profile)) {
            return session_error(ErrorCode::incompatible_precision,
                                 descriptor.stage_id + " requires " + descriptor.numerics_profile + ", which the " +
                                     std::string(target_.runtime_name) + " target does not implement");
        }
        const auto& artifact = descriptor.artifact;
        auto digest = deterministic::fx::program_digest(artifact.path, artifact.component_id);
        if (!digest) return digest.error();
        std::string expected;
        for (const auto byte : artifact.expected_digest) {
            constexpr char digits[] = "0123456789abcdef";
            expected += digits[static_cast<unsigned>(byte) >> 4U];
            expected += digits[static_cast<unsigned>(byte) & 15U];
        }
        if (digest.value() != expected) {
            return session_error(ErrorCode::digest_mismatch, "fx program digest mismatch for " + descriptor.stage_id);
        }
        auto program =
            deterministic::fx::load_program(artifact.path, artifact.component_id, descriptor.numerics_profile);
        if (!program) return program.error();
        return session_api::ExecutableStage(
            std::make_shared<FxStage>(std::move(descriptor), owner_id_, std::move(program.value())));
    }

    [[nodiscard]] Result<session_api::Completion> submit_fx(
        const FxStage& stage,
        std::span<const session_api::TensorView> tensors,
        std::span<const session_api::ExecutionDependency> dependencies) {
        if (stage.owner_id() != owner_id_) {
            return session_error(ErrorCode::invalid_argument, "stage belongs to another provider session");
        }
        for (const auto& dependency : dependencies) {
            if (!dependency.completion || dependency.completion->owner_id() != owner_id_) {
                return session_error(ErrorCode::invalid_argument, "dependency belongs to another provider session");
            }
            auto waited = dependency.completion->wait();
            if (!waited) return waited.error();
        }
        const auto& program = stage.program();
        // The bound tensors, by name: integers of 32 bits, or bytes where the codec knows that they fit.
        struct View final {
            std::byte* data{};
            session_api::TensorDataType type{};
            std::vector<std::int64_t> shape;
        };
        std::map<std::string, View, std::less<>> views;
        // Calls f with the tensor's elements.
        const auto with_elements = [](const View& view, auto&& f) {
            std::size_t count = 1;
            for (const auto size : view.shape) count *= static_cast<std::size_t>(size);
            const auto span = [&](auto* typed) { return std::span(typed, count); };
            if (view.type == session_api::TensorDataType::int8) return f(span(reinterpret_cast<std::int8_t*>(view.data)));
            if (view.type == session_api::TensorDataType::uint8) return f(span(reinterpret_cast<std::uint8_t*>(view.data)));
            return f(span(reinterpret_cast<std::int32_t*>(view.data)));
        };
        for (const auto& tensor : tensors) {
            const auto& buffer = tensor.storage.buffer;
            const bool bytes_only = tensor.data_type == session_api::TensorDataType::int8 ||
                tensor.data_type == session_api::TensorDataType::uint8;
            if ((tensor.data_type != session_api::TensorDataType::int32 && !bytes_only) || !buffer ||
                buffer->owner_id() != owner_id_ || tensor.shape.size() != 4 ||
                !std::all_of(tensor.shape.begin(), tensor.shape.end(), [](auto size) { return size > 0 && size <= 65535; })) {
                return session_error(ErrorCode::invalid_argument,
                                     "fx tensor " + std::string(tensor.name) + " must be an int32 NCHW buffer of this session");
            }
            auto bytes = buffer->host_bytes();
            std::size_t needed = bytes_only ? 1U : sizeof(std::int32_t);
            for (const auto size : tensor.shape) needed *= static_cast<std::size_t>(size);
            if (tensor.storage.offset_bytes > bytes.size() ||
                tensor.storage.size_bytes > bytes.size() - tensor.storage.offset_bytes || tensor.storage.size_bytes < needed) {
                return session_error(ErrorCode::invalid_argument, "fx tensor " + std::string(tensor.name) + " is out of bounds");
            }
            views[std::string(tensor.name)] = {bytes.data() + tensor.storage.offset_bytes, tensor.data_type, tensor.shape};
        }
        std::vector<deterministic::fx::Tensor> inputs;
        for (const auto id : program.inputs) {
            const auto& name = program.tensor_names[id];
            const auto found = views.find(name);
            if (found == views.end()) return session_error(ErrorCode::invalid_argument, "fx input " + name + " is not bound");
            const auto& shape = found->second.shape;
            inputs.push_back({static_cast<std::int32_t>(shape[1]), static_cast<std::int32_t>(shape[2]),
                              static_cast<std::int32_t>(shape[3]),
                              with_elements(found->second, [](auto from) {
                                  return std::vector<std::int32_t>(from.begin(), from.end());
                              })});
        }
        auto outputs = deterministic::fx::run(program, inputs);
        if (!outputs) return outputs.error();
        for (std::size_t slot = 0; slot < program.outputs.size(); ++slot) {
            const auto& name = program.tensor_names[program.outputs[slot]];
            const auto found = views.find(name);
            const auto& values = outputs.value()[slot].values;
            if (found == views.end() || !with_elements(found->second, [&](auto to) { return to.size() == values.size(); })) {
                return session_error(ErrorCode::invalid_argument, "fx output " + name + " is not bound or misshapen");
            }
            const bool fits = with_elements(found->second, [&](auto to) {
                using Element = typename decltype(to)::element_type;
                std::transform(values.begin(), values.end(), to.begin(), [](std::int32_t v) { return static_cast<Element>(v); });
                return std::equal(values.begin(), values.end(), to.begin(), [](std::int32_t a, Element b) { return a == b; });
            });
            if (!fits) return session_error(ErrorCode::malformed_bitstream, "fx output " + name + " does not fit into bytes");
        }
        return session_api::Completion(std::make_shared<OrtCompletion>(owner_id_));
    }

    [[nodiscard]] Result<session_api::Completion> submit_exact(
        const ExactStage& stage,
        std::span<const session_api::TensorView> tensors,
        std::span<const session_api::ExecutionDependency> dependencies) {
        if (stage.owner_id() != owner_id_) {
            return session_error(ErrorCode::invalid_argument, "stage belongs to another provider session");
        }
        for (const auto& dependency : dependencies) {
            if (!dependency.completion || dependency.completion->owner_id() != owner_id_) {
                return session_error(
                    ErrorCode::invalid_argument, "dependency belongs to another provider session");
            }
            auto waited = dependency.completion->wait();
            if (!waited) return waited.error();
        }
        std::vector<deterministic::HalfTensorView> inputs;
        std::vector<deterministic::HalfTensorView> outputs;
        for (const auto& tensor : tensors) {
            const bool writable = tensor.access != session_api::TensorAccess::read;
            const auto& buffer = tensor.storage.buffer;
            if (tensor.data_type != session_api::TensorDataType::float16 || !buffer ||
                buffer->owner_id() != owner_id_) {
                return session_error(
                    ErrorCode::invalid_argument,
                    "normative tensor " + std::string(tensor.name) + " must be an FP16 buffer of this session");
            }
            auto bytes = buffer->host_bytes();
            if (tensor.storage.offset_bytes > bytes.size() ||
                tensor.storage.size_bytes > bytes.size() - tensor.storage.offset_bytes ||
                tensor.storage.size_bytes % sizeof(std::uint16_t) != 0U ||
                (reinterpret_cast<std::uintptr_t>(bytes.data()) + tensor.storage.offset_bytes) %
                        alignof(std::uint16_t) != 0U) {
                return session_error(
                    ErrorCode::invalid_argument, "normative tensor " + std::string(tensor.name) + " is out of bounds");
            }
            const std::span<std::uint16_t> values(
                reinterpret_cast<std::uint16_t*>(bytes.data() + tensor.storage.offset_bytes),
                tensor.storage.size_bytes / sizeof(std::uint16_t));
            (writable ? outputs : inputs).push_back(
                deterministic::HalfTensorView{tensor.name, tensor.shape, values});
        }
        auto ran = deterministic::run_half_cpu(stage.program(), inputs, outputs);
        if (!ran) return ran.error();
        return session_api::Completion(std::make_shared<OrtCompletion>(owner_id_));
    }

    [[nodiscard]] static std::optional<ONNXTensorElementDataType> declared_precision(
        std::string_view precision) noexcept {
        // An undeclared precision keeps the provider's original fp16-only rule.
        if (precision.empty() || precision == "fp16") return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
        if (precision == "fp32") return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        return std::nullopt;
    }

    [[nodiscard]] Result<void> validate(
        const session_api::TensorView& tensor, bool writable,
        std::optional<ONNXTensorElementDataType> model_type) const {
        const bool access_ok = writable ?
            tensor.access != session_api::TensorAccess::read :
            tensor.access != session_api::TensorAccess::write;
        if (!access_ok || !model_type || onnx_type(tensor.data_type) != model_type) {
            return session_error(
                ErrorCode::invalid_argument,
                "tensor " + std::string(tensor.name) + " has the wrong access or data type");
        }
        const auto& buffer = tensor.storage.buffer;
        if (!buffer || buffer->owner_id() != owner_id_) {
            return session_error(
                ErrorCode::invalid_argument,
                "tensor " + std::string(tensor.name) + " uses another session's buffer");
        }
        std::size_t elements = 1;
        for (const auto dimension : tensor.shape) {
            if (dimension <= 0) {
                return session_error(
                    ErrorCode::invalid_argument,
                    "tensor " + std::string(tensor.name) + " has a non-positive dimension");
            }
            elements *= static_cast<std::size_t>(dimension);
        }
        const auto end = tensor.storage.offset_bytes + tensor.storage.size_bytes;
        if (tensor.storage.size_bytes != elements * element_bytes(tensor.data_type) ||
            end < tensor.storage.offset_bytes || end > buffer->size_bytes()) {
            return session_error(
                ErrorCode::invalid_argument,
                "tensor " + std::string(tensor.name) + " does not fit its buffer slice");
        }
        return {};
    }

    const ExecutionTarget& target_;
    std::int32_t device_id_;
    std::string owner_id_;
};

}  // namespace

void register_providers() {
    std::vector<std::string> available;
    std::string version;
    try {
        available = Ort::GetAvailableProviders();
        version = OrtGetApiBase()->GetVersionString();
    } catch (const Ort::Exception&) {
        return;
    }
    for (const auto& target : execution_targets) {
        if (std::find(available.begin(), available.end(), target.runtime_name) ==
            available.end()) {
            continue;
        }
        runtime::Registry::instance().register_provider({
            ProviderDescriptor{
                ProviderKind::onnx_runtime,
                std::string(target.provider_id),
                version,
                std::string(target.display_name),
            },
            ProviderCapabilities{
                .supports_fp16 = true,
                .supports_int8 = false,
                .supports_dynamic_shapes = target.dynamic_shapes,
                .supports_cuda_graphs = false,
                .target_device = std::string(target.target_device),
            },
            {},
            {},
            [&target](const RuntimeConfiguration& configuration)
                -> Result<std::shared_ptr<session_api::IProviderSession>> {
                try {
                    return std::shared_ptr<session_api::IProviderSession>(
                        std::make_shared<OrtExecutionSession>(
                            target, configuration.provider.device_id));
                } catch (const std::bad_alloc&) {
                    return session_error(
                        ErrorCode::resource_exhausted,
                        "unable to allocate ONNX Runtime provider session");
                }
            },
        });
    }
}

}  // namespace nvcr::provider::onnxruntime
