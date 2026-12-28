#include "nvcr/dcvcrt/tensorrt_backend.hpp"
#include "nvcr/provider/experimental/session.hpp"
#include "nvcr/runtime/registry.hpp"

#include "../../../provider/tensorrt/session.hpp"
#include "../cuda/backend.hpp"
#include "engine_specs.hpp"
#include <NvInfer.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace nvcr::dcvcrt {
namespace {

constexpr std::string_view subsystem = "dcvcrt.tensorrt";

namespace session_api = provider::experimental;

using tensorrt::read_json_string;
using tensorrt::read_text_file;
using tensorrt::TensorRTExecutionSession;
using tensorrt::TensorRTStageSpec;
using tensorrt::TensorRTTensorSpec;
using tensorrt::valid_sha256;

Error backend_error(std::string message) {
    return Error(ErrorCode::backend_error, std::move(message), std::string(subsystem));
}

nvinfer1::Dims warmup_shape(
    std::string_view filename, std::string_view name, nvinfer1::Dims shape) {
    const auto select_dynamic_dimension = [&shape](std::int32_t index, std::int64_t value) {
        if (shape.d[index] == -1) shape.d[index] = value;
    };
    if (name == "frame" || name == "reference_frame") {
        select_dynamic_dimension(2, filename.starts_with("p_") ? 192 : 144);
        select_dynamic_dimension(3, filename.starts_with("p_") ? 192 : 176);
    } else if (name == "reference_feature" || name == "temporal_context") {
        select_dynamic_dimension(2, 24);
        select_dynamic_dimension(3, 24);
    } else if (name == "y_padded" || name == "y_hat") {
        select_dynamic_dimension(2, 12);
        select_dynamic_dimension(3, 12);
    } else if (name == "z_hat") {
        select_dynamic_dimension(2, 3);
        select_dynamic_dimension(3, 3);
    } else if (name == "context") {
        select_dynamic_dimension(
            2, filename == "p_spatial_prior.plan" ? 12 :
                (filename.starts_with("p_") ? 24 : 9));
        select_dynamic_dimension(
            3, filename == "p_spatial_prior.plan" ? 12 :
                (filename.starts_with("p_") ? 24 : 11));
    }
    return shape;
}

// DCVC-RT's runtime bundle: exactly these files, plus the plans only nvcr.fx.v1
// uses when the bundle carries them, all digest-verified by the session.
constexpr std::array<std::string_view, 20> dcvcrt_bundle_files{
    "i_analysis.plan", "i_hyper_analysis.plan", "i_hyper_synthesis.plan",
    "i_spatial_prior_1.plan", "i_spatial_prior_2.plan", "i_spatial_prior_3.plan",
    "i_synthesis.plan", "p_reference_frame.plan", "p_reference_feature.plan",
    "p_analysis.plan", "p_hyper_analysis.plan", "p_prior.plan",
    "p_spatial_prior.plan", "p_synthesis.plan", "i_entropy.bin", "i_quant.bin",
    "i_frame_manifest.json", "p_entropy.bin", "p_quant.bin", "p_frame_manifest.json",
};

Result<void> validate_dcvcrt_bundle(const TensorRTExecutionSession& session) {
    const auto& files = session.bundle_files();
    const auto fx_files = std::ranges::count_if(files, [](const auto& entry) {
        return entry.first.ends_with(".fx.plan") || entry.first.ends_with(".fx.plan.json") ||
               entry.first == "p_encode.plan" || entry.first == "p_display.plan" ||
               entry.first == fp16_pack;
    });
    if (files.size() - static_cast<std::size_t>(fx_files) != dcvcrt_bundle_files.size()) {
        return backend_error("engine.sha256 does not describe the exact runtime bundle");
    }
    for (const auto required : dcvcrt_bundle_files) {
        if (!files.contains(std::string(required))) {
            return backend_error("engine.sha256 is missing " + std::string(required));
        }
    }
    auto text = read_text_file(session.bundle_root() / "engine_manifest.json");
    if (!text) return text.error();
    auto i_manifest = read_json_string(text.value(), "i_model_manifest_sha256");
    if (!i_manifest) return i_manifest.error();
    auto p_manifest = read_json_string(text.value(), "p_model_manifest_sha256");
    if (!p_manifest) return p_manifest.error();
    if (!valid_sha256(i_manifest.value()) || !valid_sha256(p_manifest.value()) ||
        files.at("i_frame_manifest.json") != i_manifest.value() ||
        files.at("p_frame_manifest.json") != p_manifest.value()) {
        return backend_error("engine bundle does not match its model manifest identities");
    }
    return {};
}

// Loads DCVC-RT's plans in bundle order with its warm-up shapes, except those that `programs`
// replace, then finalizes the session.
Result<void> load_dcvcrt_stages(
    TensorRTExecutionSession& session, std::span<const session_api::ExecutableStage> programs) {
    for (const auto& engine : engine_specs) {
        if (std::ranges::any_of(programs, [&](const auto& stage) {
                return stage->descriptor().stage_id == engine.filename;
            })) {
            continue;
        }
        TensorRTStageSpec specification;
        specification.filename = std::string(engine.filename);
        specification.tensors.reserve(engine.tensors.size());
        for (const auto& tensor : engine.tensors) {
            nvinfer1::Dims shape{};
            shape.nbDims = 4;
            for (std::int32_t axis = 0; axis < 4; ++axis) {
                shape.d[axis] = tensor.dimensions[static_cast<std::size_t>(axis)];
            }
            const auto warmup = warmup_shape(engine.filename, tensor.name, shape);
            TensorRTTensorSpec spec{std::string(tensor.name), tensor.mode, tensor.dimensions, {}};
            for (std::size_t axis = 0; axis < 4U; ++axis) {
                spec.warmup_dimensions[axis] = warmup.d[static_cast<std::int32_t>(axis)];
            }
            specification.tensors.push_back(std::move(spec));
        }
        auto loaded = session.load_stage(std::move(specification), "dcvcrt");
        if (!loaded) return loaded.error();
    }
    return session.finalize_stages();
}

// The networks of the session's bundle: programs where it has them, plans for the others.
Result<NativeStages> load_native_stages(
    std::shared_ptr<TensorRTExecutionSession> session, const RuntimeConfiguration& configuration) {
    if (!session) {
        session = std::make_shared<TensorRTExecutionSession>();
        auto ready = session->initialize(configuration);
        if (!ready) return ready.error();
    }
    std::vector<session_api::ExecutableStage> stages;
    if (session->loaded_stages().empty()) {
        auto valid = validate_dcvcrt_bundle(*session);
        if (!valid) return valid.error();
        if (session->bundle_files().contains(std::string(fp16_pack)) && session->runs_fp16_packs()) {
            auto programs = session->load_fp16_pack(std::string(fp16_pack));
            if (!programs) return programs.error();
            stages = std::move(programs.value());
        }
        auto plans_loaded = load_dcvcrt_stages(*session, stages);
        if (!plans_loaded) return plans_loaded.error();
        if (configuration.runtime.log_level <= LogLevel::info) {
            std::clog << "[nvcr.dcvcrt] [info] TensorRT mode: " << session->execution_mode() << '\n';
        }
    }
    for (auto& stage : session->loaded_stages()) stages.push_back(std::move(stage));
    return NativeStages{std::move(session), std::move(stages)};
}

Result<std::unique_ptr<CodecBackend>> make_backend(std::shared_ptr<TensorRTExecutionSession> session) {
    try {
        return make_device_backend([session = std::move(session)](const RuntimeConfiguration& configuration) {
            return load_native_stages(session, configuration);
        });
    } catch (const std::bad_alloc&) {
        return Error(
            ErrorCode::resource_exhausted,
            "unable to allocate TensorRT backend",
            std::string(subsystem));
    }
}

}  // namespace

Result<std::unique_ptr<CodecBackend>> make_tensorrt_backend() { return make_backend({}); }

Result<std::unique_ptr<CodecBackend>> make_tensorrt_backend(
    std::shared_ptr<provider::experimental::IProviderSession> provider_session) {
    auto session = std::dynamic_pointer_cast<TensorRTExecutionSession>(provider_session);
    if (!session) {
        return Error(
            ErrorCode::incompatible_target,
            "DCVC-RT requires a TensorRT provider session",
            std::string(subsystem));
    }
    return make_backend(std::move(session));
}

provider::ProviderDescriptor tensorrt_provider_descriptor() {
    return tensorrt::provider_descriptor();
}

void register_tensorrt_provider() {
    runtime::Registry::instance().register_provider({
        tensorrt_provider_descriptor(),
        provider::ProviderCapabilities{
            .supports_fp16 = true,
            .supports_int8 = true,
            .supports_dynamic_shapes = true,
            .supports_cuda_graphs = true,
            .target_device = "cuda",
        },
        {},
        [](const RuntimeConfiguration&) -> Result<codec::Components> {
            auto backend = make_tensorrt_backend();
            if (!backend) return backend.error();
            return codec::Components{std::move(backend.value())};
        },
        tensorrt::make_provider_session,
    });
}

}  // namespace nvcr::dcvcrt
