#include "nvcr/open.hpp"

#include "nvcr/dcvcrt/backend.hpp"
#ifdef NVCR_HAS_DCVC_UF
#include "nvcr/dcvcuf/backend.hpp"
#endif
#include "nvcr/mlvc/codec.hpp"
#include "nvcr/runtime/registry.hpp"

#include <cstdlib>
#include <string_view>
#include <system_error>

namespace nvcr {
namespace {

namespace fs = std::filesystem;

Error open_error(ErrorCode code, std::string message) {
    return Error(code, std::move(message), "open");
}

fs::path default_engine_root() {
    if (const char* engine_root = std::getenv("NVCR_ENGINE_ROOT")) {
        if (*engine_root != '\0') return fs::path(engine_root);
    }
    if (const char* xdg_data_home = std::getenv("XDG_DATA_HOME")) {
        if (*xdg_data_home != '\0') return fs::path(xdg_data_home) / "nvcr" / "engines";
    }
    if (const char* home = std::getenv("HOME")) {
        if (*home != '\0') return fs::path(home) / ".local" / "share" / "nvcr" / "engines";
    }
    return fs::path("engines");
}

std::string engine_profile_for_dimensions(std::uint32_t width, std::uint32_t height) {
    if (width == 640U && height == 360U) return "360p";
    if (width == 960U && height == 540U) return "540p";
    if (width <= 176U && height <= 144U) return "qcif";
    if (width <= 352U && height <= 288U) return "cif";
    if (width <= 1280U && height <= 720U) return "720p";
    if (width <= 1920U && height <= 1080U) return "1080p";
    return {};
}

bool engine_bundle_exists(const fs::path& path) {
    std::error_code error;
    return fs::is_regular_file(path / "engine_manifest.json", error);
}

fs::path engine_profile_dir(
    const fs::path& root, std::string_view backend, std::string_view profile) {
    constexpr std::string_view precision_suffix = "-fp16";
    std::string optimization_point(profile);
    if (optimization_point.ends_with(precision_suffix)) {
        optimization_point.resize(optimization_point.size() - precision_suffix.size());
    }
    const auto installed = root / "profiles" / backend / optimization_point;
    if (engine_bundle_exists(installed)) return installed;

    const auto legacy_installed =
        root / "profiles" / backend / (optimization_point + std::string(precision_suffix));
    if (engine_bundle_exists(legacy_installed)) return legacy_installed;

    const auto build_tree = root / (std::string(backend) + "-" + optimization_point);
    if (engine_bundle_exists(build_tree)) return build_tree;

    return installed;
}

fs::path environment_engine_dir() {
    const char* engine_dir = std::getenv("NVCR_ENGINE_DIR");
    return engine_dir == nullptr ? fs::path{} : fs::path(engine_dir);
}

// The codec whose streams carry this model ID; otherwise the ID itself.
std::string codec_of(const std::string& id) {
    const RuntimeConfiguration defaults;
    if (id == defaults.stream.bitstream_model_id) return defaults.codec.id;
#ifdef NVCR_HAS_DCVC_UF
    if (id == dcvcuf::model_id) return dcvcuf::codec_descriptor().id;
#endif
    if (mlvc::owns_model_id(id)) return mlvc::codec_descriptor().id;
    return id;
}

}  // namespace

void register_builtin_components() {
    dcvcrt::register_codec();
    mlvc::register_codec();
    dcvcrt::register_execution_providers();
#ifdef NVCR_HAS_DCVC_UF
    dcvcuf::register_codec();
    dcvcuf::register_execution_provider();
#endif
}

Result<RuntimeConfiguration> configuration_for(const OpenOptions& options) {
    const auto codec_id = codec_of(options.codec_id);
    if (!runtime::Registry::instance().find_codec(codec_id)) {
        return open_error(
            ErrorCode::dependency_unavailable,
            "codec " + codec_id +
                " is not registered in this NVCR build; see: nvcr codec list");
    }
#ifdef NVCR_HAS_DCVC_UF
    // Opt-in codec modules own their artifact, provider, and model identities.
    if (codec_id == dcvcuf::codec_descriptor().id) {
        auto configuration = dcvcuf::runtime_configuration(options.engine_dir);
        if (configuration && !options.provider_id.empty()) {
            configuration.value().provider.id = options.provider_id;
        }
        return configuration;
    }
#endif

    // MLVC bundles hold every canvas size; there is no installed profile tree.
    const bool mlvc = codec_id == mlvc::codec_descriptor().id;
    auto engine_dir = options.engine_dir.empty() ? environment_engine_dir() : options.engine_dir;
    if (mlvc && engine_dir.empty()) {
        return open_error(
            ErrorCode::invalid_argument,
            "MLVC needs an engine directory: an MLVC ONNX bundle (bundle_manifest.json)");
    }
    const std::string profile = options.engine_profile.empty()
        ? engine_profile_for_dimensions(options.width, options.height)
        : options.engine_profile;
    if (engine_dir.empty()) {
        if (profile.empty()) {
            return open_error(
                ErrorCode::invalid_argument,
                "no automatic TensorRT engine profile covers " + std::to_string(options.width) +
                    "x" + std::to_string(options.height) +
                    " (the largest is 1920x1080); name an engine profile or an engine directory");
        }
        engine_dir = engine_profile_dir(
            default_engine_root(), options.backend == "default" ? "dcvcrt" : options.backend, profile);
    }
    // MLVC defaults to the validated ONNX Runtime CPU provider. Only TensorRT
    // bundles carry engine_manifest.json; other providers report their own
    // missing stage artifacts.
    RuntimeConfiguration configuration;
    if (mlvc) configuration.provider.id = "onnxruntime-cpu";
    if (!options.provider_id.empty()) configuration.provider.id = options.provider_id;
    if (configuration.provider.id == "tensorrt" && !engine_bundle_exists(engine_dir)) {
        return open_error(
            ErrorCode::dependency_unavailable,
            "no installed TensorRT engine bundle for profile " + profile +
                "; run: nvcr-artifacts install --profile " + profile);
    }
    configuration.artifacts.intra_engine_path = std::move(engine_dir);
    configuration.codec.id = codec_id;
    if (mlvc) {
        configuration.codec.gop_size = mlvc::use_model_iframe_period;
        // MLVC engine bundles name this model profile (scripts/backends/mlvc/build_tensorrt_bundle.py).
        configuration.artifacts.model_id = "mlvc";
    }
    return configuration;
}

}  // namespace nvcr
