#include "nvcr/open.hpp"

#include "../provider/bundle.hpp"

#include "nvcr/dcvcrt/backend.hpp"
#ifdef NVCR_HAS_DCVC_UF
#include "nvcr/dcvcuf/backend.hpp"
#endif
#include "nvcr/mlvc/codec.hpp"
#include "nvcr/numerics/profiles.hpp"
#include "nvcr/runtime/registry.hpp"

#include <algorithm>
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

fs::path engine_profile_dir(
    const fs::path& root, std::string_view backend, std::string_view profile) {
    constexpr std::string_view precision_suffix = "-fp16";
    std::string optimization_point(profile);
    if (optimization_point.ends_with(precision_suffix)) {
        optimization_point.resize(optimization_point.size() - precision_suffix.size());
    }
    const auto installed = root / "profiles" / backend / optimization_point;
    if (provider::has_manifest(installed, provider::tensorrt_manifest)) return installed;

    const auto legacy_installed =
        root / "profiles" / backend / (optimization_point + std::string(precision_suffix));
    if (provider::has_manifest(legacy_installed, provider::tensorrt_manifest)) return legacy_installed;

    const auto build_tree = root / (std::string(backend) + "-" + optimization_point);
    if (provider::has_manifest(build_tree, provider::tensorrt_manifest)) return build_tree;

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

CodecName resolve_codec_name(std::string_view name) {
    constexpr std::string_view edge = "-edge";
    if (name.ends_with(edge)) {
        const auto codec = runtime::Registry::instance().find_codec(name.substr(0, name.size() - edge.size()));
        if (codec && std::ranges::find(codec->capabilities.numerics_profiles, numerics::fx_v2) !=
                         codec->capabilities.numerics_profiles.end()) {
            return {codec->descriptor.id, std::string(numerics::fx_v2)};
        }
    }
    return {codec_of(std::string(name)), {}};
}

Result<RuntimeConfiguration> configuration_for(const OpenOptions& options) {
    const auto [codec_id, named_numerics] = resolve_codec_name(options.codec_id);
    if (!runtime::Registry::instance().find_codec(codec_id)) {
        return open_error(
            ErrorCode::dependency_unavailable,
            "codec " + codec_id +
                " is not registered in this NVCR build; see: nvcr codec list");
    }
    if (!named_numerics.empty() && !options.numerics_profile.empty() && options.numerics_profile != named_numerics) {
        return open_error(
            ErrorCode::invalid_argument,
            options.codec_id + " runs under " + named_numerics + ", not " + options.numerics_profile);
    }
    std::string provider_id = options.provider_id;
    // The models of such a name are programs, which no TensorRT engine has. With an engine it would mean the normal ones.
    const auto program_provider = provider::program_provider();
    if (!named_numerics.empty() && !provider_id.empty() && !provider::runs_programs(provider_id)) {
        return open_error(
            ErrorCode::invalid_argument, options.codec_id + " runs with the provider " + program_provider + ", not " + provider_id);
    }
    const auto& numerics_profile = named_numerics.empty() ? options.numerics_profile : named_numerics;
    const bool edge = numerics_profile == numerics::fx_v2;
#ifdef NVCR_HAS_DCVC_UF
    // Opt-in codec modules own their artifact, provider, and model identities.
    if (codec_id == dcvcuf::codec_descriptor().id) {
        if (edge && provider_id.empty()) provider_id = program_provider;
        const bool programs = provider_id.empty() || provider::runs_programs(provider_id);
        auto configuration = dcvcuf::runtime_configuration(
            options.engine_dir, programs ? default_engine_root() : fs::path{}, numerics_profile);
        if (!configuration) return configuration;
        auto& selected = configuration.value();
        if (!provider_id.empty()) provider::select(selected, provider_id, selected.artifacts.intra_engine_path);
        if (!numerics_profile.empty()) selected.codec.numerics_profile = numerics_profile;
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
    const bool tensorrt = runtime::Registry::instance().find_provider("tensorrt").has_value();
    const bool runs_programs = runtime::Registry::instance().find_provider(program_provider).has_value();
    // MLVC defaults to the validated ONNX Runtime CPU provider.
    if (mlvc && provider_id.empty()) provider_id = "onnxruntime-cpu";
    if (edge && provider_id.empty()) provider_id = program_provider;
    if (engine_dir.empty()) {
        const auto installed = [&](std::string_view name) {
            return engine_profile_dir(
                default_engine_root(), options.backend == "default" ? "dcvcrt" : options.backend, name);
        };
        const auto plans = profile.empty() ? fs::path{} : installed(profile);
        // Programs run at any size: with only them in this build, or only them installed, they are the default.
        const auto programs = installed(edge ? "edge" : "any");
        if (provider_id.empty() && runs_programs &&
            (!tensorrt || (!provider::has_manifest(plans, provider::tensorrt_manifest) &&
                           provider::has_manifest(programs, provider::cuda_manifest)))) {
            provider_id = program_provider;
        }
        engine_dir = provider::runs_programs(provider_id) ? programs : plans;
        if (engine_dir.empty()) {
            return open_error(
                ErrorCode::invalid_argument,
                "no automatic TensorRT engine profile covers " + std::to_string(options.width) +
                    "x" + std::to_string(options.height) +
                    " (the largest is 1920x1080); name an engine profile or an engine directory");
        }
    }
    if (provider_id.empty()) provider_id = provider::bundle_provider(engine_dir);
    if (provider_id.empty()) provider_id = runs_programs && !tensorrt ? program_provider : "tensorrt";
    // Bundles for these two have a manifest; other providers report their own
    // missing stage artifacts.
    RuntimeConfiguration configuration;
    provider::select(configuration, provider_id, engine_dir);
    if (provider::runs_programs(provider_id) && !provider::has_manifest(engine_dir, provider::cuda_manifest)) {
        return open_error(
            ErrorCode::dependency_unavailable,
            "no engine bundle for the " + provider_id + " provider in " + engine_dir.string() + " (" +
                std::string(provider::cuda_manifest) + "); install it: nvcr-artifacts install --provider cuda" +
                (edge ? " --backend dcvcrt-edge" : ""));
    }
    if (provider_id == "tensorrt" && !provider::has_manifest(engine_dir, provider::tensorrt_manifest)) {
        return open_error(
            ErrorCode::dependency_unavailable,
            "no installed TensorRT engine bundle for profile " + profile +
                "; run: nvcr-artifacts install --profile " + profile);
    }
    configuration.artifacts.intra_engine_path = std::move(engine_dir);
    configuration.codec.id = codec_id;
    if (!numerics_profile.empty()) configuration.codec.numerics_profile = numerics_profile;
    if (mlvc) {
        configuration.codec.gop_size = mlvc::use_model_iframe_period;
        // MLVC engine bundles name this model profile (scripts/backends/mlvc/build_tensorrt_bundle.py).
        configuration.artifacts.model_id = "mlvc";
    }
    return configuration;
}

}  // namespace nvcr
