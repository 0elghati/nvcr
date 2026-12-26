#pragma once

// Which provider runs a directory of model files, by the manifest in it.

#include "../common/json.hpp"
#include "nvcr/configuration/configuration.hpp"
#include "nvcr/numerics/profiles.hpp"
#include "nvcr/runtime/registry.hpp"

#include <filesystem>
#include <string>
#include <string_view>
#include <system_error>

namespace nvcr::provider {

inline constexpr std::string_view tensorrt_manifest = "engine_manifest.json";  // plans for one GPU and picture size
inline constexpr std::string_view cuda_manifest = "cuda_manifest.json";        // programs for any (docs/spec/cuda-bundle.md)

[[nodiscard]] inline bool has_manifest(const std::filesystem::path& directory, std::string_view manifest) {
    std::error_code error;
    return !directory.empty() && std::filesystem::is_regular_file(directory / manifest, error);
}

// "tensorrt", "cuda", or empty for other directories. One that has both goes to TensorRT if this build has that.
[[nodiscard]] inline std::string bundle_provider(const std::filesystem::path& directory) {
    const bool programs = has_manifest(directory, cuda_manifest);
    if (has_manifest(directory, tensorrt_manifest) &&
        (!programs || runtime::Registry::instance().find_provider("tensorrt"))) {
        return "tensorrt";
    }
    return programs ? "cuda" : "";
}

// A bundle for the cuda provider names the numerics of its programs, so callers need not; other providers start with the
// codec's default.
inline void select(RuntimeConfiguration& configuration, const std::string& provider_id,
                   const std::filesystem::path& directory) {
    configuration.provider.id = provider_id;
    configuration.codec.numerics_profile.clear();
    if (provider_id != "cuda") return;
    const auto manifest = detail::json::parse_file(directory / cuda_manifest, "provider");
    const auto* named = manifest ? manifest.value().find("numerics_profile") : nullptr;
    // The provider refuses a manifest that names none.
    configuration.codec.numerics_profile = named != nullptr ? std::string_view(named->string_value) : numerics::fx_v1;
}

}  // namespace nvcr::provider
