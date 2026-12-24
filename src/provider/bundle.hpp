#pragma once

// Which provider runs a directory of model files, by the manifest in it.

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

// The cuda provider has one numerics profile, which callers need not name; others start with the codec's default.
inline void select(RuntimeConfiguration& configuration, const std::string& provider_id) {
    configuration.provider.id = provider_id;
    configuration.codec.numerics_profile = provider_id == "cuda" ? numerics::fx_v1 : std::string_view{};
}

}  // namespace nvcr::provider
