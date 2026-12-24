#pragma once

#include "nvcr/common/error.hpp"
#include "nvcr/configuration/configuration.hpp"

#include <cstdint>
#include <filesystem>
#include <string>

namespace nvcr {

// What an application chooses to run a codec. Everything else in the runtime
// configuration follows from the codec and the engine bundle.
struct OpenOptions final {
    std::string codec_id{"dcvc-rt"};     // or the model ID of a stream to decode
    std::string provider_id;             // empty: the one the engine directory is for
    std::filesystem::path engine_dir;    // empty: NVCR_ENGINE_DIR, then the installed bundle
    std::string engine_profile;          // empty: chosen from the dimensions
    std::string backend{"default"};      // installed engine tree, for a profile
    std::uint32_t width{};
    std::uint32_t height{};
};

// Registers the codecs and providers compiled into the library. Repeated calls
// are harmless.
void register_builtin_components();

// Finds the engine bundle and returns a configuration ready for Runtime::create.
// Its numerics profile is set only where the provider has no choice.
// Installed bundles are looked up under NVCR_ENGINE_ROOT, then
// $XDG_DATA_HOME/nvcr/engines, then ~/.local/share/nvcr/engines.
[[nodiscard]] Result<RuntimeConfiguration> configuration_for(const OpenOptions& options);

}  // namespace nvcr
