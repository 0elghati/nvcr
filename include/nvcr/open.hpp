#pragma once

#include "nvcr/common/error.hpp"
#include "nvcr/configuration/configuration.hpp"

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

namespace nvcr {

// What an application chooses to run a codec. Everything else in the runtime
// configuration follows from the codec and the engine bundle.
struct OpenOptions final {
    std::string codec_id{"dcvc-rt"};     // a name that resolve_codec_name knows, or the model ID of a stream to decode
    std::string provider_id;             // empty: the one the engine directory is for
    std::filesystem::path engine_dir;    // empty: NVCR_ENGINE_DIR, then the installed bundle
    std::string engine_profile;          // empty: chosen from the dimensions
    std::string backend{"default"};      // installed engine tree, for a profile
    std::uint32_t width{};
    std::uint32_t height{};
    std::string numerics_profile;        // a decoder passes the stream's; empty: that of the name, then of the bundle
};

// A codec, or for a small device "<codec>-edge": the same codec under nvcr.fx.v2, with model files of its own.
struct CodecName final {
    std::string codec_id;
    std::string numerics_profile;  // empty: the name leaves it open
};
// A name that stands for nothing else comes back as the codec id. Call register_builtin_components first.
[[nodiscard]] CodecName resolve_codec_name(std::string_view name);

// Registers the codecs and providers compiled into the library. Repeated calls
// are harmless.
void register_builtin_components();

// Finds the engine bundle and returns a configuration ready for Runtime::create.
// Its numerics profile is set only where the options, the codec's name or the
// provider leave no choice.
// Installed bundles are looked up under NVCR_ENGINE_ROOT, then
// $XDG_DATA_HOME/nvcr/engines, then ~/.local/share/nvcr/engines.
[[nodiscard]] Result<RuntimeConfiguration> configuration_for(const OpenOptions& options);

}  // namespace nvcr
