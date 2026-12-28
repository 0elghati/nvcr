#pragma once

#include "nvcr/codec/descriptor.hpp"
#include "nvcr/configuration/configuration.hpp"

#include <filesystem>
#include <string_view>

namespace nvcr::dcvcuf {

// The model ID in this codec's access units.
inline constexpr std::string_view model_id = "dcvcuf-cvpr2026-hts";

[[nodiscard]] codec::CodecDescriptor codec_descriptor();
void register_codec();
void register_execution_provider();

// Selects this codec, its provider, and its model identity for a directory of
// TensorRT plans or programs, by its manifest, or for a converted weight bundle.
// An empty path falls back to NVCR_DCVCUF_BUNDLE, then to the programs installed
// under engine_root, if given, those for nvcr.fx.v2 if that is the numerics profile;
// another directory selects the default bundle file inside it. Callers apply generic
// options (numerics, device, QP, GOP, logging) afterwards.
[[nodiscard]] Result<RuntimeConfiguration> runtime_configuration(
    std::filesystem::path bundle, const std::filesystem::path& engine_root = {},
    std::string_view numerics_profile = {});

}  // namespace nvcr::dcvcuf
