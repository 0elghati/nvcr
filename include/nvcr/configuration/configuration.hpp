#pragma once

#include "nvcr/common/error.hpp"
#include "nvcr/common/versions.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

namespace nvcr {

enum class LogLevel : std::uint8_t {
    trace,
    debug,
    info,
    warning,
    error,
    off,
};

enum class TensorRTExecutionMode : std::uint8_t {
    automatic,
    low_memory,
    performance,
};

struct RuntimeOptions final {
    std::size_t memory_pool_bytes{256U * 1024U * 1024U};
    std::size_t max_packet_bytes{64U * 1024U * 1024U};
    LogLevel log_level{LogLevel::info};
};

struct CodecConfiguration final {
    std::string id{"dcvc-rt"};
    std::uint32_t intra_qp{32};
    std::uint32_t gop_size{32};
    bool verify_encoder_reconstruction{false};
    // Empty: native provider arithmetic. Otherwise an NVCR exact numerics
    // profile (for example "nvcr.intconv.v1") for the codec's normative
    // stages; the stream then decodes identically on every provider and
    // target that implements the profile (issue #216).
    std::string numerics_profile;
    // How many states from before its last units an encoder keeps, for Runtime::recover. Its units then have numbers, and
    // say how many states these are: a decoder needs as many for a recording of all that was sent, and none for a live
    // stream. Needs the exact numerics profile nvcr.fx.v1. At 1280x720 a state takes 15 to 30 MB of the provider's memory.
    static constexpr std::uint32_t maximum_kept_states = 64;
    std::uint32_t kept_states{0};
};

struct ProviderConfiguration final {
    std::string id{"tensorrt"};
    std::int32_t device_id{0};
    std::size_t device_arena_bytes{512U * 1024U * 1024U};
    TensorRTExecutionMode tensorrt_execution_mode{TensorRTExecutionMode::automatic};
    bool enable_profiling{false};
};

struct ArtifactSelection final {
    std::filesystem::path intra_engine_path;
    std::filesystem::path predicted_engine_path;
    std::filesystem::path entropy_model_path;
    // Portable programs of the normative stages (with codec.numerics_profile).
    // Empty: <intra_engine_path>/normative, where artifact bundles carry them.
    std::filesystem::path normative_program_path;
    std::string model_id{"dcvcrt-cvpr2025"};
    CodecApiVersion codec_api_version{1};
    ProviderApiVersion provider_api_version{1};
    ModelSetVersion model_set_version{1, 0};
    ManifestSchemaVersion manifest_schema_version{2, 0};
};

struct StreamPolicy final {
    std::string bitstream_model_id{"dcvcrt"};
    StreamFormatVersion stream_format_version{1, 0};
    PayloadSyntaxVersion payload_syntax_version{1};
    bool allow_legacy_access_units{true};
};

struct RuntimeConfiguration final {
    // 1.0.x fields retain their original order for aggregate initialization.
    std::filesystem::path intra_engine_path;
    std::filesystem::path predicted_engine_path;
    std::filesystem::path entropy_model_path;
    std::string model_id{"dcvcrt-cvpr2025"};
    std::string bitstream_model_id{"dcvcrt"};
    std::string provider_id{"tensorrt"};
    CodecApiVersion codec_api_version{1};
    ProviderApiVersion provider_api_version{1};
    StreamFormatVersion stream_format_version{1, 0};
    PayloadSyntaxVersion payload_syntax_version{1};
    ModelSetVersion model_set_version{1, 0};
    ManifestSchemaVersion manifest_schema_version{2, 0};
    std::int32_t device_id{0};
    std::uint32_t intra_qp{32};
    std::uint32_t gop_size{32};
    std::size_t memory_pool_bytes{256U * 1024U * 1024U};
    std::size_t device_arena_bytes{512U * 1024U * 1024U};
    std::size_t max_packet_bytes{64U * 1024U * 1024U};
    LogLevel log_level{LogLevel::info};
    TensorRTExecutionMode tensorrt_execution_mode{TensorRTExecutionMode::automatic};
    bool allow_legacy_access_units{true};
    bool verify_encoder_reconstruction{false};
    bool enable_profiling{false};

    // Scoped v2 ownership groups. Internal code uses these after reconciliation.
    RuntimeOptions runtime;
    CodecConfiguration codec;
    ProviderConfiguration provider;
    ArtifactSelection artifacts;
    StreamPolicy stream;

    void reconcile_legacy_fields();
};

class ConfigurationLoader final {
public:
    [[nodiscard]] static Result<RuntimeConfiguration> from_file(
        const std::filesystem::path& path);
    [[nodiscard]] static Result<void> validate(const RuntimeConfiguration& configuration);
};

[[nodiscard]] std::string_view to_string(LogLevel level) noexcept;
[[nodiscard]] std::string_view to_string(TensorRTExecutionMode mode) noexcept;

}  // namespace nvcr
