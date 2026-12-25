#include "nvcr/configuration/configuration.hpp"

#include <algorithm>
#include <charconv>
#include <cctype>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>

namespace nvcr {
namespace {

std::string trim(std::string value) {
    const auto is_space = [](unsigned char ch) { return std::isspace(ch) != 0; };
    value.erase(value.begin(), std::find_if_not(value.begin(), value.end(), is_space));
    value.erase(std::find_if_not(value.rbegin(), value.rend(), is_space).base(), value.end());
    return value;
}

template <typename T>
Result<T> parse_integer(std::string_view value, std::string_view key) {
    T output{};
    const auto result = std::from_chars(value.data(), value.data() + value.size(), output);
    if (result.ec != std::errc{} || result.ptr != value.data() + value.size()) {
        return Error(
            ErrorCode::invalid_argument,
            "invalid integer for key '" + std::string(key) + "'",
            "configuration");
    }
    return output;
}

Result<bool> parse_bool(std::string_view value, std::string_view key) {
    if (value == "true" || value == "1") {
        return true;
    }
    if (value == "false" || value == "0") {
        return false;
    }
    return Error(
        ErrorCode::invalid_argument,
        "invalid boolean for key '" + std::string(key) + "'",
        "configuration");
}

Result<LogLevel> parse_log_level(std::string_view value) {
    if (value == "trace") return LogLevel::trace;
    if (value == "debug") return LogLevel::debug;
    if (value == "info") return LogLevel::info;
    if (value == "warning" || value == "warn") return LogLevel::warning;
    if (value == "error") return LogLevel::error;
    if (value == "off") return LogLevel::off;
    return Error(ErrorCode::invalid_argument, "invalid log_level", "configuration");
}

Result<TensorRTExecutionMode> parse_execution_mode(std::string_view value) {
    if (value == "automatic" || value == "auto") {
        return TensorRTExecutionMode::automatic;
    }
    if (value == "low-memory" || value == "low_memory") {
        return TensorRTExecutionMode::low_memory;
    }
    if (value == "performance") return TensorRTExecutionMode::performance;
    return Error(ErrorCode::invalid_argument, "invalid tensorrt_execution_mode", "configuration");
}

bool valid_identifier(std::string_view value) {
    return !value.empty() && value.size() <= 128U &&
        std::ranges::all_of(value, [](unsigned char character) {
            return std::isalnum(character) != 0 || character == '.' ||
                character == '_' || character == '-';
        });
}

Result<void> apply_setting(
    RuntimeConfiguration& configuration,
    std::string_view key,
    std::string_view value) {
    if (key == "intra_engine_path") {
        configuration.artifacts.intra_engine_path = value;
    } else if (key == "predicted_engine_path") {
        configuration.artifacts.predicted_engine_path = value;
    } else if (key == "entropy_model_path") {
        configuration.artifacts.entropy_model_path = value;
    } else if (key == "normative_program_path") {
        configuration.artifacts.normative_program_path = value;
    } else if (key == "numerics_profile") {
        configuration.codec.numerics_profile = value;
    } else if (key == "codec_id") {
        configuration.codec.id = value;
    } else if (key == "model_id") {
        configuration.artifacts.model_id = value;
    } else if (key == "bitstream_model_id") {
        configuration.stream.bitstream_model_id = value;
    } else if (key == "provider_id") {
        configuration.provider.id = value;
    } else if (key == "device_id") {
        auto parsed = parse_integer<std::int32_t>(value, key);
        if (!parsed) return parsed.error();
        configuration.provider.device_id = parsed.value();
    } else if (key == "intra_qp") {
        auto parsed = parse_integer<std::uint32_t>(value, key);
        if (!parsed) return parsed.error();
        configuration.codec.intra_qp = parsed.value();
    } else if (key == "gop_size") {
        auto parsed = parse_integer<std::uint32_t>(value, key);
        if (!parsed) return parsed.error();
        configuration.codec.gop_size = parsed.value();
    } else if (key == "kept_states") {
        auto parsed = parse_integer<std::uint32_t>(value, key);
        if (!parsed) return parsed.error();
        configuration.codec.kept_states = parsed.value();
    } else if (key == "memory_pool_bytes") {
        auto parsed = parse_integer<std::size_t>(value, key);
        if (!parsed) return parsed.error();
        configuration.runtime.memory_pool_bytes = parsed.value();
    } else if (key == "device_arena_bytes") {
        auto parsed = parse_integer<std::size_t>(value, key);
        if (!parsed) return parsed.error();
        configuration.provider.device_arena_bytes = parsed.value();
    } else if (key == "max_packet_bytes") {
        auto parsed = parse_integer<std::size_t>(value, key);
        if (!parsed) return parsed.error();
        configuration.runtime.max_packet_bytes = parsed.value();
    } else if (key == "enable_profiling") {
        auto parsed = parse_bool(value, key);
        if (!parsed) return parsed.error();
        configuration.provider.enable_profiling = parsed.value();
    } else if (key == "allow_legacy_access_units") {
        auto parsed = parse_bool(value, key);
        if (!parsed) return parsed.error();
        configuration.stream.allow_legacy_access_units = parsed.value();
    } else if (key == "verify_encoder_reconstruction") {
        auto parsed = parse_bool(value, key);
        if (!parsed) return parsed.error();
        configuration.codec.verify_encoder_reconstruction = parsed.value();
    } else if (key == "tensorrt_execution_mode") {
        auto parsed = parse_execution_mode(value);
        if (!parsed) return parsed.error();
        configuration.provider.tensorrt_execution_mode = parsed.value();
    } else if (key == "log_level") {
        auto parsed = parse_log_level(value);
        if (!parsed) return parsed.error();
        configuration.runtime.log_level = parsed.value();
    } else {
        return Error(
            ErrorCode::invalid_argument,
            "unknown setting '" + std::string(key) + "'",
            "configuration");
    }
    return {};
}

}  // namespace
void RuntimeConfiguration::reconcile_legacy_fields() {
    const RuntimeConfiguration defaults;
    const auto reconcile = []<typename T>(T& scoped, T& legacy, const T& default_value) {
        if (scoped == default_value && legacy != default_value) scoped = legacy;
        legacy = scoped;
    };

    reconcile(artifacts.intra_engine_path, intra_engine_path,
              defaults.artifacts.intra_engine_path);
    reconcile(artifacts.predicted_engine_path, predicted_engine_path,
              defaults.artifacts.predicted_engine_path);
    reconcile(artifacts.entropy_model_path, entropy_model_path,
              defaults.artifacts.entropy_model_path);
    reconcile(artifacts.model_id, model_id, defaults.artifacts.model_id);
    reconcile(stream.bitstream_model_id, bitstream_model_id,
              defaults.stream.bitstream_model_id);
    reconcile(provider.id, provider_id, defaults.provider.id);
    reconcile(provider.device_id, device_id, defaults.provider.device_id);
    reconcile(codec.intra_qp, intra_qp, defaults.codec.intra_qp);
    reconcile(codec.gop_size, gop_size, defaults.codec.gop_size);
    reconcile(runtime.memory_pool_bytes, memory_pool_bytes,
              defaults.runtime.memory_pool_bytes);
    reconcile(provider.device_arena_bytes, device_arena_bytes,
              defaults.provider.device_arena_bytes);
    reconcile(runtime.max_packet_bytes, max_packet_bytes,
              defaults.runtime.max_packet_bytes);
    reconcile(runtime.log_level, log_level, defaults.runtime.log_level);
    reconcile(provider.tensorrt_execution_mode, tensorrt_execution_mode,
              defaults.provider.tensorrt_execution_mode);
    reconcile(stream.allow_legacy_access_units, allow_legacy_access_units,
              defaults.stream.allow_legacy_access_units);
    reconcile(codec.verify_encoder_reconstruction, verify_encoder_reconstruction,
              defaults.codec.verify_encoder_reconstruction);
    reconcile(provider.enable_profiling, enable_profiling,
              defaults.provider.enable_profiling);

    if (artifacts.codec_api_version.major == defaults.artifacts.codec_api_version.major &&
        codec_api_version.major != defaults.codec_api_version.major) {
        artifacts.codec_api_version = codec_api_version;
    }
    codec_api_version = artifacts.codec_api_version;
    if (artifacts.provider_api_version.major == defaults.artifacts.provider_api_version.major &&
        provider_api_version.major != defaults.provider_api_version.major) {
        artifacts.provider_api_version = provider_api_version;
    }
    provider_api_version = artifacts.provider_api_version;
    if (stream.stream_format_version.major == defaults.stream.stream_format_version.major &&
        stream.stream_format_version.minor == defaults.stream.stream_format_version.minor &&
        (stream_format_version.major != defaults.stream_format_version.major ||
         stream_format_version.minor != defaults.stream_format_version.minor)) {
        stream.stream_format_version = stream_format_version;
    }
    stream_format_version = stream.stream_format_version;
    if (stream.payload_syntax_version.major == defaults.stream.payload_syntax_version.major &&
        payload_syntax_version.major != defaults.payload_syntax_version.major) {
        stream.payload_syntax_version = payload_syntax_version;
    }
    payload_syntax_version = stream.payload_syntax_version;
    if (artifacts.model_set_version.major == defaults.artifacts.model_set_version.major &&
        artifacts.model_set_version.minor == defaults.artifacts.model_set_version.minor &&
        (model_set_version.major != defaults.model_set_version.major ||
         model_set_version.minor != defaults.model_set_version.minor)) {
        artifacts.model_set_version = model_set_version;
    }
    model_set_version = artifacts.model_set_version;
    if (artifacts.manifest_schema_version.major == defaults.artifacts.manifest_schema_version.major &&
        artifacts.manifest_schema_version.minor == defaults.artifacts.manifest_schema_version.minor &&
        (manifest_schema_version.major != defaults.manifest_schema_version.major ||
         manifest_schema_version.minor != defaults.manifest_schema_version.minor)) {
        artifacts.manifest_schema_version = manifest_schema_version;
    }
    manifest_schema_version = artifacts.manifest_schema_version;
}


Result<RuntimeConfiguration> ConfigurationLoader::from_file(
    const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input) {
        return Error(
            ErrorCode::io_error,
            "cannot open configuration file: " + path.string(),
            "configuration");
    }

    RuntimeConfiguration configuration;
    std::string line;
    std::size_t line_number = 0;
    while (std::getline(input, line)) {
        ++line_number;
        line = trim(std::move(line));
        if (line.empty() || line.front() == '#') {
            continue;
        }
        const auto separator = line.find('=');
        if (separator == std::string::npos) {
            return Error(
                ErrorCode::invalid_argument,
                "expected key=value at line " + std::to_string(line_number),
                "configuration");
        }
        const auto key = trim(line.substr(0, separator));
        const auto value = trim(line.substr(separator + 1U));
        auto applied = apply_setting(configuration, key, value);
        if (!applied) {
            return applied.error();
        }
    }
    if (input.bad()) {
        return Error(ErrorCode::io_error, "failed while reading configuration", "configuration");
    }

    configuration.reconcile_legacy_fields();
    auto valid = validate(configuration);
    if (!valid) {
        return valid.error();
    }
    return configuration;
}

Result<void> ConfigurationLoader::validate(const RuntimeConfiguration& configuration) {
    auto normalized = configuration;
    normalized.reconcile_legacy_fields();
    if (!valid_identifier(normalized.codec.id)) {
        return Error(ErrorCode::invalid_argument, "invalid codec_id", "configuration");
    }
    if (!valid_identifier(normalized.artifacts.model_id)) {
        return Error(ErrorCode::invalid_argument, "invalid model_id", "configuration");
    }
    if (!valid_identifier(normalized.stream.bitstream_model_id)) {
        return Error(ErrorCode::invalid_argument, "invalid bitstream_model_id", "configuration");
    }
    if (!valid_identifier(normalized.provider.id)) {
        return Error(ErrorCode::invalid_argument, "invalid provider_id", "configuration");
    }
    if (normalized.provider.device_id < 0) {
        return Error(ErrorCode::invalid_argument, "device_id cannot be negative", "configuration");
    }
    if (normalized.codec.gop_size == 0) {
        return Error(ErrorCode::invalid_argument, "gop_size must be greater than zero", "configuration");
    }
    if (normalized.codec.kept_states > CodecConfiguration::maximum_kept_states) {
        return Error(ErrorCode::invalid_argument, "kept_states must be in [0, 64]", "configuration");
    }
    if (normalized.codec.intra_qp >= 64) {
        return Error(ErrorCode::invalid_argument, "intra_qp must be in [0, 63]", "configuration");
    }
    if (normalized.runtime.memory_pool_bytes == 0 ||
        normalized.provider.device_arena_bytes == 0 ||
        normalized.runtime.max_packet_bytes == 0) {
        return Error(
            ErrorCode::invalid_argument,
            "memory and packet limits must be greater than zero",
            "configuration");
    }
    return {};
}

std::string_view to_string(LogLevel level) noexcept {
    switch (level) {
    case LogLevel::trace: return "trace";
    case LogLevel::debug: return "debug";
    case LogLevel::info: return "info";
    case LogLevel::warning: return "warning";
    case LogLevel::error: return "error";
    case LogLevel::off: return "off";
    }
    return "unknown";
}

std::string_view to_string(TensorRTExecutionMode mode) noexcept {
    switch (mode) {
    case TensorRTExecutionMode::automatic: return "automatic";
    case TensorRTExecutionMode::low_memory: return "low-memory";
    case TensorRTExecutionMode::performance: return "performance";
    }
    return "unknown";
}

}  // namespace nvcr
