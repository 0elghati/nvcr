#include <nvcr/bitstream/numerics_identity.hpp>
#include <nvcr/nvcr.hpp>
#ifdef NVCR_MEASUREMENT_CUDA
#include <cuda_runtime_api.h>
#endif

#include "session_driver.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace {
namespace fs = std::filesystem;


enum class Command {
    encode,
    decode,
    codec_list,
    codec_describe,
    provider_list,
    provider_describe,
    compatibility_check,
};

struct Options final {
    Command command{Command::encode};
    fs::path input;
    fs::path output;
    fs::path engine_dir;
    fs::path quality_reference;
    fs::path measurement_json;
    std::size_t warmup_frames{};
    std::string backend{"default"};
    std::string engine_profile;
    std::uint32_t width{};
    std::uint32_t height{};
    std::size_t frames{};
    std::uint32_t qp{32};
    std::uint64_t bit_rate{};  // 0: the QP decides
    std::uint32_t kept_states{};  // of a recording of a live stream
    std::uint32_t gop_size{32};
    bool gop_size_set{};
    std::int64_t frame_period_us{16'667};
    std::int32_t device_id{};
    bool profile{};
    bool verbose{};
    bool help{};
    std::string codec_id;
    std::string provider_id;
    std::string numerics_profile;
};

void usage(std::ostream& out) {
    out << "NVCR native encoder and decoder\n\n"
        << "Usage:\n"
        << "  nvcr --version\n"
        << "  nvcr encode -i INPUT.yuv -o OUTPUT.nvcr -s WIDTHxHEIGHT\n"
        << "              [--codec ID] [--provider ID] [--backend NAME] [--engine-profile NAME]\n"
        << "              [--frames N] [--qp N | --bitrate N]\n"
        << "              [--gop-size N] [-r FPS] [--engine-dir DIR]\n"
        << "  nvcr decode -i INPUT.nvcr -o OUTPUT.yuv [--quality-metrics REFERENCE.yuv]\n"
        << "              [--codec ID] [--provider ID] [--backend NAME] [--engine-profile NAME] [--frames N]\n"
        << "              [--device-id N] [--engine-dir DIR]\n"
        << "  Measurement options: --measurement-json FILE --warmup-frames N\n"
        << "  nvcr codec list\n"
        << "  nvcr codec describe CODEC_ID\n"
        << "  nvcr provider list\n"
        << "  nvcr provider describe PROVIDER_ID\n"
        << "  nvcr compatibility check --codec CODEC_ID --provider PROVIDER_ID\n\n"
        << "Input and output video use planar 8-bit YUV 4:2:0. A frame count of zero\n"
        << "means process until end of input. Normal encoding uses the configured I/P\n"
        << "GOP; --gop-size 1 explicitly requests all-intra development mode.\n\n"
        << "Options:\n"
        << "  -i, --input FILE          Input file\n"
        << "  -o, --output FILE         Output file\n"
        << "  -s, --size WIDTHxHEIGHT   Raw input dimensions (encode only)\n"
        << "      --width N             Raw input width (encode only)\n"
        << "      --height N            Raw input height (encode only)\n"
        << "      --backend NAME        Installed backend selector (default: NVCR_BACKEND or default)\n"
        << "      --codec ID            Codec, see: nvcr codec list (default: dcvc-rt; decode: that of\n"
        << "                            the stream)\n"
        << "      --provider ID         Execution provider id (default: tensorrt, or cuda or vulkan,\n"
        << "                            by the engine directory's manifest; mlvc: onnxruntime-cpu)\n"
        << "      --engine-profile NAME Installed engine profile, for example 720p\n"
        << "                            (default: inferred from encoded dimensions)\n"
        << "      --engine-dir DIR      Custom engine, program or ONNX model directory with entropy assets;\n"
        << "                            for mlvc, the MLVC ONNX bundle directory\n"
        << "                            (overrides backend/profile selection)\n"
        << "      --frames N            Encode input/decode output frame limit; 0 means all\n"
        << "      --qp N                I-frame QP (default: 32)\n"
        << "      --bitrate N           Bits per second to keep to instead of a QP, e.g. 800k or 2.5M\n"
        << "      --gop-size N          GOP size; 1 explicitly requests all-intra (default: 32;\n"
        << "                            mlvc: the bundle's own I period)\n"
        << "  -r, --fps FPS             Input frame rate (default: 60)\n"
        << "      --frame-period-us N   Exact timestamp interval (alternative to --fps)\n"
        << "      --device-id N         CUDA or Vulkan device (default: 0)\n"
        << "      --numerics PROFILE    Encode with exact numerics (nvcr.fx.v1; dcvc-rt also\n"
        << "                            nvcr.intconv.v1) so the stream decodes on every provider\n"
        << "                            and target that implements the profile; the cuda provider\n"
        << "                            uses that of its model files; decode reads it from the\n"
        << "                            stream\n"
        << "      --profile             Print TensorRT/CUDA per-frame profiling counters\n"
        << "      --quality-metrics FILE  Report decoded Y/U/V and weighted PSNR against FILE\n"
        << "  -v, --verbose             Print per-frame CLI progress and info logs\n"
        << "      --version             Print the NVCR software version\n"
        << "  -h, --help                Show this help\n\n"
        << "Without an explicit engine override, encode selects a profile from -s and\n"
        << "decode selects it from dimensions embedded in the first access unit.\n";
}

template <class T>
bool parse_number(std::string_view text, T& value) {
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    return result.ec == std::errc() && result.ptr == text.data() + text.size();
}

bool parse_size(std::string_view text, std::uint32_t& width, std::uint32_t& height) {
    const auto separator = text.find_first_of("xX");
    return separator != std::string_view::npos &&
        parse_number(text.substr(0, separator), width) &&
        parse_number(text.substr(separator + 1), height);
}

// Bits per second, also as 800k or 2.5M.
bool parse_bit_rate(std::string_view text, std::uint64_t& bits_per_second) {
    double unit = 1.0;
    if (text.ends_with('k')) unit = 1e3;
    if (text.ends_with('M')) unit = 1e6;
    if (unit != 1.0) text.remove_suffix(1);
    const std::string owned(text);
    char* end = nullptr;
    const double value = std::strtod(owned.c_str(), &end);  // Android's libc++ has no floating-point from_chars
    if (end != owned.c_str() + owned.size() || !(value * unit >= 1.0 && value * unit < 1e12)) return false;
    bits_per_second = static_cast<std::uint64_t>(value * unit);
    return true;
}

bool parse_fps(std::string_view text, std::int64_t& period_us) {
    std::string owned(text);
    char* end = nullptr;
    errno = 0;
    const double fps = std::strtod(owned.c_str(), &end);
    if (errno != 0 || end != owned.c_str() + owned.size() || !std::isfinite(fps) || fps <= 0.0) {
        return false;
    }
    const double period = 1'000'000.0 / fps;
    if (period > static_cast<double>(std::numeric_limits<std::int64_t>::max())) return false;
    period_us = static_cast<std::int64_t>(std::llround(period));
    return period_us > 0;
}

std::string normalize_backend(std::string backend) {
    if (backend == "dcvc_rt" || backend == "dcvc-rt") return "dcvcrt";
    return backend;
}

int codec_list_command() {
    nvcr::register_builtin_components();
    const auto codecs = nvcr::runtime::Registry::instance().codecs();
    if (codecs.empty()) {
        std::cout << "No codecs registered\n";
        return 0;
    }
    std::cout << "Registered codecs:\n";
    for (const auto& codec : codecs) {
        std::cout << "  " << codec.descriptor.id << " ("
                  << codec.descriptor.display_name << ")\n";
        const auto edge = codec.descriptor.id + "-edge";
        if (!nvcr::resolve_codec_name(edge).numerics_profile.empty()) {
            std::cout << "  " << edge << " (" << codec.descriptor.display_name
                      << ", 8-bit models for small devices, experimental)\n";
        }
    }
    return 0;
}

int codec_describe_command(std::string_view codec_id) {
    nvcr::register_builtin_components();
    const auto name = nvcr::resolve_codec_name(codec_id);
    const auto entry = nvcr::runtime::Registry::instance().find_codec(name.codec_id);
    if (!entry) {
        std::cerr << "nvcr: unknown codec: " << codec_id << '\n';
        return 1;
    }
    std::cout << "Codec: " << entry->descriptor.id << "\n";
    if (!name.numerics_profile.empty()) {
        std::cout << "  selected by " << codec_id << ": numerics " << name.numerics_profile
                  << ", 8-bit models for small devices, experimental\n";
    }
    std::cout << "  name: " << entry->descriptor.display_name << "\n"
              << "  api version: " << entry->descriptor.api_version << "\n"
              << "  supports intra: "
              << (entry->capabilities.supports_intra ? "yes" : "no") << "\n"
              << "  supports predicted: "
              << (entry->capabilities.supports_predicted ? "yes" : "no") << "\n"
              << "  supports delayed output: "
              << (entry->capabilities.supports_delayed_output ? "yes" : "no") << "\n"
              << "  qp range: [" << entry->capabilities.min_qp << ", "
              << entry->capabilities.max_qp << "]\n"
              << "  encoder options: " << entry->encoder_options.declarations.size() << "\n"
              << "  decoder options: " << entry->decoder_options.declarations.size() << '\n';
    return 0;
}

int provider_list_command() {
    nvcr::register_builtin_components();
    const auto providers = nvcr::runtime::Registry::instance().providers();
    if (providers.empty()) {
        std::cout << "No providers registered\n";
        return 0;
    }
    std::cout << "Registered providers:\n";
    for (const auto& provider : providers) {
        std::cout << "  " << provider.descriptor.id << " ("
                  << provider.descriptor.display_name << ", version "
                  << provider.descriptor.version << ")\n";
    }
    return 0;
}

int provider_describe_command(std::string_view provider_id) {
    nvcr::register_builtin_components();
    const auto entry = nvcr::runtime::Registry::instance().find_provider(provider_id);
    if (!entry) {
        std::cerr << "nvcr: unknown provider: " << provider_id << '\n';
        return 1;
    }
    std::cout << "Provider: " << entry->descriptor.id << "\n"
              << "  name: " << entry->descriptor.display_name << "\n"
              << "  version: " << entry->descriptor.version << "\n"
              << "  fp16: " << (entry->capabilities.supports_fp16 ? "yes" : "no") << "\n"
              << "  int8: " << (entry->capabilities.supports_int8 ? "yes" : "no") << "\n"
              << "  dynamic shapes: "
              << (entry->capabilities.supports_dynamic_shapes ? "yes" : "no") << "\n"
              << "  cuda graphs: "
              << (entry->capabilities.supports_cuda_graphs ? "yes" : "no") << "\n"
              << "  target device: " << entry->capabilities.target_device << '\n';
    return 0;
}

int compatibility_check_command(std::string_view codec_id, std::string_view provider_id) {
    nvcr::register_builtin_components();
    const auto name = nvcr::resolve_codec_name(codec_id);
    // The edge models are programs, which only these two run.
    const bool ok = nvcr::runtime::Registry::instance().compatible(name.codec_id, provider_id) &&
        (name.numerics_profile.empty() || provider_id == "cuda" || provider_id == "vulkan");
    if (ok) {
        std::cout << "compatible: codec '" << codec_id << "' with provider '"
                  << provider_id << "'\n";
        return 0;
    }
    std::cout << "incompatible: codec '" << codec_id << "' with provider '"
              << provider_id << "'\n";
    return 1;
}

bool parse_options(int argc, char* argv[], Options& options) {
    if (argc < 2) {
        usage(std::cerr);
        return false;
    }
    const std::string_view command = argv[1];
    if (command == "--help" || command == "-h") {
        options.help = true;
        return true;
    }
    if (command == "encode") {
        options.command = Command::encode;
    } else if (command == "decode") {
        options.command = Command::decode;
    } else if (command == "codec") {
        if (argc < 3) {
            std::cerr << "nvcr: codec requires a subcommand: list | describe\n";
            return false;
        }
        const std::string_view subcommand = argv[2];
        if (subcommand == "list") {
            options.command = Command::codec_list;
        } else if (subcommand == "describe") {
            if (argc < 4) {
                std::cerr << "nvcr: codec describe requires CODEC_ID\n";
                return false;
            }
            options.command = Command::codec_describe;
            options.codec_id = argv[3];
        } else {
            std::cerr << "nvcr: unknown codec subcommand: " << subcommand << '\n';
            return false;
        }
        return true;
    } else if (command == "provider") {
        if (argc < 3) {
            std::cerr << "nvcr: provider requires a subcommand: list | describe\n";
            return false;
        }
        const std::string_view subcommand = argv[2];
        if (subcommand == "list") {
            options.command = Command::provider_list;
        } else if (subcommand == "describe") {
            if (argc < 4) {
                std::cerr << "nvcr: provider describe requires PROVIDER_ID\n";
                return false;
            }
            options.command = Command::provider_describe;
            options.provider_id = argv[3];
        } else {
            std::cerr << "nvcr: unknown provider subcommand: " << subcommand << '\n';
            return false;
        }
        return true;
    } else if (command == "compatibility") {
        if (argc < 3 || std::string_view(argv[2]) != "check") {
            std::cerr << "nvcr: compatibility requires subcommand: check\n";
            return false;
        }
        options.command = Command::compatibility_check;
    } else {
        std::cerr << "nvcr: unknown command: " << command << '\n';
        return false;
    }

    int argument_index = 2;
    if (options.command == Command::compatibility_check) {
        argument_index = 3;  // skip the `check` subcommand token
    }

    for (int index = argument_index; index < argc; ++index) {
        const std::string_view argument = argv[index];
        const auto value_after = [&](std::string_view flag) -> std::string_view {
            if (++index >= argc) {
                std::cerr << "nvcr: " << flag << " requires a value\n";
                return {};
            }
            return argv[index];
        };

        if (argument == "--help" || argument == "-h") {
            options.help = true;
            return true;
        }
        if (argument == "--input" || argument == "-i") {
            options.input = value_after(argument);
            if (options.input.empty()) return false;
        } else if (argument == "--output" || argument == "-o") {
            options.output = value_after(argument);
            if (options.output.empty()) return false;
        } else if (argument == "--backend") {
            options.backend = std::string(value_after(argument));
            if (options.backend.empty()) return false;
        } else if (argument == "--engine-profile") {
            options.engine_profile = std::string(value_after(argument));
            if (options.engine_profile.empty()) return false;
        } else if (argument == "--engine-dir") {
            options.engine_dir = value_after(argument);
            if (options.engine_dir.empty()) return false;
        } else if (argument == "--size" || argument == "-s") {
            const auto value = value_after(argument);
            if (value.empty() || !parse_size(value, options.width, options.height)) {
                std::cerr << "nvcr: invalid frame size: " << value << '\n';
                return false;
            }
        } else if (argument == "--width") {
            const auto value = value_after(argument);
            if (value.empty() || !parse_number(value, options.width)) {
                std::cerr << "nvcr: invalid width: " << value << '\n';
                return false;
            }
        } else if (argument == "--height") {
            const auto value = value_after(argument);
            if (value.empty() || !parse_number(value, options.height)) {
                std::cerr << "nvcr: invalid height: " << value << '\n';
                return false;
            }
        } else if (argument == "--frames") {
            const auto value = value_after(argument);
            if (value.empty() || !parse_number(value, options.frames)) {
                std::cerr << "nvcr: invalid frame count: " << value << '\n';
                return false;
            }
        } else if (argument == "--measurement-json") {
            options.measurement_json = value_after(argument);
            if (options.measurement_json.empty()) return false;
        } else if (argument == "--warmup-frames") {
            const auto value = value_after(argument);
            if (value.empty() || !parse_number(value, options.warmup_frames)) return false;
        } else if (argument == "--qp") {
            const auto value = value_after(argument);
            if (value.empty() || !parse_number(value, options.qp)) {
                std::cerr << "nvcr: invalid QP: " << value << '\n';
                return false;
            }
        } else if (argument == "--bitrate") {
            const auto value = value_after(argument);
            if (!parse_bit_rate(value, options.bit_rate)) {
                std::cerr << "nvcr: invalid bit rate: " << value << '\n';
                return false;
            }
        } else if (argument == "--gop-size") {
            const auto value = value_after(argument);
            if (value.empty() || !parse_number(value, options.gop_size) ||
                options.gop_size == 0) {
                std::cerr << "nvcr: invalid GOP size: " << value << '\n';
                return false;
            }
            options.gop_size_set = true;
        } else if (argument == "--numerics") {
            options.numerics_profile = value_after(argument);
            if (options.numerics_profile.empty()) return false;
        } else if (argument == "--device-id") {
            const auto value = value_after(argument);
            if (value.empty() || !parse_number(value, options.device_id)) {
                std::cerr << "nvcr: invalid device id: " << value << '\n';
                return false;
            }
        } else if (argument == "--fps" || argument == "-r") {
            const auto value = value_after(argument);
            if (value.empty() || !parse_fps(value, options.frame_period_us)) {
                std::cerr << "nvcr: invalid frame rate: " << value << '\n';
                return false;
            }
        } else if (argument == "--frame-period-us") {
            const auto value = value_after(argument);
            if (value.empty() || !parse_number(value, options.frame_period_us) ||
                options.frame_period_us <= 0) {
                std::cerr << "nvcr: invalid frame period: " << value << '\n';
                return false;
            }
        } else if (argument == "--quality-metrics") {
            options.quality_reference = value_after(argument);
            if (options.quality_reference.empty()) return false;
        } else if (argument == "--profile") {
            options.profile = true;
        } else if (argument == "--verbose" || argument == "-v") {
            options.verbose = true;
        } else if (argument == "--codec") {
            options.codec_id = std::string(value_after(argument));
            if (options.codec_id.empty()) return false;
        } else if (argument == "--provider") {
            options.provider_id = std::string(value_after(argument));
            if (options.provider_id.empty()) return false;
        } else {
            std::cerr << "nvcr: unknown option: " << argument << '\n';
            return false;
        }
    }

    if (options.command == Command::compatibility_check) {
        if (options.codec_id.empty() || options.provider_id.empty()) {
            std::cerr << "nvcr: compatibility check requires --codec and --provider\n";
            return false;
        }
        return true;
    }

    if (const char* codec = std::getenv("NVCR_CODEC")) {
        if (*codec != '\0' && options.codec_id.empty()) options.codec_id = codec;
    }
    if (options.codec_id.empty() && options.command == Command::encode) options.codec_id = "dcvc-rt";
    if (const char* backend = std::getenv("NVCR_BACKEND")) {
        if (*backend != '\0' && options.backend == "default") options.backend = backend;
    }
    if (const char* provider = std::getenv("NVCR_PROVIDER")) {
        if (*provider != '\0' && options.provider_id.empty()) options.provider_id = provider;
    }
    if (const char* profile = std::getenv("NVCR_ENGINE_PROFILE")) {
        if (*profile != '\0' && options.engine_profile.empty()) options.engine_profile = profile;
    }
    constexpr std::string_view legacy_precision_suffix = "-fp16";
    if (options.engine_profile.ends_with(legacy_precision_suffix)) {
        const auto legacy = options.engine_profile;
        options.engine_profile.resize(
            options.engine_profile.size() - legacy_precision_suffix.size());
        std::cerr << "nvcr: warning: engine profile '" << legacy
                  << "' is deprecated; use '" << options.engine_profile << "'\n";
    }
    options.backend = normalize_backend(std::move(options.backend));
    if (options.input.empty() || options.output.empty()) {
        std::cerr << "nvcr: --input and --output are required\n";
        return false;
    }
    if (options.input == options.output) {
        std::cerr << "nvcr: input and output must be different files\n";
        return false;
    }
    if (options.qp >= 64) {
        std::cerr << "nvcr: QP must be between 0 and 63\n";
        return false;
    }
    if (!options.measurement_json.empty() &&
        (options.measurement_json == options.input || options.measurement_json == options.output)) {
        std::cerr << "nvcr: measurement JSON must differ from input and output\n";
        return false;
    }
    if (!options.measurement_json.empty() &&
        (options.verbose || options.profile || !options.quality_reference.empty() || options.frames == 0)) {
        std::cerr << "nvcr: measurement requires a fixed frame count and no inline profiling/quality\n";
        return false;
    }
    if (options.warmup_frames > 0 && options.measurement_json.empty()) {
        std::cerr << "nvcr: --warmup-frames requires --measurement-json\n";
        return false;
    }
    if (options.command == Command::encode && !options.quality_reference.empty()) {
        std::cerr << "nvcr: --quality-metrics is available only for decode\n";
        return false;
    }
    if (!options.quality_reference.empty() && options.quality_reference == options.output) {
        std::cerr << "nvcr: quality reference and output must be different files\n";
        return false;
    }
    if (options.command == Command::encode &&
        (options.width == 0 || options.height == 0 || (options.width & 1U) != 0 ||
         (options.height & 1U) != 0)) {
        std::cerr << "nvcr: encode requires a non-zero even WIDTHxHEIGHT for YUV420p8\n";
        return false;
    }
    return true;
}

std::vector<std::byte> rgb24_to_yuv420p8(
    std::span<const std::byte> rgb, std::uint32_t width, std::uint32_t height) {
    const auto y_size = static_cast<std::size_t>(width) * height;
    const auto uv_width = width / 2U;
    const auto uv_size = static_cast<std::size_t>(uv_width) * (height / 2U);
    std::vector<std::byte> yuv(y_size + 2U * uv_size);
    auto* y_plane = yuv.data();
    auto* u_plane = yuv.data() + y_size;
    auto* v_plane = yuv.data() + y_size + uv_size;
    const auto clamp = [](int value) {
        return static_cast<std::byte>(std::clamp(value, 0, 255));
    };
    for (std::uint32_t y = 0; y < height; y += 2U) {
        for (std::uint32_t x = 0; x < width; x += 2U) {
            int u_sum = 0;
            int v_sum = 0;
            for (std::uint32_t dy = 0; dy < 2U; ++dy) {
                for (std::uint32_t dx = 0; dx < 2U; ++dx) {
                    const auto source =
                        (static_cast<std::size_t>(y + dy) * width + x + dx) * 3U;
                    const int r = std::to_integer<unsigned char>(rgb[source]);
                    const int g = std::to_integer<unsigned char>(rgb[source + 1]);
                    const int b = std::to_integer<unsigned char>(rgb[source + 2]);
                    y_plane[static_cast<std::size_t>(y + dy) * width + x + dx] =
                        clamp(((66 * r + 129 * g + 25 * b + 128) >> 8) + 16);
                    u_sum += ((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128;
                    v_sum += ((112 * r - 94 * g - 18 * b + 128) >> 8) + 128;
                }
            }
            const auto chroma = static_cast<std::size_t>(y / 2U) * uv_width + x / 2U;
            u_plane[chroma] = clamp(u_sum / 4);
            v_plane[chroma] = clamp(v_sum / 4);
        }
    }
    return yuv;
}

struct QualityAccumulator final {
    std::array<long double, 3> squared_error{};
    std::array<std::uint64_t, 3> sample_count{};
    std::size_t frame_count{};

    bool add(
        std::span<const std::byte> reference,
        std::span<const std::byte> reconstructed,
        std::uint32_t width,
        std::uint32_t height) {
        const auto y_size = static_cast<std::size_t>(width) * height;
        const std::array<std::size_t, 3> plane_sizes{y_size, y_size / 4U, y_size / 4U};
        const auto expected_size = y_size + y_size / 2U;
        if (reference.size() != expected_size || reconstructed.size() != expected_size) {
            return false;
        }
        std::size_t offset = 0;
        for (std::size_t plane = 0; plane < plane_sizes.size(); ++plane) {
            for (std::size_t index = 0; index < plane_sizes[plane]; ++index) {
                const auto expected = std::to_integer<int>(reference[offset + index]);
                const auto actual = std::to_integer<int>(reconstructed[offset + index]);
                const auto difference = expected - actual;
                squared_error[plane] += static_cast<long double>(difference * difference);
            }
            sample_count[plane] += plane_sizes[plane];
            offset += plane_sizes[plane];
        }
        ++frame_count;
        return true;
    }

    [[nodiscard]] double psnr(std::size_t plane) const {
        if (sample_count[plane] == 0U) return 0.0;
        if (squared_error[plane] == 0.0L) return std::numeric_limits<double>::infinity();
        const auto mse = squared_error[plane] / static_cast<long double>(sample_count[plane]);
        return 10.0 * std::log10(65025.0 / static_cast<double>(mse));
    }
};

// Generic CLI options apply on top of the selected codec's own defaults.
void apply_common_options(const Options& options, nvcr::RuntimeConfiguration& configuration) {
    configuration.provider.device_id = options.device_id;
    configuration.codec.intra_qp = options.qp;
    if (options.gop_size_set) configuration.codec.gop_size = options.gop_size;
    configuration.provider.enable_profiling = options.profile;
    configuration.codec.kept_states = options.kept_states;
    configuration.runtime.log_level =
        options.verbose ? nvcr::LogLevel::info : nvcr::LogLevel::warning;
}

nvcr::Result<nvcr::Runtime> create_runtime(
    const Options& options, std::uint32_t width, std::uint32_t height) {
    nvcr::register_builtin_components();
    auto configuration = nvcr::configuration_for(
        {options.codec_id, options.provider_id, options.engine_dir, options.engine_profile,
         options.backend, width, height, options.numerics_profile});
    if (!configuration) return configuration.error();
    if (options.verbose) {
        std::cout << "Using engine bundle: "
                  << configuration.value().artifacts.intra_engine_path << '\n';
    }
    apply_common_options(options, configuration.value());
    auto runtime = nvcr::Runtime::create(configuration.value());
    if (const auto& numerics = configuration.value().codec.numerics_profile;
        runtime && options.command == Command::encode && nvcr::numerics::is_draft(numerics)) {
        std::cerr << "nvcr: warning: " << numerics << " is a draft, and the format of this stream can still change; "
                  << "it may not play with another NVCR version\n";
    }
    return runtime;
}

// Opt-in measurement synchronization does not change production execution policy.
bool measurement_sync(const Options& options) {
    if (options.measurement_json.empty()) return true;
#ifdef NVCR_MEASUREMENT_CUDA
    const auto status = cudaDeviceSynchronize();
    if (status != cudaSuccess) {
        std::cerr << "nvcr: measurement synchronization: " << cudaGetErrorString(status) << '\n';
        return false;
    }
    return true;
#else
    std::cerr << "nvcr: completed CUDA measurement requires a CUDA build\n";
    return false;
#endif
}

// The measurement contract counts the ending barrier: calls return while the device still works
// on the frame.
bool ending_sync(const Options& options, std::chrono::nanoseconds& codec_time) {
    return nvcr::cli::detail::time_codec_operation(
        [&] { return measurement_sync(options); }, codec_time);
}

// Time to the first output includes lazy model loading, so report the rest apart.
void print_steady_rate(std::size_t frames, std::chrono::nanoseconds first,
                       std::chrono::nanoseconds total) {
    if (frames < 2U) return;
    const double first_seconds = std::chrono::duration<double>(first).count();
    const double rest_seconds = std::chrono::duration<double>(total - first).count();
    std::cout << "\nFirst output after " << std::fixed << std::setprecision(3) << first_seconds
              << " s (includes model loading); next " << frames - 1U << " frame(s) "
              << rest_seconds << " s";
    if (rest_seconds > 0.0) {
        std::cout << " (" << static_cast<double>(frames - 1U) / rest_seconds << " fps)";
    }
}

bool write_measurement(const Options& options, std::size_t frames, double seconds, double initialization_seconds) {
    if (options.measurement_json.empty()) return true;
    std::ofstream output(options.measurement_json);
    output << std::setprecision(17)
           << "{\"schema\":\"nvcr.measurement.operation.v1\","
           << "\"timing_contract\":\"host-yuv420p8-completed-frame-v1\","
           << "\"synchronization\":\"device-before-after-each-frame\","
           << "\"warmup_policy\":\"same-session-reset-rewind\","
           << "\"warmup_frames\":" << options.warmup_frames
           << ",\"timed_frames\":" << frames
           << ",\"initialization_seconds\":" << initialization_seconds
           << ",\"codec_seconds\":" << seconds
           << ",\"throughput_fps\":" << (seconds > 0 ? static_cast<double>(frames) / seconds : 0)
           << ",\"reference_reset_interval\":64}\n";
    return static_cast<bool>(output);
}

bool warm_encoder(const Options& options, nvcr::Runtime& runtime, std::ifstream& input,
                  std::size_t frame_bytes) {
    if (options.warmup_frames == 0) return true;
    // Warm-up uses the same session driver as encoding, so grouped codecs that
    // buffer input before emitting an access unit warm up correctly.
    std::chrono::nanoseconds ignored{};
    auto discard = [](nvcr::Packet&&) -> nvcr::Result<void> { return {}; };
    std::vector<std::byte> raw(frame_bytes);
    for (std::size_t index = 0; index < options.warmup_frames; ++index) {
        input.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
        if (!input) return false;
        auto frame = nvcr::Frame::copy_from(options.width, options.height,
            nvcr::PixelFormat::yuv420p8, raw, nvcr::Timestamp{0});
        if (!frame ||
            !nvcr::cli::send_frame_and_drain(runtime, frame.value(), discard, ignored))
            return false;
    }
    if (!nvcr::cli::flush_and_drain_encoder(runtime, discard, ignored) || !runtime.reset() ||
        !measurement_sync(options))
        return false;
    input.clear();
    input.seekg(0);
    return static_cast<bool>(input);
}

bool warm_decoder(const Options& options, nvcr::Runtime& runtime,
                  nvcr::SequenceReader& reader, std::optional<nvcr::Packet>& packet) {
    if (options.warmup_frames == 0) return true;
    // Count decoded frames, not access units: one grouped access unit may
    // carry several frames.
    std::chrono::nanoseconds ignored{};
    std::size_t warmed = 0;
    auto discard = [&](nvcr::Frame&&) -> nvcr::Result<void> {
        ++warmed;
        return {};
    };
    auto next_packet = [&] {
        auto next = reader.read();
        if (!next || !next.value()) return false;
        packet = std::move(next.value());
        return true;
    };
    constexpr auto unlimited = std::numeric_limits<std::size_t>::max();
    for (bool first = true; warmed < options.warmup_frames; first = false) {
        if (!first && !next_packet()) return false;
        if (!nvcr::cli::send_access_unit_and_drain(
                runtime, *packet, discard, unlimited, ignored))
            return false;
    }
    if (!nvcr::cli::flush_and_drain_decoder(runtime, discard, unlimited, ignored) ||
        !runtime.reset() || !measurement_sync(options))
        return false;
    reader.rewind();  // decode starts again at frame zero
    return next_packet();
}

int encode(const Options& options) {
    auto frame_size = nvcr::frame_size_bytes(
        options.width, options.height, nvcr::PixelFormat::yuv420p8);
    if (!frame_size) {
        std::cerr << "nvcr: " << frame_size.error().describe() << '\n';
        return 1;
    }
    std::ifstream input(options.input, std::ios::binary);
    if (!input) {
        std::cerr << "nvcr: cannot open input: " << options.input << '\n';
        return 1;
    }
    if (options.gop_size == 1 && options.frames > 1) {
        std::cerr << "nvcr: warning: --gop-size 1 encodes every frame as an I-frame; "
                  << "do not compare this development path with warmed I/P GOP throughput\n";
    }
    const auto initialization_started = std::chrono::steady_clock::now();
    auto runtime = create_runtime(options, options.width, options.height);
    const double initialization_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - initialization_started).count();
    if (!runtime) {
        std::cerr << "nvcr: " << runtime.error().describe() << '\n';
        return 1;
    }
    if (!warm_encoder(options, runtime.value(), input, frame_size.value())) {
        std::cerr << "nvcr: encoder warm-up/reset failed\n";
        return 1;
    }
    std::ofstream output(options.output, std::ios::binary | std::ios::trunc);
    nvcr::SequenceWriter writer(output);
    if (!output || !writer.write_header()) {
        std::cerr << "nvcr: cannot create output: " << options.output << '\n';
        return 1;
    }

    std::vector<std::byte> yuv(frame_size.value());
    std::size_t frame_index = 0;
    std::size_t access_unit_index = 0;
    std::uint64_t payload_bytes = 0;
    std::chrono::nanoseconds codec_time{};
    std::optional<std::chrono::nanoseconds> first_output_time;
    auto emit_packet = [&](nvcr::Packet&& packet) -> nvcr::Result<void> {
        auto written = writer.write(packet);
        if (!written) return written.error();
        payload_bytes += packet.size();
        ++access_unit_index;
        return {};
    };
    if (options.bit_rate != 0U) {
        if (auto set = runtime.value().set_bit_rate(options.bit_rate); !set) {
            std::cerr << "nvcr: " << set.error().describe() << '\n';
            return 1;
        }
    }
    while (options.frames == 0 || frame_index < options.frames) {
        input.read(reinterpret_cast<char*>(yuv.data()), static_cast<std::streamsize>(yuv.size()));
        const auto read = static_cast<std::size_t>(input.gcount());
        if (read == 0 && input.eof() && options.frames == 0) break;
        if (read != yuv.size()) {
            std::cerr << "nvcr: incomplete raw frame " << frame_index;
            if (options.frames != 0) std::cerr << " (requested " << options.frames << " frames)";
            std::cerr << '\n';
            return 1;
        }
        if (!measurement_sync(options)) return 1;
        auto frame = nvcr::Frame::copy_from(
            options.width, options.height, nvcr::PixelFormat::yuv420p8, yuv,
            nvcr::Timestamp{static_cast<nvcr::Timestamp::rep>(
                static_cast<std::int64_t>(frame_index) * options.frame_period_us)});
        if (!frame) {
            std::cerr << "nvcr: " << frame.error().describe() << '\n';
            return 1;
        }
        const auto previous_time = codec_time;
        const auto previous_access_units = access_unit_index;
        const auto previous_payload_bytes = payload_bytes;
        auto drained = nvcr::cli::send_frame_and_drain(
            runtime.value(), frame.value(), emit_packet, codec_time);
        if (!drained) {
            std::cerr << "nvcr: " << drained.error().describe() << '\n';
            return 1;
        }
        if (!ending_sync(options, codec_time)) return 1;
        if (!first_output_time && access_unit_index > 0U) first_output_time = codec_time;
        if (options.verbose) {
            const double milliseconds =
                std::chrono::duration<double, std::milli>(codec_time - previous_time).count();
            std::cout << "input frame " << frame_index << ": codec operations emitted "
                      << access_unit_index - previous_access_units << " access unit(s), "
                      << payload_bytes - previous_payload_bytes << " payload bytes in "
                      << std::fixed << std::setprecision(2) << milliseconds << " ms\n";
        }
        ++frame_index;
    }
    if (!measurement_sync(options)) return 1;
    const auto previous_time = codec_time;
    const auto previous_access_units = access_unit_index;
    const auto previous_payload_bytes = payload_bytes;
    auto drained = nvcr::cli::flush_and_drain_encoder(
        runtime.value(), emit_packet, codec_time);
    if (!drained) {
        std::cerr << "nvcr: " << drained.error().describe() << '\n';
        return 1;
    }
    if (!ending_sync(options, codec_time)) return 1;
    if (options.verbose) {
        const double milliseconds =
            std::chrono::duration<double, std::milli>(codec_time - previous_time).count();
        std::cout << "encoder flush: codec operations emitted "
                  << access_unit_index - previous_access_units << " access unit(s), "
                  << payload_bytes - previous_payload_bytes << " payload bytes in "
                  << std::fixed << std::setprecision(2) << milliseconds << " ms\n";
    }
    const double seconds = std::chrono::duration<double>(codec_time).count();
    if (!write_measurement(options, frame_index, seconds, initialization_seconds)) {
        std::cerr << "nvcr: failed writing measurement JSON\n";
        return 1;
    }
    std::cout << "Encoded " << frame_index << " frame(s), " << payload_bytes
              << " payload bytes, codec time " << std::fixed << std::setprecision(3)
              << seconds << " s";
    if (seconds > 0.0) {
        std::cout << " (" << static_cast<double>(frame_index) / seconds << " fps)";
    }
    if (first_output_time) print_steady_rate(frame_index, *first_output_time, codec_time);
    std::cout << "\nWrote " << options.output << '\n';
    return 0;
}

int decode(const Options& options) {
    std::ifstream input(options.input, std::ios::binary);
    if (!input) {
        std::cerr << "nvcr: cannot open input: " << options.input << '\n';
        return 1;
    }
    nvcr::SequenceReader reader(input);
    if (!reader.read_header()) {
        std::cerr << "nvcr: invalid or unsupported NVCR sequence header\n";
        return 1;
    }

    auto first_read = reader.read();
    if (!first_read || !first_read.value()) {
        std::cerr << "nvcr: NVCR sequence contains no complete packet records\n";
        if (!first_read) std::cerr << "nvcr: " << first_read.error().describe() << '\n';
        return 1;
    }
    std::optional<nvcr::Packet> packet = std::move(first_read.value());
    std::uint32_t encoded_width = 0;
    std::uint32_t encoded_height = 0;
    Options decode_options = options;
    if (options.codec_id.empty()) decode_options.codec_id = "dcvc-rt";
    if (nvcr::AccessUnitIO::has_magic(packet->data())) {
        auto access_unit = nvcr::AccessUnitIO::deserialize(packet->data());
        if (!access_unit) {
            std::cerr << "nvcr: " << access_unit.error().describe() << '\n';
            return 1;
        }
        encoded_width = access_unit.value().width;
        encoded_height = access_unit.value().height;
        if (options.codec_id.empty()) decode_options.codec_id = access_unit.value().model_id;
        decode_options.kept_states = nvcr::kept_states(access_unit.value());
        // A stream with exact numerics names its profile; the decoder adopts it.
        for (const auto& section : access_unit.value().sections) {
            if (section.type != static_cast<std::uint16_t>(nvcr::AccessUnitSectionType::numerics_identity)) {
                continue;
            }
            auto identity = nvcr::NumericsIdentityIO::deserialize(section.payload);
            if (!identity) {
                std::cerr << "nvcr: " << identity.error().describe() << '\n';
                return 1;
            }
            if (!options.numerics_profile.empty() && options.numerics_profile != identity.value().profile) {
                std::cerr << "nvcr: stream requires numerics " << identity.value().profile
                          << ", not " << options.numerics_profile << '\n';
                return 1;
            }
            decode_options.numerics_profile = identity.value().profile;
        }
        // A stream that names none is native. A directory for the cuda provider would mean its exact programs.
        if (decode_options.numerics_profile.empty()) {
            nvcr::register_builtin_components();
            const auto codec = nvcr::runtime::Registry::instance().find_codec(
                nvcr::resolve_codec_name(decode_options.codec_id).codec_id);
            if (codec && std::ranges::find(codec->capabilities.numerics_profiles, nvcr::numerics::native) !=
                             codec->capabilities.numerics_profiles.end()) {
                decode_options.numerics_profile = nvcr::numerics::native;
            }
        }
    }
    const auto initialization_started = std::chrono::steady_clock::now();
    auto runtime = create_runtime(decode_options, encoded_width, encoded_height);
    const double initialization_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - initialization_started).count();
    if (!runtime) {
        std::cerr << "nvcr: " << runtime.error().describe() << '\n';
        return 1;
    }
    if (!warm_decoder(options, runtime.value(), reader, packet)) {
        std::cerr << "nvcr: decoder warm-up/reset failed\n";
        return 1;
    }
    std::ifstream quality_reference;
    if (!options.quality_reference.empty()) {
        quality_reference.open(options.quality_reference, std::ios::binary);
        if (!quality_reference) {
            std::cerr << "nvcr: cannot open quality reference: "
                      << options.quality_reference << "\n";
            return 1;
        }
    }
    std::ofstream output(options.output, std::ios::binary | std::ios::trunc);
    if (!output) {
        std::cerr << "nvcr: cannot create output: " << options.output << '\n';
        return 1;
    }

    std::size_t frame_index = 0;
    std::size_t access_unit_index = 0;
    std::uint32_t sequence_width = 0;
    std::uint32_t sequence_height = 0;
    std::chrono::nanoseconds codec_time{};
    std::optional<std::chrono::nanoseconds> first_output_time;
    QualityAccumulator quality;
    std::vector<std::byte> reference_yuv;
    auto emit_frame = [&](nvcr::Frame&& frame) -> nvcr::Result<void> {
        if (frame.pixel_format() != nvcr::PixelFormat::yuv420p8 &&
            frame.pixel_format() != nvcr::PixelFormat::rgb24) {
            return nvcr::Error(
                nvcr::ErrorCode::invalid_argument,
                "decoder returned an unsupported pixel format",
                "cli");
        }
        if (frame_index == 0) {
            sequence_width = frame.width();
            sequence_height = frame.height();
            if ((sequence_width & 1U) != 0 || (sequence_height & 1U) != 0) {
                return nvcr::Error(
                    nvcr::ErrorCode::invalid_argument,
                    "decoded dimensions are invalid for YUV420p8",
                    "cli");
            }
        } else if (frame.width() != sequence_width || frame.height() != sequence_height) {
            return nvcr::Error(
                nvcr::ErrorCode::invalid_argument,
                "raw YUV output does not support resolution changes",
                "cli");
        }
        std::vector<std::byte> converted_yuv;
        std::span<const std::byte> yuv = frame.data();
        if (frame.pixel_format() == nvcr::PixelFormat::rgb24) {
            converted_yuv = rgb24_to_yuv420p8(frame.data(), frame.width(), frame.height());
            yuv = converted_yuv;
        }
        if (quality_reference.is_open()) {
            reference_yuv.resize(yuv.size());
            quality_reference.read(
                reinterpret_cast<char*>(reference_yuv.data()),
                static_cast<std::streamsize>(reference_yuv.size()));
            if (static_cast<std::size_t>(quality_reference.gcount()) != reference_yuv.size()) {
                return nvcr::Error(
                    nvcr::ErrorCode::io_error,
                    "quality reference ended before decoded frame " +
                        std::to_string(frame_index),
                    "cli");
            }
            if (!quality.add(reference_yuv, yuv, frame.width(), frame.height())) {
                return nvcr::Error(
                    nvcr::ErrorCode::invalid_argument,
                    "quality metric frame dimensions are invalid",
                    "cli");
            }
        }
        output.write(reinterpret_cast<const char*>(yuv.data()),
                     static_cast<std::streamsize>(yuv.size()));
        if (!output) {
            return nvcr::Error(
                nvcr::ErrorCode::io_error,
                "failed writing decoded frame " + std::to_string(frame_index),
                "cli");
        }
        ++frame_index;
        return {};
    };
    bool have_record = true;
    while (options.frames == 0 || frame_index < options.frames) {
        if (!have_record) {
            auto next = reader.read();
            if (!next) {
                std::cerr << "nvcr: malformed or truncated packet record "
                          << access_unit_index << ": " << next.error().describe() << '\n';
                return 1;
            }
            if (!next.value()) break;
            packet = std::move(next.value());
        }
        have_record = false;
        if (!measurement_sync(options)) return 1;
        const auto previous_time = codec_time;
        const auto previous_frame_index = frame_index;
        const auto output_limit = options.frames == 0
            ? std::numeric_limits<std::size_t>::max()
            : options.frames - frame_index;
        auto drained = nvcr::cli::send_access_unit_and_drain(
            runtime.value(), *packet, emit_frame, output_limit, codec_time);
        if (!drained) {
            std::cerr << "nvcr: " << drained.error().describe() << '\n';
            return 1;
        }
        if (!ending_sync(options, codec_time)) return 1;
        if (!first_output_time && frame_index > 0U) first_output_time = codec_time;
        if (options.verbose) {
            const double milliseconds =
                std::chrono::duration<double, std::milli>(codec_time - previous_time).count();
            std::cout << "access unit " << access_unit_index
                      << ": codec operations emitted " << frame_index - previous_frame_index
                      << " frame(s) in " << std::fixed << std::setprecision(2)
                      << milliseconds << " ms\n";
        }
        ++access_unit_index;
        if (drained.value() == nvcr::cli::DrainState::output_limit) break;
    }
    if (options.frames == 0 || frame_index < options.frames) {
        if (!measurement_sync(options)) return 1;
        const auto previous_time = codec_time;
        const auto previous_frame_index = frame_index;
        const auto output_limit = options.frames == 0
            ? std::numeric_limits<std::size_t>::max()
            : options.frames - frame_index;
        auto drained = nvcr::cli::flush_and_drain_decoder(
            runtime.value(), emit_frame, output_limit, codec_time);
        if (!drained) {
            std::cerr << "nvcr: " << drained.error().describe() << '\n';
            return 1;
        }
        if (!ending_sync(options, codec_time)) return 1;
        if (options.verbose) {
            const double milliseconds =
                std::chrono::duration<double, std::milli>(codec_time - previous_time).count();
            std::cout << "decoder flush: codec operations emitted "
                      << frame_index - previous_frame_index << " frame(s) in "
                      << std::fixed << std::setprecision(2) << milliseconds << " ms\n";
        }
        if (options.frames != 0 && frame_index < options.frames) {
            std::cerr << "nvcr: bitstream ended after " << frame_index
                      << " frame(s); requested " << options.frames << '\n';
            return 1;
        }
    }
    const double seconds = std::chrono::duration<double>(codec_time).count();
    if (!write_measurement(options, frame_index, seconds, initialization_seconds)) {
        std::cerr << "nvcr: failed writing measurement JSON\n";
        return 1;
    }
    std::cout << "Decoded " << frame_index << " frame(s), codec time " << std::fixed
              << std::setprecision(3) << seconds << " s";
    if (seconds > 0.0) {
        std::cout << " (" << static_cast<double>(frame_index) / seconds << " fps)";
    }
    if (first_output_time) print_steady_rate(frame_index, *first_output_time, codec_time);
    if (quality.frame_count > 0U) {
        const auto y_psnr = quality.psnr(0);
        const auto u_psnr = quality.psnr(1);
        const auto v_psnr = quality.psnr(2);
        const auto weighted_psnr = (6.0 * y_psnr + u_psnr + v_psnr) / 8.0;
        std::cout << "\nQuality " << quality.frame_count
                  << " frame(s): PSNR-Y " << std::setprecision(6) << y_psnr
                  << " dB, PSNR-U " << u_psnr
                  << " dB, PSNR-V " << v_psnr
                  << " dB, PSNR-YUV " << weighted_psnr << " dB";
    }
    std::cout << "\nWrote YUV420p8 " << sequence_width << 'x' << sequence_height
              << " to " << options.output << '\n';
    return 0;
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc == 2 && std::string_view(argv[1]) == "--version") {
        std::cout << "nvcr " << nvcr::current_software_version_string << '\n';
        return 0;
    }
    Options options;
    if (!parse_options(argc, argv, options)) {
        std::cerr << "\n";
        usage(std::cerr);
        return 2;
    }
    if (options.help) {
        usage(std::cout);
        return 0;
    }
    switch (options.command) {
    case Command::encode: return encode(options);
    case Command::decode: return decode(options);
    case Command::codec_list: return codec_list_command();
    case Command::codec_describe: return codec_describe_command(options.codec_id);
    case Command::provider_list: return provider_list_command();
    case Command::provider_describe: return provider_describe_command(options.provider_id);
    case Command::compatibility_check:
        return compatibility_check_command(options.codec_id, options.provider_id);
    }
    std::cerr << "nvcr: unreachable command dispatch\n";
    return 2;
}
