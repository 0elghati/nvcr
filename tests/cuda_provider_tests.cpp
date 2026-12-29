// The provider that runs programs, cuda or in a build without it vulkan: which directories select it, what it refuses, and
// with bundles of scripts/backends/cuda_bundle.py as arguments, round trips of pictures of several sizes on the GPU. vulkan
// has no encoder and must say so.

#include "common/sha256.hpp"

#include <nvcr/dcvcuf/backend.hpp>
#include <nvcr/nvcr.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace fs = std::filesystem;

int failures = 0;
std::string programs;  // the provider

void expect(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

void write(const fs::path& path, std::string_view text) {
    fs::create_directories(path.parent_path());
    std::ofstream(path, std::ios::binary) << text;
}

std::string manifest(std::string_view model, std::string_view shapes, std::string_view file,
                     std::string_view numerics = "nvcr.fx.v1") {
    return R"({"schema": "nvcr.cuda-bundle.v1", "numerics_profile": ")" + std::string(numerics) +
        R"(", "model_profile_id": ")" + std::string(model) + R"(", "shape_profile": ")" + std::string(shapes) +
        R"(", "files": {")" + std::string(file) + R"(": ")" + nvcr::detail::sha256_text("tables") + R"("}})";
}

struct Codec final {
    std::string id;
    std::string model;
};
const std::vector<Codec> codecs{{"dcvc-rt", "dcvcrt-cvpr2025"}, {"dcvc-uf", "dcvcuf-cvpr2026-hts"}};

nvcr::OpenOptions options(const std::string& codec, const fs::path& directory, std::uint32_t width, std::uint32_t height) {
    nvcr::OpenOptions result;
    result.codec_id = codec;
    result.engine_dir = directory;
    result.width = width;
    result.height = height;
    return result;
}

void check_selection(const fs::path& root) {
    const auto& registry = nvcr::runtime::Registry::instance();
    expect(registry.find_provider(programs).has_value(), programs + " is registered");
    for (const auto& codec : codecs) {
        const auto bundle = root / codec.id;
        write(bundle / "tables.bin", "tables");
        write(bundle / "cuda_manifest.json", manifest(codec.model, "any", "tables.bin"));
        // No engine profile covers this size.
        auto found = nvcr::configuration_for(options(codec.id, bundle, 7680, 4320));
        expect(found && found.value().provider.id == programs && found.value().codec.numerics_profile == "nvcr.fx.v1" &&
                   found.value().artifacts.intra_engine_path == bundle && found.value().artifacts.model_id == codec.model,
               codec.id + ": a cuda manifest selects the provider and its numerics");
        write(bundle / "cuda_manifest.json", manifest(codec.model, "any", "tables.bin", "nvcr.fx.v2"));
        found = nvcr::configuration_for(options(codec.id, bundle, 7680, 4320));
        expect(found && found.value().codec.numerics_profile == "nvcr.fx.v2", codec.id + ": whichever numerics it names");
        write(bundle / "cuda_manifest.json", manifest(codec.model, "any", "tables.bin"));

        const auto both = root / (codec.id + "-both");
        write(both / "cuda_manifest.json", manifest(codec.model, "any", "tables.bin"));
        write(both / "engine_manifest.json", "{}");
        found = nvcr::configuration_for(options(codec.id, both, 176, 144));
        const bool plans = registry.find_provider("tensorrt").has_value();
        expect(found && found.value().provider.id == (plans ? "tensorrt" : programs) &&
                   found.value().codec.numerics_profile.empty() == plans,
               codec.id + ": plans go to TensorRT where there is one");
        auto wanted = options(codec.id, both, 176, 144);
        wanted.provider_id = programs;
        found = nvcr::configuration_for(wanted);
        expect(found && found.value().provider.id == programs && found.value().codec.numerics_profile == "nvcr.fx.v1",
               codec.id + ": the provider can be asked for");
    }

    const auto direct = nvcr::dcvcuf::runtime_configuration(root / "dcvc-uf");
    expect(direct && direct.value().provider.id == programs && direct.value().codec.numerics_profile == "nvcr.fx.v1",
           "DCVC-UF's own configuration names the numerics too");

    ::unsetenv("NVCR_ENGINE_DIR");
    ::setenv("NVCR_ENGINE_ROOT", (root / "installed").c_str(), 1);
    auto missing = options("dcvc-rt", {}, 7680, 4320);
    missing.provider_id = programs;
    expect(!nvcr::configuration_for(missing), "without a bundle there is no configuration");
    write(root / "installed/profiles/dcvcrt/any/cuda_manifest.json", manifest(codecs[0].model, "any", "tables.bin"));
    const auto installed = nvcr::configuration_for(options("dcvc-rt", {}, 7680, 4320));
    expect(installed && installed.value().provider.id == programs, "an installed bundle serves any size");

    ::unsetenv("NVCR_DCVCUF_BUNDLE");
    const auto uf = root / "installed/profiles/dcvcuf/any";
    expect(!nvcr::configuration_for(options("dcvc-uf", {}, 7680, 4320)), "DCVC-UF without a bundle is refused");
    write(uf / "cuda_manifest.json", manifest(codecs[1].model, "any", "tables.bin"));
    for (const auto& id : {codecs[1].id, codecs[1].model}) {
        const auto found = nvcr::configuration_for(options(id, {}, 7680, 4320));
        expect(found && found.value().provider.id == programs && found.value().artifacts.intra_engine_path == uf,
               id + ": DCVC-UF finds its installed bundle");
    }
    ::setenv("NVCR_DCVCUF_BUNDLE", (root / "dcvc-uf").c_str(), 1);
    const auto named = nvcr::configuration_for(options("dcvc-uf", {}, 7680, 4320));
    expect(named && named.value().artifacts.intra_engine_path == root / "dcvc-uf",
           "NVCR_DCVCUF_BUNDLE goes before the installed bundle");
    ::unsetenv("NVCR_DCVCUF_BUNDLE");
}

// "<codec>-edge": the codec under nvcr.fx.v2, with models that lie next to those for nvcr.fx.v1.
void check_edge(const fs::path& root) {
    const auto& registry = nvcr::runtime::Registry::instance();
    const auto engines = root / "edge-engines";
    ::unsetenv("NVCR_ENGINE_DIR");
    ::unsetenv("NVCR_DCVCUF_BUNDLE");
    ::setenv("NVCR_ENGINE_ROOT", engines.c_str(), 1);
    const auto open = [](const std::string& codec, const std::string& numerics = {}, const fs::path& directory = {}) {
        auto wanted = options(codec, directory, 176, 144);
        wanted.numerics_profile = numerics;
        return nvcr::configuration_for(wanted);
    };
    const auto finds = [](const nvcr::Result<nvcr::RuntimeConfiguration>& found, const std::string& codec,
                          const fs::path& directory, std::string_view numerics) {
        return found && found.value().codec.id == codec && found.value().provider.id == programs &&
            found.value().artifacts.intra_engine_path == directory && found.value().codec.numerics_profile == numerics;
    };
    for (const auto& codec : codecs) {
        const auto edge = codec.id + "-edge";
        const auto name = nvcr::resolve_codec_name(edge);
        expect(name.codec_id == codec.id && name.numerics_profile == "nvcr.fx.v2", edge + " is " + codec.id + " with nvcr.fx.v2");
        expect(nvcr::resolve_codec_name(codec.id).numerics_profile.empty(), codec.id + " leaves the numerics open");
        expect(!registry.find_codec(edge), edge + " is not a codec of its own");

        const std::string backend = codec.id == "dcvc-uf" ? "dcvcuf" : "dcvcrt";
        const auto any = engines / "profiles" / backend / "any", small = engines / "profiles" / backend / "edge";
        write(any / "cuda_manifest.json", manifest(codec.model, "any", "tables.bin"));
        for (const auto& missing : {open(edge), open(codec.id, "nvcr.fx.v2")}) {
            expect(!missing && missing.error().describe().find("nvcr-artifacts install") != std::string::npos &&
                       missing.error().describe().find(backend + "-edge") != std::string::npos,
                   edge + ": without its models the error says what to install");
        }
        write(small / "cuda_manifest.json", manifest(codec.model, "any", "tables.bin", "nvcr.fx.v2"));
        // An engine of TensorRT for this size, which must not be taken.
        const auto plans = engines / "profiles" / backend / "qcif";
        write(plans / "engine_manifest.json", "{}");
        expect(finds(open(edge), codec.id, small, "nvcr.fx.v2"), edge + " finds its models and their provider");
        expect(finds(open(edge, "nvcr.fx.v2"), codec.id, small, "nvcr.fx.v2"), edge + ": its own numerics may be named too");
        fs::remove_all(plans);
        expect(finds(open(codec.id), codec.id, any, "nvcr.fx.v1"), codec.id + " keeps the other models");

        // A decoder passes the model ID and the numerics of the stream.
        const auto id = codec.id == "dcvc-uf" ? codec.model : backend;
        expect(finds(open(id, "nvcr.fx.v2"), codec.id, small, "nvcr.fx.v2"), id + ": a stream for nvcr.fx.v2 opens edge");
        expect(finds(open(id, "nvcr.fx.v1"), codec.id, any, "nvcr.fx.v1"), id + ": a stream for nvcr.fx.v1 opens any");

        for (const std::string numerics : {"nvcr.fx.v1", "native"}) {
            const auto refused = open(edge, numerics);
            expect(!refused && refused.error().code() == nvcr::ErrorCode::invalid_argument &&
                       refused.error().describe().find(numerics) != std::string::npos,
                   edge + " with " + numerics + " is an error");
        }
        auto other_provider = options(edge, {}, 176, 144);
        other_provider.provider_id = "tensorrt";
        const auto refused = nvcr::configuration_for(other_provider);
        expect(!refused && refused.error().code() == nvcr::ErrorCode::invalid_argument &&
                   refused.error().describe().find(programs + ", not tensorrt") != std::string::npos,
               edge + " with another provider is an error");

        // A named directory goes before the installed one, and one for the other profile is refused.
        const auto named = root / "edge-named" / backend, other = root / "edge-other" / backend;
        for (const auto& [directory, numerics] : {std::pair{named, "nvcr.fx.v2"}, {other, "nvcr.fx.v1"}}) {
            write(directory / "tables.bin", "tables");
            write(directory / "cuda_manifest.json", manifest(codec.model, "any", "tables.bin", numerics));
        }
        expect(finds(open(edge, {}, named), codec.id, named, "nvcr.fx.v2"), edge + ": a named directory wins");
        const char* variable = codec.id == "dcvc-uf" ? "NVCR_DCVCUF_BUNDLE" : "NVCR_ENGINE_DIR";
        ::setenv(variable, named.c_str(), 1);
        expect(finds(open(edge), codec.id, named, "nvcr.fx.v2"), edge + ": " + variable + " wins");
        ::unsetenv(variable);
        for (const auto& [numerics, directory] : {std::pair{"nvcr.fx.v2", other}, {"nvcr.fx.v1", named}}) {
            const auto wrong = open(codec.id, numerics, directory);
            expect(finds(wrong, codec.id, directory, numerics), codec.id + ": the directory is the one that was named");
            const auto runtime = nvcr::Runtime::create(wrong.value());
            expect(!runtime && runtime.error().code() == nvcr::ErrorCode::incompatible_version,
                   codec.id + " under " + numerics + ": models for the other profile are refused");
        }
    }
    for (const std::string name : {"mlvc-edge", "no-such-codec-edge", "-edge"}) {
        const auto refused = open(name);
        expect(nvcr::resolve_codec_name(name).numerics_profile.empty() && !refused &&
                   refused.error().describe().find("codec " + name + " is not registered") != std::string::npos,
               name + " is no codec");
    }
}

void check_refusals(const fs::path& root) {
    const auto open = [&](std::string_view numerics) {
        nvcr::RuntimeConfiguration configuration;
        configuration.provider.id = programs;
        configuration.artifacts.intra_engine_path = root / "refused";
        configuration.codec.numerics_profile = numerics;
        const auto session = nvcr::runtime::Registry::instance().find_provider(programs)->session_factory(configuration);
        return session ? nvcr::ErrorCode::internal_error : session.error().code();
    };
    using enum nvcr::ErrorCode;
    const auto model = codecs[0].model;
    write(root / "refused/tables.bin", "other");
    write(root / "refused/cuda_manifest.json", manifest(model, "any", "tables.bin"));
    expect(open("nvcr.intconv.v1") == incompatible_precision, "other numerics are refused");
    expect(open("nvcr.fx.v1") == digest_mismatch, "a changed file is refused");
    const bool native = programs == "cuda";  // vulkan has no native numerics
    expect(open("native") == (native ? digest_mismatch : incompatible_precision), "native: a changed file is refused");
    expect(open("nvcr.fx.v2") == incompatible_version, "programs for other numerics than the stream's are refused");
    for (const auto& changed : {manifest("other", "any", "tables.bin"), manifest(model, "fixed", "tables.bin"),
                                manifest(model, "any", "../tables.bin"), manifest(model, "any", "/tables.bin"),
                                std::string("{}")}) {
        write(root / "refused/cuda_manifest.json", changed);
        expect(open("nvcr.fx.v1") == incompatible_version, "a wrong manifest is refused: " + changed);
    }
    write(root / "refused/cuda_manifest.json", manifest(model, "any", "tables.bin", "nvcr.fx.v2"));
    expect(open("native") == (native ? incompatible_version : incompatible_precision), "native needs the directory for nvcr.fx.v1");
}

nvcr::Frame picture(std::uint32_t width, std::uint32_t height, std::uint32_t index) {
    auto frame = nvcr::Frame::create(width, height, nvcr::PixelFormat::yuv420p8, nvcr::Timestamp{index * 1000});
    if (!frame) throw std::runtime_error(frame.error().describe());
    auto* out = reinterpret_cast<std::uint8_t*>(frame.value().data().data());
    for (std::uint32_t plane = 0; plane < 3; ++plane) {
        const auto w = plane == 0 ? width : width / 2, h = plane == 0 ? height : height / 2;
        for (std::uint32_t y = 0; y < h; ++y) {
            for (std::uint32_t x = 0; x < w; ++x) {
                *out++ = static_cast<std::uint8_t>(
                    128 + 60 * std::sin((x + 2 * index) * 0.07 + plane) * std::cos(y * 0.05));
            }
        }
    }
    return std::move(frame.value());
}

template <class T>
T value(nvcr::Result<T> result) {
    if (!result) throw std::runtime_error(result.error().describe());
    return std::move(result.value());
}
void value(const nvcr::Result<void>& result) {
    if (!result) throw std::runtime_error(result.error().describe());
}

double luma_psnr(const nvcr::Frame& a, const nvcr::Frame& b) {
    const auto count = static_cast<std::size_t>(a.width()) * a.height();
    double error = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const double d = std::to_integer<int>(a.data()[i]) - std::to_integer<int>(b.data()[i]);
        error += d * d;
    }
    return 10 * std::log10(255.0 * 255.0 * static_cast<double>(count) / std::max(error, 1e-9));
}

// One bundle and one session per direction for all sizes: an I-frame, a whole DCVC-UF group and a short one.
void check_round_trips(const fs::path& bundle, const std::string& codec, const std::string& numerics = {}) {
    constexpr std::uint32_t frames = 12;
    auto wanted = options(codec, bundle, 0, 0);
    wanted.numerics_profile = numerics;
    auto configuration = value(nvcr::configuration_for(wanted));
    auto encoder = value(nvcr::Runtime::create(configuration));
    auto decoder = value(nvcr::Runtime::create(configuration));
    for (const auto& [width, height] : {std::pair{176U, 144U}, {642U, 358U}, {1920U, 1080U}, {64U, 96U}}) {
        std::vector<nvcr::Frame> shown;
        const auto drain = [&] {
            for (auto unit = encoder.receive_access_unit(); unit; unit = encoder.receive_access_unit()) {
                value(decoder.send_access_unit(unit.value()));
                for (auto frame = decoder.receive_frame(); frame; frame = decoder.receive_frame()) {
                    shown.push_back(std::move(frame.value()));
                }
            }
        };
        for (std::uint32_t index = 0; index < frames; ++index) {
            value(encoder.send_frame(picture(width, height, index)));
            drain();
        }
        value(encoder.flush_encoder());
        drain();
        const auto name = codec + " " + numerics + " " + std::to_string(width) + "x" + std::to_string(height);
        expect(shown.size() == frames, name + ": every picture comes back");
        double worst = 100;
        for (std::uint32_t index = 0; index < shown.size(); ++index) {
            worst = std::min(worst, luma_psnr(shown[index], picture(width, height, index)));
        }
        expect(worst > 32, name + ": the pictures look like the input, " + std::to_string(worst) + " dB");
        std::cout << name << ": at least " << worst << " dB\n";
        value(encoder.reset());
        value(decoder.reset());
    }
}

// A viewer loses packets twice, the second time also the one that resets the codec's memory, and asks the sender to
// recover. A recorder gets them all. Both must show the same pictures, bit for bit.
void check_recovery(const fs::path& bundle, const std::string& codec) {
    const bool groups = codec == "dcvc-uf";
    const std::uint32_t reset = groups ? 16 : 65, span = groups ? 8 : 1, units = reset + 12;
    auto configuration = value(nvcr::configuration_for(options(codec, bundle, 0, 0)));
    auto viewer = value(nvcr::Runtime::create(configuration));
    configuration.codec.gop_size = 65528;
    configuration.codec.kept_states = 4;  // three lost packets and the one that shows it
    auto sender = value(nvcr::Runtime::create(configuration));
    auto recorder = value(nvcr::Runtime::create(configuration));
    std::map<std::int64_t, nvcr::Frame> recorded;
    std::uint32_t unit = 0, shown = 0, refused = 0, different = 0;
    std::int64_t last = 0;
    for (std::uint32_t index = 0; index < 1 + (units - 1) * span; ++index) {
        value(sender.send_frame(picture(320, 192, index)));
        for (auto packet = sender.receive_access_unit(); packet; packet = sender.receive_access_unit()) {
            expect((packet.value().frame_type() == nvcr::FrameType::intra) == (unit == 0), codec + ": one keyframe is enough");
            value(recorder.send_access_unit(packet.value()));
            for (auto frame = recorder.receive_frame(); frame; frame = recorder.receive_frame()) {
                recorded.emplace(frame.value().timestamp().count(), std::move(frame.value()));
            }
            const bool lost = (unit >= 3 && unit < 6) || (unit >= reset - 1 && unit < reset + 2);
            ++unit;
            if (lost) continue;
            if (const auto taken = viewer.send_access_unit(packet.value()); !taken) {
                expect(taken.error().code() == nvcr::ErrorCode::missing_reference, codec + ": " + taken.error().describe());
                ++refused;
                expect(value(sender.recover(nvcr::Timestamp(last))), codec + ": the sender goes back");
                continue;
            }
            for (auto frame = viewer.receive_frame(); frame; frame = viewer.receive_frame()) {
                last = frame.value().timestamp().count();
                ++shown;
                different += std::ranges::equal(frame.value().data(), recorded.at(last).data()) ? 0U : 1U;
            }
        }
    }
    expect(refused == 2 && recorded.size() == 1 + (units - 1) * span && shown == recorded.size() - 8U * span,
           codec + ": the viewer misses the lost packets and one more each time, the recorder none");
    expect(different == 0, codec + ": " + std::to_string(different) + " pictures differ after a recovery");
}

}  // namespace

void check_no_encoder(const fs::path& bundle, const std::string& codec) {
    auto runtime = value(nvcr::Runtime::create(value(nvcr::configuration_for(options(codec, bundle, 0, 0)))));
    for (std::uint32_t index = 0; index < 2; ++index) {
        const auto refused = runtime.send_frame(picture(176, 144, index));
        expect(!refused && refused.error().code() == nvcr::ErrorCode::not_implemented &&
                   refused.error().describe().find("vulkan can decode these streams but not encode them") != std::string::npos,
               codec + ": encoding is refused");
    }
}

int main(int argc, char* argv[]) {
    nvcr::register_builtin_components();
    programs = nvcr::runtime::Registry::instance().find_provider("cuda") ? "cuda" : "vulkan";
    const auto root = fs::temp_directory_path() / ("nvcr-cuda-provider-" + std::to_string(std::rand()) + "-" +
                                                   std::to_string(reinterpret_cast<std::uintptr_t>(&failures)));
    try {
        if (argc == 1) {
            check_selection(root);
            check_edge(root);
            check_refusals(root);
        }
        for (int index = 1; index < argc; ++index) {
            const fs::path bundle = argv[index];
            const auto codec = fs::exists(bundle / "tables.bin") ? "dcvc-uf" : "dcvc-rt";
            if (programs == "vulkan") {
                check_no_encoder(bundle, codec);
                continue;
            }
            check_round_trips(bundle, codec);
            check_recovery(bundle, codec);
            if (codec == std::string_view("dcvc-rt") || fs::exists(bundle / "native.fp16")) {
                check_round_trips(bundle, codec, "native");
            } else {
                auto native = options(codec, bundle, 0, 0);
                native.numerics_profile = "native";
                const auto refused = nvcr::Runtime::create(value(nvcr::configuration_for(native)));
                expect(!refused && refused.error().code() == nvcr::ErrorCode::missing_artifact &&
                           refused.error().describe().find("native.fp16") != std::string::npos,
                       "native DCVC-UF without its networks says what is missing");
            }
        }
    } catch (const std::exception& exception) {
        expect(false, exception.what());
    }
    fs::remove_all(root);
    if (failures == 0) std::cout << programs << " provider checks passed\n";
    return failures == 0 ? 0 : 1;
}
