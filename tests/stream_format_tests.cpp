// Streams in the frozen formats of docs/spec/dcvc-rt-v1.md and dcvc-uf-v1.md must decode to the same pictures with every
// later NVCR. The name of the directory says which codec it is:
//
//   nvcr_stream_format_tests BUNDLE tests/streams/dcvc-rt-v1
//
// pictures.txt there has a line for each file, with the number of pictures and the SHA-256 of all of them, for DCVC-UF
// with the time in front of each, because its groups have the times of their pictures in them. What an exact
// decoder computes for the next picture must never change, and it refuses a stream where it did. The step from there to
// 8-bit pictures is not exact: a change that moves some by one code value is fine, after a look at the pictures, and
// then the new sums go into pictures.txt. They are those of an RTX 4070.
//
// from-*.nvcr come from the NVCR version in their name, and matroska.mkv from FFmpeg, whose tests play it.
//
// With --write it makes the other files. Never do that for files that a release could play: add new ones.

#include "common/sha256.hpp"

#include <nvcr/nvcr.hpp>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;

template <class T>
T value(nvcr::Result<T> result) {
    if (!result) throw std::runtime_error(result.error().describe());
    return std::move(result.value());
}
void value(const nvcr::Result<void>& result) {
    if (!result) throw std::runtime_error(result.error().describe());
}

bool groups = false;  // DCVC-UF, which codes eight pictures at a time

nvcr::RuntimeConfiguration configuration(const fs::path& bundle, std::uint32_t kept_states) {
    nvcr::OpenOptions options;
    options.codec_id = groups ? "dcvc-uf" : "dcvc-rt";
    options.engine_dir = bundle;
    auto result = value(nvcr::configuration_for(options));
    result.codec.numerics_profile = nvcr::numerics::fx_v1;
    result.codec.kept_states = kept_states;
    result.codec.gop_size = 1000;
    return result;
}

// Moving stripes under noise, in integers: the same everywhere, and hard enough to code.
nvcr::Frame picture(std::uint32_t width, std::uint32_t height, std::uint32_t index, nvcr::Timestamp time) {
    auto frame = value(nvcr::Frame::create(width, height, nvcr::PixelFormat::yuv420p8, time));
    auto* out = frame.data().data();
    std::uint32_t noise = 1 + index;
    for (std::uint32_t plane = 0; plane < 3; ++plane) {
        const auto w = plane == 0 ? width : width / 2, h = plane == 0 ? height : height / 2;
        for (std::uint32_t y = 0; y < h; ++y) {
            for (std::uint32_t x = 0; x < w; ++x) {
                noise = noise * 1664525U + 1013904223U;
                const auto wave = (3 * (x + 2 * index) + y * (2 + plane)) % 256U;
                *out++ = static_cast<std::byte>(48 + (wave < 128U ? wave : 255U - wave) + (noise >> 29U));
            }
        }
    }
    return frame;
}

struct Decoded final {
    std::size_t pictures{};
    std::string sum;
};

Decoded decode(const fs::path& bundle, const fs::path& file) {
    std::ifstream input(file, std::ios::binary);
    nvcr::SequenceReader reader(input);
    if (!reader.read_header()) throw std::runtime_error("missing, or not a sequence file");
    std::optional<nvcr::Runtime> decoder;
    Decoded result;
    std::string bytes;
    while (auto packet = value(reader.read())) {
        if (!decoder) {
            const auto keyframe = value(nvcr::AccessUnitIO::deserialize(packet->data()));
            decoder.emplace(value(nvcr::Runtime::create(configuration(bundle, nvcr::kept_states(keyframe)))));
        }
        value(decoder->send_access_unit(*packet));
        auto frame = decoder->receive_frame();
        for (; frame; frame = decoder->receive_frame()) {
            const auto time = static_cast<std::uint64_t>(frame.value().timestamp().count());
            for (unsigned shift = 0; groups && shift < 64; shift += 8) bytes.push_back(static_cast<char>(time >> shift));
            bytes.append(reinterpret_cast<const char*>(frame.value().data().data()), frame.value().size_bytes());
            ++result.pictures;
        }
        if (frame.error().code() != nvcr::ErrorCode::try_again) value(std::move(frame));
    }
    result.sum = nvcr::detail::sha256_text(bytes);
    return result;
}

std::vector<std::byte> header_of(const fs::path& bundle) {
    return value(value(nvcr::Runtime::create(configuration(bundle, 0))).stream_header());
}

nvcr::Timestamp even_time(std::uint32_t index) { return nvcr::Timestamp(index * 40000); }

void write_file(const fs::path& bundle, const fs::path& file, std::uint32_t width, std::uint32_t height,
                std::uint32_t pictures, std::uint32_t kept_states, void (*before)(nvcr::Runtime&, std::uint32_t),
                nvcr::Timestamp (*time)(std::uint32_t) = even_time) {
    auto encoder = value(nvcr::Runtime::create(configuration(bundle, kept_states)));
    std::ofstream output(file, std::ios::binary);
    nvcr::SequenceWriter writer(output);
    if (!writer.write_header()) throw std::runtime_error("cannot write " + file.string());
    const auto drain = [&] {
        auto unit = encoder.receive_access_unit();
        for (; unit; unit = encoder.receive_access_unit()) value(writer.write(unit.value()));
        const auto code = unit.error().code();
        if (code != nvcr::ErrorCode::try_again && code != nvcr::ErrorCode::end_of_stream) value(std::move(unit));
    };
    for (std::uint32_t index = 0; index < pictures; ++index) {
        before(encoder, index);
        drain();  // a requested keyframe completes the open group
        value(encoder.send_frame(picture(width, height, index, time(index))));
        drain();
    }
    value(encoder.flush());
    drain();
}

void write_groups(const fs::path& bundle, const fs::path& directory) {
    // Past the group that resets the feature memory, the 16th, and an unfinished one at the end.
    write_file(bundle, directory / "reset.nvcr", 176, 144, 140, 0, [](nvcr::Runtime&, std::uint32_t) {});
    // Every kind of QP, a keyframe that cuts a group short, uneven times, and a size that is no multiple of 16.
    write_file(bundle, directory / "qp.nvcr", 210, 118, 46, 0, [](nvcr::Runtime& encoder, std::uint32_t index) {
        if (index % 9 == 0) value(encoder.set_qp(index * 63 / 45));
        if (index == 21) value(encoder.request_keyframe());
    }, [](std::uint32_t index) { return nvcr::Timestamp(index * 40000 + index % 3 * 7000); });
    // Three entropy coders in the keyframe and five in the group.
    write_file(bundle, directory / "large.nvcr", 1280, 720, 9, 0, [](nvcr::Runtime& encoder, std::uint32_t) {
        value(encoder.set_qp(63));
    });
    // Numbered units, one of which goes back two groups, to the one that begins with picture 9.
    write_file(bundle, directory / "recovery.nvcr", 176, 144, 49, 4, [](nvcr::Runtime& encoder, std::uint32_t index) {
        if (index == 33 && !value(encoder.recover(nvcr::Timestamp(9 * 40000)))) throw std::runtime_error("no recovery");
    });
}

void write(const fs::path& bundle, const fs::path& directory) {
    if (groups) return write_groups(bundle, directory);
    // Past the picture that resets the feature memory, 65.
    write_file(bundle, directory / "reset.nvcr", 176, 144, 70, 0, [](nvcr::Runtime&, std::uint32_t) {});
    // Every kind of QP, more keyframes, and a size that is no multiple of 16.
    write_file(bundle, directory / "qp.nvcr", 210, 118, 24, 0, [](nvcr::Runtime& encoder, std::uint32_t index) {
        if (index % 4 == 0) value(encoder.set_qp(index * 63 / 20));
        if (index == 12) value(encoder.request_keyframe());
    });
    // Two entropy coders in both kinds of units.
    write_file(bundle, directory / "large.nvcr", 1280, 720, 3, 0, [](nvcr::Runtime& encoder, std::uint32_t) {
        value(encoder.set_qp(8));
    });
    // Numbered units, one of which goes back three.
    write_file(bundle, directory / "recovery.nvcr", 176, 144, 12, 4, [](nvcr::Runtime& encoder, std::uint32_t index) {
        if (index == 7 && !value(encoder.recover(nvcr::Timestamp(3 * 40000)))) throw std::runtime_error("no recovery");
    });
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc != 3 && !(argc == 4 && std::string(argv[3]) == "--write")) {
        std::cerr << "usage: nvcr_stream_format_tests BUNDLE DIRECTORY [--write]\n";
        return 2;
    }
    nvcr::register_builtin_components();
    const fs::path bundle = argv[1], directory = argv[2];
    groups = directory.filename().string().starts_with("dcvc-uf");
    int failures = 0;
    try {
        if (argc == 4) {
            write(bundle, directory);
            const auto written = header_of(bundle);
            std::ofstream(directory / "header.bin", std::ios::binary)
                .write(reinterpret_cast<const char*>(written.data()), static_cast<std::streamsize>(written.size()));
            for (const auto& entry : fs::directory_iterator(directory)) {
                if (entry.path().extension() != ".nvcr") continue;
                const auto decoded = decode(bundle, entry.path());
                std::cout << entry.path().filename().string() << ' ' << decoded.pictures << ' ' << decoded.sum << '\n';
            }
            return 0;
        }
        std::ifstream list(directory / "pictures.txt");
        std::string name, sum;
        std::size_t files = 0, pictures = 0;
        while (list >> name >> pictures >> sum) {
            if (fs::path(name).extension() != ".nvcr") continue;  // FFmpeg's tests play the others
            ++files;
            std::string problem;
            try {
                const auto decoded = decode(bundle, directory / name);
                if (decoded.pictures != pictures) problem = std::to_string(decoded.pictures) + " pictures";
                else if (decoded.sum != sum) problem = "other pictures, " + decoded.sum;
            } catch (const std::exception& exception) {
                problem = exception.what();
            }
            std::cout << name << ": " << (problem.empty() ? "as before" : "FAIL: " + problem) << '\n';
            failures += problem.empty() ? 0 : 1;
        }
        if (files == 0) throw std::runtime_error("no files in " + directory.string());
        std::ifstream stored(directory / "header.bin", std::ios::binary);
        const std::string expected{std::istreambuf_iterator<char>(stored), {}};
        const auto header = header_of(bundle);
        if (expected != std::string(reinterpret_cast<const char*>(header.data()), header.size())) {
            std::cout << "FAIL: the encoder writes another stream header\n";
            ++failures;
        }
    } catch (const std::exception& exception) {
        std::cerr << "FAIL: " << exception.what() << '\n';
        return 1;
    }
    return failures == 0 ? 0 : 1;
}
