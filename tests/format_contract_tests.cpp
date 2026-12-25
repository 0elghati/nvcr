#include <nvcr/nvcr.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <array>
#include <iostream>
#include <limits>
#include <span>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

int failures = 0;

void expect(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

std::vector<std::byte> golden_v1_access_unit() {
    nvcr::AccessUnit unit{
        "dcvcrt",
        176,
        144,
        32,
        nvcr::FrameType::intra,
        true,
        {std::byte{0xAA}, std::byte{0xBB}},
    };
    auto wire = nvcr::AccessUnitIO::serialize(unit);
    if (!wire) return {};
    return wire.value();
}

constexpr std::array<std::byte, 40> expected_v1{
    std::byte{'N'}, std::byte{'V'}, std::byte{'A'}, std::byte{'U'},
    std::byte{0x01}, std::byte{0x00}, std::byte{0x00}, std::byte{0x01},
    std::byte{0x06}, std::byte{0x00}, std::byte{0x00}, std::byte{0x00},
    std::byte{0xb0}, std::byte{0x00}, std::byte{0x00}, std::byte{0x00},
    std::byte{0x90}, std::byte{0x00}, std::byte{0x00}, std::byte{0x00},
    std::byte{0x20}, std::byte{0x00}, std::byte{0x00}, std::byte{0x00},
    std::byte{0x02}, std::byte{0x00}, std::byte{0x00}, std::byte{0x00},
    std::byte{0x00}, std::byte{0x00}, std::byte{0x00}, std::byte{0x00},
    std::byte{'d'}, std::byte{'c'}, std::byte{'v'}, std::byte{'c'},
    std::byte{'r'}, std::byte{'t'}, std::byte{0xaa}, std::byte{0xbb}};

void v1_roundtrip_and_prefix() {
    const auto wire = golden_v1_access_unit();
    expect(!wire.empty(), "v1 access unit serializes");
    if (wire.empty()) return;

    // Golden prefix checks preserve documented wire compatibility.
    expect(wire.size() >= 6, "v1 wire has fixed prefix");
    expect(wire[0] == std::byte{'N'} && wire[1] == std::byte{'V'} &&
           wire[2] == std::byte{'A'} && wire[3] == std::byte{'U'},
           "v1 magic bytes are NVAU");
    expect(wire[4] == std::byte{0x01} && wire[5] == std::byte{0x00},
           "v1 format version remains 1");
        expect(std::equal(wire.begin(), wire.end(), expected_v1.begin(), expected_v1.end()),
            "v1 wire bytes match the fixed golden vector");

    auto decoded = nvcr::AccessUnitIO::deserialize(wire);
    expect(decoded.has_value(), "v1 access unit deserializes");
    if (decoded) {
        expect(decoded.value().model_id == "dcvcrt", "model id round-trips");
        expect(decoded.value().width == 176 && decoded.value().height == 144,
               "dimensions round-trip");
    }
}

void v2_roundtrip_and_prefix() {
    nvcr::AccessUnit unit{
        "dcvcrt",
        176,
        144,
        63,
        nvcr::FrameType::predicted,
        false,
        {std::byte{0x01}},
    };
    unit.codec_id = "dcvcrt";
    unit.codec_profile_id = "dcvcrt";
    unit.decode_order_index = 3;
    unit.presentation_order_index = 3;
    unit.sections = {
        {static_cast<std::uint16_t>(nvcr::AccessUnitSectionType::codec_payload),
         1,
         nvcr::AccessUnitIO::required_section_flag,
         unit.payload},
    };

    auto wire = nvcr::AccessUnitIO::serialize_sectioned(unit);
    expect(wire.has_value(), "v2 access unit serializes");
    if (!wire) return;

    expect(wire.value().size() >= 6, "v2 wire has fixed prefix");
    expect(wire.value()[0] == std::byte{'N'} && wire.value()[1] == std::byte{'V'} &&
           wire.value()[2] == std::byte{'A'} && wire.value()[3] == std::byte{'U'},
           "v2 magic bytes are NVAU");
    expect(wire.value()[4] == std::byte{0x02} && wire.value()[5] == std::byte{0x00},
           "v2 format version remains 2");

    constexpr std::array<std::byte, 99> expected_v2{
        std::byte{'N'}, std::byte{'V'}, std::byte{'A'}, std::byte{'U'},
        std::byte{0x02}, std::byte{0x00}, std::byte{0x40}, std::byte{0x00},
        std::byte{0x00}, std::byte{0x00}, std::byte{0x00}, std::byte{0x00},
        std::byte{0x01}, std::byte{0x01}, std::byte{0x08}, std::byte{0x00},
        std::byte{0xb0}, std::byte{0x00}, std::byte{0x00}, std::byte{0x00},
        std::byte{0x90}, std::byte{0x00}, std::byte{0x00}, std::byte{0x00},
        std::byte{0x3f}, std::byte{0x00}, std::byte{0x00}, std::byte{0x00},
        std::byte{0x03}, std::byte{0x00}, std::byte{0x00}, std::byte{0x00},
        std::byte{0x00}, std::byte{0x00}, std::byte{0x00}, std::byte{0x00},
        std::byte{0x03}, std::byte{0x00}, std::byte{0x00}, std::byte{0x00},
        std::byte{0x00}, std::byte{0x00}, std::byte{0x00}, std::byte{0x00},
        std::byte{0x00}, std::byte{0x00}, std::byte{0x01}, std::byte{0x00},
        std::byte{0x06}, std::byte{0x00}, std::byte{0x06}, std::byte{0x00},
        std::byte{0x06}, std::byte{0x00}, std::byte{0x00}, std::byte{0x00},
        std::byte{0x63}, std::byte{0x00}, std::byte{0x00}, std::byte{0x00},
        std::byte{0x00}, std::byte{0x00}, std::byte{0x00}, std::byte{0x00},
        std::byte{'d'}, std::byte{'c'}, std::byte{'v'}, std::byte{'c'},
        std::byte{'r'}, std::byte{'t'}, std::byte{'d'}, std::byte{'c'},
        std::byte{'v'}, std::byte{'c'}, std::byte{'r'}, std::byte{'t'},
        std::byte{'d'}, std::byte{'c'}, std::byte{'v'}, std::byte{'c'},
        std::byte{'r'}, std::byte{'t'},
        std::byte{0x01}, std::byte{0x00},
        std::byte{0x01}, std::byte{0x00},
        std::byte{0x01}, std::byte{0x00}, std::byte{0x00}, std::byte{0x00},
        std::byte{0x01}, std::byte{0x00}, std::byte{0x00}, std::byte{0x00},
        std::byte{0x00}, std::byte{0x00}, std::byte{0x00}, std::byte{0x00},
        std::byte{0x01}};
    expect(std::equal(
               wire.value().begin(), wire.value().end(), expected_v2.begin(), expected_v2.end()),
           "v2 wire bytes match the fixed golden vector");

    auto decoded = nvcr::AccessUnitIO::deserialize(wire.value());
    expect(decoded.has_value(), "v2 access unit deserializes");
}

void malformed_and_bounds() {
    const auto wire = golden_v1_access_unit();
    if (wire.empty()) return;

    for (std::size_t size = 0; size < wire.size(); ++size) {
        auto sliced = std::span<const std::byte>(wire.data(), size);
        auto parsed = nvcr::AccessUnitIO::deserialize(sliced);
        if (size < 32) {
            expect(!parsed.has_value(), "truncated header is rejected");
        }
    }

    auto oversized = wire;
    if (oversized.size() > 24) {
        for (std::size_t i = 24; i < 32 && i < oversized.size(); ++i) {
            oversized[i] = std::byte{0xff};
        }
        expect(!nvcr::AccessUnitIO::deserialize(oversized).has_value(),
               "oversized payload length is rejected");
    }
}

void compact_unit() {
    const nvcr::AccessUnit sequence{
        "dcvcrt", 176, 144, 32, nvcr::FrameType::intra, true, {std::byte{1}}};
    const nvcr::AccessUnit unit{
        "dcvcrt", 176, 144, 40, nvcr::FrameType::predicted, false,
        {std::byte{0x02}, std::byte{0xAA}}};
    auto wire = nvcr::AccessUnitIO::serialize_compact(unit);
    const std::vector<std::byte> expected{
        std::byte{0xC3}, std::byte{40}, std::byte{0x02}, std::byte{0xAA}};
    expect(wire && wire.value() == expected, "compact unit matches the fixed golden vector");
    if (!wire) return;
    expect(nvcr::AccessUnitIO::is_compact(wire.value()) &&
               !nvcr::AccessUnitIO::has_magic(wire.value()) &&
               !nvcr::AccessUnitIO::is_compact(golden_v1_access_unit()),
           "compact and full units are told apart by their first byte");
    auto parsed = nvcr::AccessUnitIO::deserialize_compact(wire.value(), sequence);
    expect(parsed && parsed.value().model_id == "dcvcrt" && parsed.value().width == 176 &&
               parsed.value().height == 144 && parsed.value().qp == 40 &&
               parsed.value().frame_type == nvcr::FrameType::predicted &&
               !parsed.value().reset_state && parsed.value().payload == unit.payload,
           "compact unit inherits identity and dimensions from its sequence");
    expect(!nvcr::AccessUnitIO::serialize_compact(sequence), "intra units have no compact form");
    expect(!nvcr::AccessUnitIO::deserialize(wire.value()), "a full-unit reader rejects a compact unit");
    for (std::size_t size = 0; size <= 2; ++size) {
        expect(!nvcr::AccessUnitIO::deserialize_compact(
                   std::span(wire.value()).first(size), sequence),
               "truncated compact unit is rejected");
    }
    wire.value()[1] = std::byte{72};
    expect(!nvcr::AccessUnitIO::deserialize_compact(wire.value(), sequence),
           "compact unit QP is bounded");

    // With the unit it builds on: three more bytes, both numbers modulo 65536.
    auto numbered = unit;
    numbered.decode_order_index = 0x1012C;
    numbered.dependencies = {0x1012A};
    wire = nvcr::AccessUnitIO::serialize_compact(numbered);
    const std::vector<std::byte> with_numbers{
        std::byte{0xC3}, std::byte{0x80 | 40}, std::byte{0x2C}, std::byte{1}, std::byte{2}, std::byte{0x02}, std::byte{0xAA}};
    expect(wire && wire.value() == with_numbers, "numbered compact unit matches the fixed golden vector");
    if (!wire) return;
    parsed = nvcr::AccessUnitIO::deserialize_compact(wire.value(), sequence);
    expect(parsed && parsed.value().qp == 40 && parsed.value().decode_order_index == 0x12C &&
               parsed.value().dependencies == std::vector<std::uint64_t>{0x12A} && parsed.value().payload == unit.payload,
           "and is read back");
    for (std::size_t size = 0; size <= 5; ++size) {
        expect(!nvcr::AccessUnitIO::deserialize_compact(std::span(wire.value()).first(size), sequence),
               "truncated numbered unit is rejected");
    }
    wire.value()[2] = std::byte{1};  // builds on unit 65535 of the round before
    wire.value()[3] = std::byte{0};
    parsed = nvcr::AccessUnitIO::deserialize_compact(wire.value(), sequence);
    expect(parsed && parsed.value().dependencies == std::vector<std::uint64_t>{65535}, "numbers start over after 65535");
    wire.value()[4] = std::byte{0};
    expect(!nvcr::AccessUnitIO::deserialize_compact(wire.value(), sequence), "a unit cannot build on itself");
    for (const std::uint64_t other : {0x1012CU, 0x1002CU, 0x1012DU}) {
        numbered.dependencies = {other};
        expect(!nvcr::AccessUnitIO::serialize_compact(numbered), "or on one more than 255 units back, or on a later one");
    }
    auto random_access = sequence;
    expect(nvcr::kept_states(random_access) == 0, "a unit without a configuration keeps no states");
    random_access.sections = {{2, 1, 0, {std::byte{16}}}};
    expect(nvcr::kept_states(random_access) == 16, "the configuration says how many the encoder keeps");
    random_access.sections[0].payload.push_back(std::byte{0});
    expect(nvcr::kept_states(random_access) == 0, "another configuration is not read");

    numbered.dependencies = {299, 298};
    expect(!nvcr::AccessUnitIO::serialize_compact(numbered), "or on two");
}

std::string file_v1(const std::vector<nvcr::Packet>& packets) {
    std::string file("NVCS\1\0\0\0", 8);
    for (const auto& packet : packets) {
        auto wire = nvcr::PacketIO::serialize(packet);
        if (!wire) return {};
        for (unsigned shift = 0; shift < 64U; shift += 8U) {
            file.push_back(static_cast<char>((wire.value().size() >> shift) & 0xffU));
        }
        file.append(reinterpret_cast<const char*>(wire.value().data()), wire.value().size());
    }
    return file;
}

void sequence_seek() {
    // 40 packets 10 ms apart, of growing size, with keyframes at 50, 120 and 300 ms.
    std::vector<nvcr::Packet> packets;
    std::ostringstream output;
    nvcr::SequenceWriter writer(output);
    expect(writer.write_header(), "sequence header is written");
    for (std::size_t index = 0; index < 40; ++index) {
        const bool keyframe = index == 5 || index == 12 || index == 30;
        packets.emplace_back(
            std::vector<std::byte>(1 + index * 20, static_cast<std::byte>(index)),
            nvcr::Timestamp{static_cast<std::int64_t>(index) * 10'000},
            keyframe ? nvcr::FrameType::intra : nvcr::FrameType::predicted);
        expect(writer.write(packets.back()).has_value(), "sequence record is written");
    }
    const auto v2 = output.str();
    // Forwards, backwards, before the first keyframe, on one, just before one, and after the end.
    constexpr std::array<std::pair<std::int64_t, std::size_t>, 6> seeks{
        {{130'000, 12}, {60'000, 5}, {0, 5}, {300'000, 30}, {299'999, 12}, {900'000, 30}}};
    for (const auto& file : {v2, file_v1(packets)}) {
        std::istringstream input(file);
        nvcr::SequenceReader reader(input);
        expect(reader.read_header(), "sequence header is accepted");
        for (const auto& [time, first] : seeks) {
            expect(reader.seek(nvcr::Timestamp{time}), "a recording with keyframes can seek");
            for (std::size_t index = first; index < packets.size(); ++index) {
                auto read = reader.read();
                expect(read && read.value() && read.value()->timestamp() == packets[index].timestamp() &&
                           std::ranges::equal(read.value()->data(), packets[index].data()),
                       "packets go on in order after a seek");
            }
            auto end = reader.read();
            expect(end && !end.value(), "the end stays clean after a seek");
        }
        reader.rewind();
        auto read = reader.read();
        expect(read && read.value() && read.value()->timestamp() == nvcr::Timestamp{0},
               "rewind goes to the first packet");
    }

    // Times that go back: the answer does not depend on how much was read before.
    std::ostringstream back;
    nvcr::SequenceWriter again(back);
    expect(again.write_header(), "sequence header is written");
    for (const auto& [time, type] : {std::pair{0, nvcr::FrameType::intra}, {200, nvcr::FrameType::predicted},
                                     {100, nvcr::FrameType::intra}, {300, nvcr::FrameType::predicted}}) {
        expect(again.write({{std::byte{1}}, nvcr::Timestamp{time}, type}).has_value(), "sequence record is written");
    }
    std::istringstream steps(back.str());
    nvcr::SequenceReader jumpy(steps);
    expect(jumpy.read_header(), "sequence header is accepted");
    for (const auto& [time, first] : {std::pair{150, 0}, {250, 100}, {150, 0}}) {
        expect(jumpy.seek(nvcr::Timestamp{time}), "a recording with keyframes can seek");
        auto packet = jumpy.read();
        expect(packet && packet.value() && packet.value()->timestamp() == nvcr::Timestamp{first},
               "a seek finds where the times first pass");
    }

    std::istringstream cut(v2.substr(0, v2.size() - 1));
    nvcr::SequenceReader reader(cut);
    expect(reader.read_header() && reader.seek(nvcr::Timestamp{900'000}), "a recording that was cut off can seek");
    auto read = reader.read();
    expect(read && read.value() && read.value()->timestamp() == nvcr::Timestamp{300'000},
           "the last whole keyframe of a cut recording is found");
    std::istringstream empty(v2.substr(0, 8));
    nvcr::SequenceReader none(empty);
    expect(none.read_header() && !none.seek(nvcr::Timestamp{0}), "without a keyframe there is nowhere to seek");
}

void sequence_file() {
    // Regular and irregular periods, a step back, and the extremes of the type.
    std::vector<nvcr::Packet> packets;
    for (const std::int64_t time : {std::int64_t{0}, std::int64_t{16'667}, std::int64_t{33'333},
                                    std::int64_t{50'000}, std::int64_t{49'000},
                                    std::numeric_limits<std::int64_t>::max(),
                                    std::numeric_limits<std::int64_t>::min()}) {
        packets.emplace_back(
            std::vector<std::byte>(packets.size() == 1 ? 300 : 3, std::byte{0x5A}),
            nvcr::Timestamp{time},
            packets.empty() ? nvcr::FrameType::intra : nvcr::FrameType::predicted);
    }
    std::ostringstream output;
    nvcr::SequenceWriter writer(output);
    expect(writer.write_header(), "sequence header is written");
    std::vector<std::size_t> ends;
    for (const auto& packet : packets) {
        expect(writer.write(packet).has_value(), "sequence record is written");
        ends.push_back(output.str().size());
    }
    const auto v2 = output.str();
    expect(ends[0] == 8 + 3 + 3 && ends[3] - ends[2] == 3 + 3,
           "a record at a constant period costs a size, a type and one timestamp byte");

    for (const auto& file : {v2, file_v1(packets)}) {
        std::istringstream input(file);
        nvcr::SequenceReader reader(input);
        expect(reader.read_header(), "sequence header is accepted");
        for (int pass = 0; pass < 2; ++pass) {
            for (const auto& packet : packets) {
                auto read = reader.read();
                expect(read && read.value() && read.value()->timestamp() == packet.timestamp() &&
                           read.value()->frame_type() == packet.frame_type() &&
                           std::ranges::equal(read.value()->data(), packet.data()),
                       "sequence record round-trips");
            }
            auto end = reader.read();
            expect(end && !end.value(), "sequence ends cleanly after its last record");
            reader.rewind();
        }
    }
    for (std::size_t size = 9; size < ends[1]; ++size) {
        std::istringstream input(v2.substr(0, size));
        nvcr::SequenceReader reader(input);
        expect(reader.read_header(), "truncated file keeps its header");
        auto read = reader.read();
        if (size > ends[0]) read = reader.read();
        expect(size == ends[0] || !read, "truncated record is rejected");
    }
    for (const auto& bad : {std::string("NVCS\3\0\0\0", 8), std::string("NVCS\2\0\1\0", 8),
                            std::string("NVCS\2", 5)}) {
        std::istringstream input(bad);
        expect(!nvcr::SequenceReader(input).read_header(), "unknown sequence header is rejected");
    }
    const std::string header("NVCS\2\0\0\0", 8);
    for (const auto& bad : {header + std::string(10, '\xff') + '\1',       // size over 64 bits
                            header + std::string("\3\2\0abc", 6),          // unknown frame type
                            header + std::string("\0\0\0", 3),             // empty packet
                            header + "\xff\xff\xff\xff\x7f" + std::string(8, '\0')}) {  // over the limit
        std::istringstream input(bad);
        nvcr::SequenceReader reader(input);
        expect(reader.read_header() && !reader.read(), "malformed record is rejected");
    }
    nvcr::Packet tagged({std::byte{1}}, nvcr::Timestamp{0}, nvcr::FrameType::intra, {{"key", "value"}});
    expect(!writer.write(tagged), "packet metadata is refused, not dropped");
}

// The bytes that stand in files: they must stay as they are.
void stream_header() {
    nvcr::StreamHeader header{"dcvc-rt", "dcvc-rt.v1", "dcvcrt", {"nvcr.fx.v1", {}}};
    header.numerics.program_set_digest.fill(std::byte{0xAB});
    const std::string text = std::string("\1\7dcvc-rt\12dcvc-rt.v1\6dcvcrt\12nvcr.fx.v1") + std::string(32, '\xAB');
    const auto written = nvcr::StreamHeaderIO::serialize(header);
    expect(written && std::ranges::equal(written.value(), std::as_bytes(std::span(text))), "the stream header keeps its bytes");
    if (!written) return;
    auto bytes = written.value();
    for (std::size_t size = 0; size < bytes.size(); ++size) {
        const auto cut = nvcr::StreamHeaderIO::deserialize(std::span(bytes).first(size));
        expect(!cut && cut.error().code() == nvcr::ErrorCode::malformed_bitstream, "a cut stream header is malformed");
    }
    bytes.push_back(std::byte{7});
    const auto extended = nvcr::StreamHeaderIO::deserialize(bytes);
    expect(extended && extended.value() == header, "a reader ignores what a later version adds");
    bytes.front() = std::byte{2};
    const auto newer = nvcr::StreamHeaderIO::deserialize(bytes);
    expect(!newer && newer.error().code() == nvcr::ErrorCode::unsupported_format, "another version is not damage");

    auto unit = golden_v1_access_unit();
    unit[4] = std::byte{3};
    const auto later = nvcr::AccessUnitIO::deserialize(unit);
    expect(!later && later.error().code() == nvcr::ErrorCode::unsupported_format, "nor is a later access-unit version");
}

}  // namespace

int main() {
    stream_header();
    v1_roundtrip_and_prefix();
    v2_roundtrip_and_prefix();
    malformed_and_bounds();
    compact_unit();
    sequence_seek();
    sequence_file();
    if (failures == 0) {
        std::cout << "NVCR format contract tests passed\n";
    }
    return failures == 0 ? 0 : 1;
}
