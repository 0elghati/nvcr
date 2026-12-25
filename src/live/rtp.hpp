#pragma once

// The packets of a live stream (docs/live.md): units in RTP (RFC 3550), and reports of what arrived (RFC 8888) and
// requests for a repair (RFC 4585) in RTCP. Readers take any bytes and return nothing for what they do not know.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <type_traits>
#include <vector>

namespace nvcr::live::rtp {

using Bytes = std::vector<std::byte>;
using View = std::span<const std::byte>;

// The number closest to `near` with these lowest bits.
template <class Low>
[[nodiscard]] std::uint64_t extend(std::uint64_t near, Low low) {
    const auto step = static_cast<std::make_signed_t<Low>>(static_cast<Low>(low - static_cast<Low>(near)));
    return near + static_cast<std::uint64_t>(std::int64_t{step});
}

inline constexpr std::size_t media_header_bytes = 14;  // RTP's twelve, the flags of the unit, and the round trip

// A part of a unit.
struct Media final {
    std::uint16_t number{};
    std::uint32_t time{};    // of the unit's first picture, in 1/90000 s
    std::uint32_t source{};
    bool first{};            // the part a unit starts with,
    bool last{};             // and ends with
    bool keyframe{};         // all parts of a unit say whether it is a keyframe,
    bool repair{};           // or builds on the unit named in a request
    std::uint8_t round_trip{};  // that the sender sees, in units of 4 ms; 0 before it knows, and at most 255
    View payload;
};
[[nodiscard]] Bytes write(const Media& media);
[[nodiscard]] std::optional<Media> read_media(View datagram);

// One of the redundant packets of a group of media packets with consecutive numbers (redundancy.hpp). They are a stream of
// their own, whose source is one higher.
struct Redundant final {
    std::uint16_t number{};  // of its own stream
    std::uint32_t time{};    // of the unit
    std::uint32_t source{};  // of the media
    std::uint16_t first{};   // number of the group's first packet,
    std::uint8_t packets{};  // and how many there are
    std::uint8_t row{};
    View bytes;
};
inline constexpr std::size_t redundant_header_bytes = 16;
[[nodiscard]] Bytes write(const Redundant& redundant);
[[nodiscard]] std::optional<Redundant> read_redundant(View datagram);

// What the redundant packets of a group protect of each of its packets: the length of its payload, its flags, and the
// payload.
inline constexpr std::size_t block_header_bytes = 3;
[[nodiscard]] Bytes block(const Media& media);
[[nodiscard]] std::optional<Media> read_block(View block);

// What arrived of a range of packets, and when, in 1/1024 s before the report; the report's own time is in 1/65536 s of
// the receiver's clock.
struct Report final {
    static constexpr std::size_t most_packets = 512;
    static constexpr std::uint16_t oldest = 0x1FFE;    // that long ago or more
    static constexpr std::uint16_t restored = 0x1FFF;  // lost, and computed from redundant packets

    std::uint32_t source{};
    std::uint16_t first{};
    std::vector<std::optional<std::uint16_t>> ages;
    std::uint32_t time{};
};

// The receiver cannot decode until a unit repairs it. `decoded` is the number of the last packet of the last unit it
// decoded; without one it needs a keyframe.
struct Request final {
    std::uint32_t source{};
    std::optional<std::uint16_t> decoded;
};

// The end of a stream.
[[nodiscard]] Bytes write_goodbye(std::uint32_t source);
[[nodiscard]] std::optional<std::uint32_t> read_goodbye(View datagram);

struct Feedback final {
    std::optional<Report> report;
    std::optional<Request> request;
};
[[nodiscard]] Bytes write(const Feedback& feedback);
[[nodiscard]] Feedback read_feedback(View datagram);

}  // namespace nvcr::live::rtp
