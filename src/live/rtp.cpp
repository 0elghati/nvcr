#include "rtp.hpp"

#include <algorithm>

namespace nvcr::live::rtp {
namespace {

constexpr std::uint8_t version = 0x80;  // 2, in the two highest bits
constexpr std::uint8_t media_type = 96;
constexpr std::uint8_t redundant_type = 97;
constexpr std::uint8_t goodbye = 203;
constexpr std::uint8_t transport_feedback = 205;
constexpr std::uint8_t payload_feedback = 206;
constexpr std::uint8_t arrivals = 11;          // of transport feedback
constexpr std::uint8_t picture_lost = 1;       // of payload feedback
constexpr std::uint8_t picture_selection = 3;  // likewise
constexpr std::uint8_t first_flag = 0x80;
constexpr std::uint8_t keyframe_flag = 0x40;
constexpr std::uint8_t repair_flag = 0x20;
constexpr std::uint8_t last_flag = 0x01;  // in a block, where there is no marker
constexpr std::uint16_t arrived_flag = 0x8000;

void put(Bytes& out, std::uint64_t value, int bytes) {
    for (int shift = 8 * (bytes - 1); shift >= 0; shift -= 8) out.push_back(static_cast<std::byte>(value >> shift));
}

std::uint32_t get(View in, std::size_t at, int bytes) {
    std::uint32_t value = 0;
    for (int index = 0; index < bytes; ++index) {
        value = value << 8U | std::to_integer<std::uint32_t>(in[at + static_cast<std::size_t>(index)]);
    }
    return value;
}

// One RTCP packet. Its body fills whole words of 32 bits; there is no receiver identity, since a link has one receiver.
void put_rtcp(Bytes& out, std::uint8_t format, std::uint8_t type, std::uint32_t source, const Bytes& body) {
    put(out, version | format, 1);
    put(out, type, 1);
    put(out, 2 + body.size() / 4, 2);
    put(out, 0, 4);
    put(out, source, 4);
    out.insert(out.end(), body.begin(), body.end());
}

std::uint32_t flags_of(const Media& media) {
    return (media.first ? first_flag : 0U) | (media.keyframe ? keyframe_flag : 0U) | (media.repair ? repair_flag : 0U);
}

}  // namespace

Bytes write(const Media& media) {
    Bytes out;
    out.reserve(media_header_bytes + media.payload.size());
    put(out, version, 1);
    put(out, (media.last ? 0x80U : 0U) | media_type, 1);
    put(out, media.number, 2);
    put(out, media.time, 4);
    put(out, media.source, 4);
    put(out, flags_of(media), 1);
    put(out, media.round_trip, 1);
    out.insert(out.end(), media.payload.begin(), media.payload.end());
    return out;
}

std::optional<Media> read_media(View in) {
    // Senders here use no padding, extension or list of contributors.
    if (in.size() <= media_header_bytes || get(in, 0, 1) != version || (get(in, 1, 1) & 0x7FU) != media_type) return {};
    const auto flags = get(in, 12, 1);
    if ((flags & ~std::uint32_t{first_flag | keyframe_flag | repair_flag}) != 0) return {};
    return Media{static_cast<std::uint16_t>(get(in, 2, 2)), get(in, 4, 4), get(in, 8, 4), (flags & first_flag) != 0,
                 (get(in, 1, 1) & 0x80U) != 0, (flags & keyframe_flag) != 0, (flags & repair_flag) != 0,
                 static_cast<std::uint8_t>(get(in, 13, 1)), in.subspan(media_header_bytes)};
}

Bytes write(const Redundant& redundant) {
    Bytes out;
    out.reserve(redundant_header_bytes + redundant.bytes.size());
    put(out, version, 1);
    put(out, redundant_type, 1);
    put(out, redundant.number, 2);
    put(out, redundant.time, 4);
    put(out, redundant.source + 1U, 4);
    put(out, redundant.first, 2);
    put(out, redundant.packets, 1);
    put(out, redundant.row, 1);
    out.insert(out.end(), redundant.bytes.begin(), redundant.bytes.end());
    return out;
}

std::optional<Redundant> read_redundant(View in) {
    if (in.size() <= redundant_header_bytes + block_header_bytes || get(in, 0, 1) != version ||
        get(in, 1, 1) != redundant_type) {
        return {};
    }
    return Redundant{static_cast<std::uint16_t>(get(in, 2, 2)), get(in, 4, 4), get(in, 8, 4) - 1U,
                     static_cast<std::uint16_t>(get(in, 12, 2)), static_cast<std::uint8_t>(get(in, 14, 1)),
                     static_cast<std::uint8_t>(get(in, 15, 1)), in.subspan(redundant_header_bytes)};
}

Bytes block(const Media& media) {
    Bytes out;
    out.reserve(block_header_bytes + media.payload.size());
    put(out, media.payload.size(), 2);
    put(out, flags_of(media) | (media.last ? last_flag : 0U), 1);
    out.insert(out.end(), media.payload.begin(), media.payload.end());
    return out;
}

std::optional<Media> read_block(View in) {
    if (in.size() <= block_header_bytes) return {};
    const auto size = get(in, 0, 2), flags = get(in, 2, 1);
    if (size == 0 || size > in.size() - block_header_bytes ||
        (flags & ~std::uint32_t{first_flag | keyframe_flag | repair_flag | last_flag}) != 0) {
        return {};
    }
    Media media;
    media.first = (flags & first_flag) != 0;
    media.last = (flags & last_flag) != 0;
    media.keyframe = (flags & keyframe_flag) != 0;
    media.repair = (flags & repair_flag) != 0;
    media.payload = in.subspan(block_header_bytes, size);
    return media;
}

Bytes write_goodbye(std::uint32_t source) {
    Bytes out;
    put(out, version | 1, 1);  // one source
    put(out, goodbye, 1);
    put(out, 1, 2);
    put(out, source, 4);
    return out;
}

std::optional<std::uint32_t> read_goodbye(View in) {
    if (in.size() != 8 || get(in, 0, 4) != (std::uint32_t{version | 1} << 24U | std::uint32_t{goodbye} << 16U | 1U)) return {};
    return get(in, 4, 4);
}

Bytes write(const Feedback& feedback) {
    Bytes out;
    if (feedback.report) {
        const auto& report = *feedback.report;
        const auto count = std::min(report.ages.size(), Report::most_packets);
        Bytes body;
        put(body, report.first, 2);
        put(body, count, 2);
        for (std::size_t index = 0; index < count; ++index) {
            const auto& age = report.ages[index];
            const auto known = age.value_or(std::uint16_t{0});
            put(body, age ? arrived_flag | (known == Report::restored ? known : std::min(known, Report::oldest)) : 0, 2);
        }
        if (count % 2 != 0) put(body, 0, 2);
        put(body, report.time, 4);
        put_rtcp(out, arrivals, transport_feedback, report.source, body);
    }
    if (feedback.request) {
        const auto& request = *feedback.request;
        Bytes body;
        if (request.decoded) {
            put(body, 0, 1);  // bits of padding at the end
            put(body, media_type, 1);
            put(body, *request.decoded, 2);
        }
        put_rtcp(out, request.decoded ? picture_selection : picture_lost, payload_feedback, request.source, body);
    }
    return out;
}

Feedback read_feedback(View in) {
    Feedback result;
    while (in.size() >= 12 && (get(in, 0, 1) & 0xE0U) == version) {
        const auto format = get(in, 0, 1) & 0x1FU, type = get(in, 1, 1);
        const auto bytes = 4 * (std::size_t{get(in, 2, 2)} + 1);
        if (bytes < 12 || bytes > in.size()) break;
        const auto source = get(in, 8, 4);
        const auto body = in.subspan(12, bytes - 12);
        in = in.subspan(bytes);
        if (type == transport_feedback && format == arrivals && body.size() >= 8) {
            const auto count = std::size_t{get(body, 2, 2)};
            if (count > Report::most_packets || body.size() != 8 + 4 * ((count + 1) / 2)) continue;
            Report report{source, static_cast<std::uint16_t>(get(body, 0, 2)), {}, get(body, body.size() - 4, 4)};
            for (std::size_t index = 0; index < count; ++index) {
                const auto entry = get(body, 4 + 2 * index, 2);
                if ((entry & arrived_flag) != 0) report.ages.emplace_back(static_cast<std::uint16_t>(entry & 0x1FFFU));
                else report.ages.emplace_back();
            }
            result.report = std::move(report);
        } else if (type == payload_feedback && format == picture_lost && body.empty()) {
            result.request = Request{source, {}};
        } else if (type == payload_feedback && format == picture_selection && body.size() == 4) {
            result.request = Request{source, static_cast<std::uint16_t>(get(body, 2, 2))};
        }
    }
    return result;
}

}  // namespace nvcr::live::rtp
