#include "nvcr/bitstream/stream_header.hpp"

#include <algorithm>
#include <string_view>

namespace nvcr {
namespace {

constexpr std::size_t maximum_id_bytes = 128;
constexpr std::size_t digest_bytes = 32;

bool valid_id(std::string_view id) {
    return !id.empty() && id.size() <= maximum_id_bytes &&
        std::ranges::all_of(id, [](char c) { return c > ' ' && c <= '~'; });
}

Error malformed(const char* message) { return Error(ErrorCode::malformed_bitstream, message, "stream-header"); }

}  // namespace

Result<std::vector<std::byte>> StreamHeaderIO::serialize(const StreamHeader& header) {
    std::vector<std::byte> bytes{format_version};
    for (const std::string_view id : {std::string_view(header.codec_id), std::string_view(header.codec_profile_id),
                                      std::string_view(header.model_id)}) {
        if (!valid_id(id)) return Error(ErrorCode::invalid_argument, "a stream header needs valid ids", "stream-header");
        bytes.push_back(static_cast<std::byte>(id.size()));
        for (const char character : id) bytes.push_back(static_cast<std::byte>(character));
    }
    const auto numerics = NumericsIdentityIO::serialize(header.numerics);
    if (!numerics) return numerics.error();
    bytes.insert(bytes.end(), numerics.value().begin(), numerics.value().end());
    return bytes;
}

Result<StreamHeader> StreamHeaderIO::deserialize(std::span<const std::byte> bytes) {
    if (bytes.empty()) return malformed("the stream header is empty");
    if (bytes.front() != format_version) {
        return Error(ErrorCode::unsupported_format,
                     "stream header version " + std::to_string(std::to_integer<int>(bytes.front())), "stream-header");
    }
    bytes = bytes.subspan(1);
    StreamHeader header;
    for (auto* id : {&header.codec_id, &header.codec_profile_id, &header.model_id}) {
        const auto length = bytes.empty() ? 0U : std::to_integer<std::size_t>(bytes.front());
        if (length == 0U || bytes.size() < 1U + length) return malformed("the stream header is truncated");
        for (const auto byte : bytes.subspan(1, length)) id->push_back(static_cast<char>(byte));
        if (!valid_id(*id)) return malformed("the stream header has an invalid id");
        bytes = bytes.subspan(1U + length);
    }
    const auto length = bytes.empty() ? 0U : 1U + std::to_integer<std::size_t>(bytes.front()) + digest_bytes;
    if (length == 0U || bytes.size() < length) return malformed("the stream header is truncated");
    auto numerics = NumericsIdentityIO::deserialize(bytes.first(length));
    if (!numerics) return numerics.error();
    header.numerics = std::move(numerics.value());
    return header;
}

}  // namespace nvcr
