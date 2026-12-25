#include "nvcr/bitstream/sequence_file.hpp"

#include "nvcr/bitstream/packet_io.hpp"

#include <algorithm>
#include <array>
#include <utility>

namespace nvcr {
namespace {

Error sequence_error(const char* message) {
    return Error(ErrorCode::malformed_bitstream, message, "sequence");
}

}  // namespace

namespace detail {

std::uint64_t TimestampPredictor::encode(std::uint64_t value) noexcept {
    const auto change = value - timestamp_ - period_;
    accept(value);
    return (change << 1U) ^ (0U - (change >> 63U));
}

std::uint64_t TimestampPredictor::decode(std::uint64_t coded) noexcept {
    const auto value = timestamp_ + period_ + ((coded >> 1U) ^ (0U - (coded & 1U)));
    accept(value);
    return value;
}

void TimestampPredictor::accept(std::uint64_t value) noexcept {
    period_ = value - timestamp_;
    timestamp_ = value;
}

}  // namespace detail

bool SequenceWriter::write_header() {
    output_.write("NVCS\2\0\0\0", 8);
    return static_cast<bool>(output_);
}

Result<void> SequenceWriter::write(const Packet& packet) {
    if (!packet.metadata().empty()) {
        return Error(ErrorCode::invalid_argument, "sequence files do not carry packet metadata", "sequence");
    }
    write_varint(packet.size());
    output_.put(static_cast<char>(packet.frame_type()));
    write_varint(times_.encode(static_cast<std::uint64_t>(packet.timestamp().count())));
    output_.write(reinterpret_cast<const char*>(packet.data().data()), static_cast<std::streamsize>(packet.size()));
    if (!output_) return Error(ErrorCode::io_error, "failed writing access unit", "sequence");
    return {};
}

void SequenceWriter::write_varint(std::uint64_t value) {
    for (; value >= 0x80U; value >>= 7U) output_.put(static_cast<char>(value | 0x80U));
    output_.put(static_cast<char>(value));
}

bool SequenceReader::read_header() {
    std::array<char, 8> header{};
    input_.read(header.data(), header.size());
    version_ = header[4];
    return input_ && (version_ == 1 || version_ == 2) &&
        header == std::array<char, 8>{'N', 'V', 'C', 'S', header[4], 0, 0, 0};
}

Result<std::optional<Packet>> SequenceReader::read() {
    const Place place = next_;
    auto packet = read_record();
    if (packet && packet.value() && place.offset == known_.offset) {
        known_ = next_;
        latest_ = std::max(latest_, packet.value()->timestamp());
        if (packet.value()->frame_type() == FrameType::intra) keyframes_.push_back({place, latest_});
    }
    return packet;
}

void SequenceReader::rewind() { go_to({}); }

bool SequenceReader::seek(Timestamp time) {
    go_to(known_);
    while (latest_ <= time || keyframes_.empty()) {
        const auto packet = read();
        if (!packet || !packet.value()) break;
    }
    if (keyframes_.empty()) return false;
    const auto last = std::find_if(keyframes_.rbegin(), keyframes_.rend(),
                                   [&](const Keyframe& keyframe) { return keyframe.latest <= time; });
    go_to(last == keyframes_.rend() ? keyframes_.front().place : last->place);
    return static_cast<bool>(input_);
}

void SequenceReader::go_to(const Place& place) {
    input_.clear();
    input_.seekg(static_cast<std::streamoff>(place.offset));
    next_ = place;
}

Result<std::optional<Packet>> SequenceReader::read_record() {
    if (input_.peek() == std::istream::traits_type::eof()) return std::optional<Packet>{};
    std::uint64_t size = 0;
    if (version_ == 1) {
        for (unsigned shift = 0; shift < 64U; shift += 8U) size |= read_byte() << shift;
        auto bytes = read_bytes(size);
        if (!bytes) return bytes.error();
        auto packet = PacketIO::deserialize(bytes.value());
        if (!packet) return packet.error();
        return std::optional<Packet>(std::move(packet.value()));
    }
    size = read_varint();
    const auto frame_type = read_byte();
    const auto timestamp = next_.times.decode(read_varint());
    if (!input_ || frame_type > static_cast<std::uint64_t>(FrameType::predicted)) {
        return sequence_error("malformed or truncated record header");
    }
    auto bytes = read_bytes(size);
    if (!bytes) return bytes.error();
    return std::optional<Packet>(Packet(
        std::move(bytes.value()), Timestamp(static_cast<std::int64_t>(timestamp)), static_cast<FrameType>(frame_type)));
}

std::uint64_t SequenceReader::read_byte() {
    ++next_.offset;
    return static_cast<unsigned char>(input_.get());
}

// A value over 64 bits fails the stream, like a truncated one.
std::uint64_t SequenceReader::read_varint() {
    std::uint64_t value = 0;
    for (unsigned shift = 0; shift < 64U; shift += 7U) {
        const auto byte = read_byte();
        value |= (byte & 0x7FU) << shift;
        if ((byte & 0x80U) == 0U && (shift < 63U || byte <= 1U)) return value;
    }
    input_.setstate(std::ios::failbit);
    return value;
}

Result<std::vector<std::byte>> SequenceReader::read_bytes(std::uint64_t size) {
    if (!input_ || size == 0 || size > maximum_record_bytes) {
        return sequence_error("malformed or truncated record size");
    }
    std::vector<std::byte> bytes(static_cast<std::size_t>(size));
    input_.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size));
    if (!input_) return sequence_error("truncated record");
    next_.offset += size;
    return bytes;
}

}  // namespace nvcr
