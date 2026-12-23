#pragma once

// The CLI's development sequence file, `.nvcr` (docs/bitstream.md): writes
// NVCS version 2, reads versions 1 and 2.

#include <nvcr/nvcr.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <istream>
#include <optional>
#include <ostream>
#include <utility>
#include <vector>

namespace nvcr::cli {

inline constexpr std::uint64_t maximum_record_bytes = 65U * 1024U * 1024U;

inline Error sequence_error(const char* message) {
    return Error(ErrorCode::malformed_bitstream, message, "cli.sequence");
}

// Timestamps are stored as the change of the frame period, which is zero or
// one microsecond at a constant frame rate. Wrap-around is intended.
struct TimestampPredictor final {
    std::uint64_t timestamp{};
    std::uint64_t period{};

    std::uint64_t encode(std::uint64_t value) {
        const auto change = value - timestamp - period;
        accept(value);
        return (change << 1U) ^ (0U - (change >> 63U));
    }
    std::uint64_t decode(std::uint64_t coded) {
        const auto value = timestamp + period + ((coded >> 1U) ^ (0U - (coded & 1U)));
        accept(value);
        return value;
    }

private:
    void accept(std::uint64_t value) {
        period = value - timestamp;
        timestamp = value;
    }
};

class SequenceWriter final {
public:
    explicit SequenceWriter(std::ostream& output) : output_(output) {}

    [[nodiscard]] bool write_header() {
        output_.write("NVCS\2\0\0\0", 8);
        return static_cast<bool>(output_);
    }

    [[nodiscard]] Result<void> write(const Packet& packet) {
        if (!packet.metadata().empty()) {
            return Error(ErrorCode::invalid_argument,
                         "sequence files do not carry packet metadata", "cli.sequence");
        }
        write_varint(packet.size());
        output_.put(static_cast<char>(packet.frame_type()));
        write_varint(times_.encode(static_cast<std::uint64_t>(packet.timestamp().count())));
        output_.write(reinterpret_cast<const char*>(packet.data().data()),
                      static_cast<std::streamsize>(packet.size()));
        if (!output_) return Error(ErrorCode::io_error, "failed writing access unit", "cli.sequence");
        return {};
    }

private:
    void write_varint(std::uint64_t value) {
        for (; value >= 0x80U; value >>= 7U) output_.put(static_cast<char>(value | 0x80U));
        output_.put(static_cast<char>(value));
    }

    std::ostream& output_;
    TimestampPredictor times_;
};

class SequenceReader final {
public:
    explicit SequenceReader(std::istream& input) : input_(input) {}

    [[nodiscard]] bool read_header() {
        std::array<char, 8> header{};
        input_.read(header.data(), header.size());
        version_ = header[4];
        return input_ && (version_ == 1 || version_ == 2) &&
            header == std::array<char, 8>{'N', 'V', 'C', 'S', header[4], 0, 0, 0};
    }

    // Back to the first packet, after a successful read_header().
    void rewind() {
        input_.clear();
        input_.seekg(8);
        times_ = {};
    }

    // The next packet, or nullopt at a clean end of the file.
    [[nodiscard]] Result<std::optional<Packet>> read() {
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
        const auto timestamp = times_.decode(read_varint());
        if (!input_ || frame_type > static_cast<std::uint64_t>(FrameType::predicted)) {
            return sequence_error("malformed or truncated record header");
        }
        auto bytes = read_bytes(size);
        if (!bytes) return bytes.error();
        return std::optional<Packet>(Packet(
            std::move(bytes.value()), Timestamp(static_cast<std::int64_t>(timestamp)),
            static_cast<FrameType>(frame_type)));
    }

private:
    std::uint64_t read_byte() { return static_cast<unsigned char>(input_.get()); }

    // A value over 64 bits fails the stream, like a truncated one.
    std::uint64_t read_varint() {
        std::uint64_t value = 0;
        for (unsigned shift = 0; shift < 64U; shift += 7U) {
            const auto byte = read_byte();
            value |= (byte & 0x7FU) << shift;
            if ((byte & 0x80U) == 0U && (shift < 63U || byte <= 1U)) return value;
        }
        input_.setstate(std::ios::failbit);
        return value;
    }

    [[nodiscard]] Result<std::vector<std::byte>> read_bytes(std::uint64_t size) {
        if (!input_ || size == 0 || size > maximum_record_bytes) {
            return sequence_error("malformed or truncated record size");
        }
        std::vector<std::byte> bytes(static_cast<std::size_t>(size));
        input_.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size));
        if (!input_) return sequence_error("truncated record");
        return bytes;
    }

    std::istream& input_;
    char version_{};
    TimestampPredictor times_;
};

}  // namespace nvcr::cli
