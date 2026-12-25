#pragma once

// Recordings: the access units of a stream with their times, in a `.nvcr` file.
// The format is NVCS (docs/bitstream.md). The writer writes version 2, the
// reader reads versions 1 and 2.

#include "nvcr/common/error.hpp"
#include "nvcr/runtime/packet.hpp"

#include <cstddef>
#include <cstdint>
#include <istream>
#include <optional>
#include <ostream>
#include <vector>

namespace nvcr {

namespace detail {

// Timestamps are stored as the change of the frame period, which is zero or
// one microsecond at a constant frame rate. Wrap-around is intended.
class TimestampPredictor final {
public:
    [[nodiscard]] std::uint64_t encode(std::uint64_t value) noexcept;
    [[nodiscard]] std::uint64_t decode(std::uint64_t coded) noexcept;

private:
    void accept(std::uint64_t value) noexcept;

    std::uint64_t timestamp_{};
    std::uint64_t period_{};
};

}  // namespace detail

// Writes to a stream that is open in binary mode and outlives the writer.
class SequenceWriter final {
public:
    explicit SequenceWriter(std::ostream& output) : output_(output) {}

    // Comes first.
    [[nodiscard]] bool write_header();
    // Refuses a packet with metadata: the file has no place for it.
    [[nodiscard]] Result<void> write(const Packet& packet);

private:
    void write_varint(std::uint64_t value);

    std::ostream& output_;
    detail::TimestampPredictor times_;
};

// Reads from a stream that is open in binary mode and outlives the reader.
class SequenceReader final {
public:
    static constexpr std::uint64_t maximum_record_bytes = 65U * 1024U * 1024U;

    explicit SequenceReader(std::istream& input) : input_(input) {}

    // Comes first. False if this is no recording, or one of a later version.
    [[nodiscard]] bool read_header();
    // The next packet, or nullopt at a clean end of the file.
    [[nodiscard]] Result<std::optional<Packet>> read();
    // Back to the first packet.
    void rewind();
    // Continues with the last keyframe that is not after this time, or with the
    // first one if all are. A decoder can start there after a reset. Should the
    // times of a file go back, what counts is where they first pass this one. False
    // if there is no keyframe, or if the stream cannot seek. The file is read only
    // as far as that takes, and only once.
    [[nodiscard]] bool seek(Timestamp time);

private:
    // Where a record starts, and what its timestamp builds on.
    struct Place final {
        std::uint64_t offset{8};
        detail::TimestampPredictor times;
    };
    struct Keyframe final {
        Place place;
        Timestamp latest;  // of all packets up to it
    };

    void go_to(const Place& place);
    [[nodiscard]] Result<std::optional<Packet>> read_record();
    [[nodiscard]] std::uint64_t read_byte();
    [[nodiscard]] std::uint64_t read_varint();
    [[nodiscard]] Result<std::vector<std::byte>> read_bytes(std::uint64_t size);

    std::istream& input_;
    char version_{};
    Place next_;
    // The part of the file that was read so far: where it ends, the latest time in
    // it, and its keyframes.
    Place known_;
    Timestamp latest_{Timestamp::min()};
    std::vector<Keyframe> keyframes_;
};

}  // namespace nvcr
