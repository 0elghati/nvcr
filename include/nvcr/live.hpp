#pragma once

// A live stream over a link that loses, delays and reorders datagrams, such as UDP over radio.
//
// The Sender cuts an encoder's units into RTP packets, sends again what the link lost, and steers the encoder: its bit
// rate follows the link, and after a unit that the receiver gave up, the next one repairs the picture. That one builds
// on the last state the receiver has, or is a keyframe if the encoder keeps no earlier states. The Receiver puts units
// together, in order, for a decoder, and tells the sender what arrived. docs/live.md has a complete loop and the packets.
//
// Neither opens a socket nor reads a clock. The application moves the datagrams, one receiver to a sender, and says what
// time it is. Every call can come from any thread. There is no encryption: use a protected channel such as a VPN.

#include "nvcr/common/error.hpp"
#include "nvcr/runtime/packet.hpp"
#include "nvcr/runtime/runtime.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace nvcr::live {

// Of one steady clock on each side; the two need not agree.
using Time = std::chrono::steady_clock::time_point;
using Datagram = std::vector<std::byte>;

struct SenderOptions final {
    std::uint64_t bits_per_second{1'000'000};  // to begin with; then it follows the link within these limits
    std::uint64_t least_bits_per_second{100'000};
    std::uint64_t most_bits_per_second{8'000'000};
    std::size_t datagram_bytes{1200};  // at most, without the headers of IP and UDP
};

struct SenderStatistics final {
    std::uint64_t bits_per_second{};         // what the link seems to carry
    std::chrono::microseconds round_trip{};  // 0 until the first report
    std::uint64_t packets{};                 // sent, without those sent again
    std::uint64_t packets_lost{};
    std::uint64_t repairs{};    // units that build on the receiver's last state
    std::uint64_t keyframes{};  // the first one included
};

class Sender final {
public:
    explicit Sender(const SenderOptions& options = {});
    ~Sender();
    Sender(Sender&&) noexcept;
    Sender& operator=(Sender&&) noexcept;

    // Before each picture: passes on to the encoder what the receiver and the link ask for. False if the link is too far
    // behind to take another picture; then leave this one out.
    [[nodiscard]] Result<bool> steer(Runtime& encoder);
    // A unit that came out of the encoder.
    void send(const Packet& unit);
    // A datagram that came from the receiver.
    void receive(std::span<const std::byte> datagram, Time now);
    // The next datagram for the receiver, if one is due. They are spread over time, so that short queues on the way can
    // hold them.
    [[nodiscard]] std::optional<Datagram> next(Time now);
    // When next() has the next one, if there is one waiting.
    [[nodiscard]] std::optional<Time> due() const;
    // What tells the receiver that the stream has ended and the link has not failed. Send it a few times, once the
    // receiver had the time to ask for what it missed.
    [[nodiscard]] Datagram goodbye() const;
    [[nodiscard]] SenderStatistics statistics() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct ReceiverOptions final {
    // How long to wait at most for a packet that is sent again, before the unit is given up and repaired. The receiver
    // waits less once it knows how long that takes. More than the round trip, or it never comes in time.
    std::chrono::milliseconds patience{250};
    // A decoder further behind the newest unit than this skips what is between, by a repair.
    std::chrono::milliseconds most_behind{250};
};

struct ReceiverStatistics final {
    std::uint64_t packets{};
    std::uint64_t units{};         // decoded
    std::uint64_t units_failed{};  // that the decoder refused
    std::uint64_t interruptions{}; // times that the receiver had to ask for a repair or a keyframe
};

class Receiver final {
public:
    explicit Receiver(const ReceiverOptions& options = {});
    ~Receiver();
    Receiver(Receiver&&) noexcept;
    Receiver& operator=(Receiver&&) noexcept;

    // A datagram that came from the sender.
    void receive(std::span<const std::byte> datagram, Time now);
    // The next unit for the decoder, once it is complete. The first is a keyframe. Say with decoded() whether the
    // decoder took it; until then there is no other.
    [[nodiscard]] std::optional<Packet> unit(Time now);
    void decoded(bool taken, Time now);
    // The next datagram for the sender, if one is due.
    [[nodiscard]] std::optional<Datagram> next(Time now);
    // When unit() or next() can have something, even if nothing more arrives.
    [[nodiscard]] std::optional<Time> due() const;
    // Whether the sender said that the stream has ended. Ask when there is no unit left.
    [[nodiscard]] bool ended() const;
    [[nodiscard]] ReceiverStatistics statistics() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace nvcr::live
