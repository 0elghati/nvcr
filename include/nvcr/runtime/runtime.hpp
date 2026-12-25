#pragma once

#include "nvcr/codec/backend.hpp"
#include "nvcr/codec/session.hpp"
#include "nvcr/common/error.hpp"
#include "nvcr/configuration/configuration.hpp"
#include "nvcr/runtime/frame.hpp"
#include "nvcr/runtime/packet.hpp"
#include "nvcr/statistics/statistics.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace nvcr {

enum class RuntimeState {
    initializing,
    ready,
    failed,
    stopped,
};

// Runtime is a thin facade over the encoder and decoder sessions created by the
// selected codec adapter. Calls are serialized by an internal mutex. The
// direction-specific lifecycle methods preserve independent flush/reset;
// Runtime's interface overrides remain shared compatibility operations.
class Runtime final : public IEncoderSession, public IDecoderSession {
public:
    ~Runtime() override;
    Runtime(Runtime&&) noexcept;
    Runtime& operator=(Runtime&&) noexcept;
    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;

    // Selects the registered codec and provider named by configuration, then
    // composes their adapter and provider session into a runtime.
    [[nodiscard]] static Result<Runtime> create(RuntimeConfiguration configuration);

    // Low-level construction seam for tests and callers supplying sessions.
    [[nodiscard]] static Result<Runtime> create(
        RuntimeConfiguration configuration,
        codec::Sessions sessions);
    // 1.0.x low-level construction seam retained for rebuilt clients.
    [[nodiscard]] static Result<Runtime> create(
        RuntimeConfiguration configuration,
        codec::Components components);

    // IEncoderSession
    [[nodiscard]] Result<void> send_frame(const Frame& frame) override;
    [[nodiscard]] Result<Packet> receive_access_unit() override;
    [[nodiscard]] Result<void> flush() override;
    [[nodiscard]] Result<void> reset() override;

    // IDecoderSession
    [[nodiscard]] Result<void> send_access_unit(const Packet& packet) override;
    [[nodiscard]] Result<Frame> receive_frame() override;
    // flush() and reset() are shared with the encoder direction above.

    // Live encoding. The next frame starts a new sequence with an intra unit,
    // for a receiver that joins late or lost a unit. What the codec still holds
    // back comes out before it.
    [[nodiscard]] Result<void> request_keyframe();
    // For a receiver that lost a unit: the next one builds on the state after the
    // picture of this time, the last that the receiver decoded. False if the
    // encoder no longer has that state (codec.kept_states says how many it
    // keeps), and then it is as after request_keyframe().
    [[nodiscard]] Result<bool> recover(Timestamp last_decoded);
    // Ends rate control.
    [[nodiscard]] Result<void> set_qp(std::uint32_t qp) override;
    // Chooses the QP of every unit from now on so that the units keep to a rate.
    // Set it again whenever the link changes. Frames need timestamps in
    // microseconds.
    [[nodiscard]] Result<void> set_bit_rate(std::uint64_t bits_per_second);

    // For the container of a stream whose format no longer changes; else empty.
    [[nodiscard]] Result<std::vector<std::byte>> stream_header() const override;

    // Compatibility aliases — thin wrappers over send+receive; preserved so
    // existing CLI and test call-sites compile without change.
    [[nodiscard]] Result<Packet> encode(const Frame& frame);
    [[nodiscard]] Result<Frame> decode(const Packet& packet);

    // Direction-specific lifecycle for independent drain/reset.
    [[nodiscard]] Result<void> flush_encoder();
    [[nodiscard]] Result<void> reset_encoder();
    [[nodiscard]] Result<void> flush_decoder();
    [[nodiscard]] Result<void> reset_decoder();

    [[nodiscard]] RuntimeState state() const noexcept;
    [[nodiscard]] StatisticsSnapshot statistics() const noexcept;

private:
    struct Impl;
    explicit Runtime(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;
};

}  // namespace nvcr
