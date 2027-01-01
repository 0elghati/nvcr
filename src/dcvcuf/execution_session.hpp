#pragma once

#include "nvcr/configuration/configuration.hpp"
#include "nvcr/provider/experimental/session.hpp"
#include "nvcr/runtime/frame.hpp"

#include <cstdint>
#include <functional>
#include <span>
#include <utility>
#include <vector>

namespace nvcr::dcvcuf {

struct Encoded final {
    std::vector<std::byte> bitstream;
    std::uint8_t entropy_parallel{1};
    bool skips_latents{false};  // leaves out the elements with the lowest entropy indexes; the same for a whole sequence
};

// Hands out a decoded picture, once. It may copy the picture only then: a caller that takes one after the other then
// gets the same memory each time, while eight new pictures at once cost a page fault for every 4 KiB.
using Picture = std::function<Result<Frame>()>;

// For a path that has its frames already.
[[nodiscard]] inline Result<std::vector<Picture>> as_pictures(Result<std::vector<Frame>> frames) {
    if (!frames) return frames.error();
    std::vector<Picture> pictures;
    for (auto& frame : frames.value()) {
        pictures.push_back([frame = std::move(frame)]() mutable -> Result<Frame> { return std::move(frame); });
    }
    return pictures;
}

// What the DCVC-UF adapter needs from an execution path: one intra frame or one
// eight-frame HT-S group per call, with the reference state kept inside.
class ExecutionSession : public provider::experimental::IProviderSession {
public:
    [[nodiscard]] virtual Result<Encoded> encode_intra(const Frame& frame, std::uint32_t qp) = 0;
    [[nodiscard]] virtual Result<Frame> decode_intra(
        std::span<const std::byte> bitstream, std::uint8_t entropy_parallel,
        std::uint32_t qp, std::uint32_t width, std::uint32_t height,
        Timestamp timestamp) = 0;
    [[nodiscard]] virtual Result<Encoded> encode_predicted(
        std::span<const Frame> frames, std::uint32_t qp, bool reset_feature_memory) = 0;
    [[nodiscard]] virtual Result<std::vector<Picture>> decode_predicted(
        std::span<const std::byte> bitstream, std::uint8_t entropy_parallel,
        std::uint32_t qp, std::uint32_t width, std::uint32_t height,
        std::span<const Timestamp> timestamps, bool reset_feature_memory) = 0;
    [[nodiscard]] virtual Result<void> reset_encoder_state() = 0;
    [[nodiscard]] virtual Result<void> reset_decoder_state() = 0;
    // Before the intra frame of a sequence: whether its units leave out elements like that. False if that is unknown here.
    [[nodiscard]] virtual bool set_decoder_skips_latents(bool skips) { return !skips; }
    // Take a direction back to its state from before its last `units` groups, at most codec.kept_states of them and none
    // from before an intra frame.
    [[nodiscard]] virtual Result<void> rewind_encoder(std::size_t units) { return no_earlier_states(units); }
    [[nodiscard]] virtual Result<void> rewind_decoder(std::size_t units) { return no_earlier_states(units); }

private:
    static Error no_earlier_states(std::size_t) {
        return Error(ErrorCode::not_implemented, "native DCVC-UF keeps no earlier states", "dcvcuf");
    }
};

}  // namespace nvcr::dcvcuf
