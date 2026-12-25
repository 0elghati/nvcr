#pragma once

#include "nvcr/codec/sequence_state.hpp"
#include "nvcr/common/error.hpp"
#include "nvcr/configuration/configuration.hpp"
#include "nvcr/runtime/frame.hpp"
#include "nvcr/runtime/packet.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace nvcr::codec {

struct CodecEncodeResult final {
    std::vector<std::byte> payload;
    Frame reconstructed_frame;
    std::vector<std::byte> latent_state;
    std::uint32_t effective_qp{};
};

struct CodecDecodeResult final {
    Frame frame;
    std::vector<std::byte> latent_state;
};

// Neural video codecs interleave model execution, prior preparation, entropy
// coding, and reference-state updates. Keeping those operations behind one
// codec-level boundary prevents callers from treating them as independent
// pre/post-processing steps.
class CodecBackend {
public:
    virtual ~CodecBackend() = default;

    // Implementations must translate SDK/driver exceptions into Result errors.
    // No exception may cross this boundary.
    [[nodiscard]] virtual Result<void> initialize(
        const RuntimeConfiguration& configuration) = 0;
    [[nodiscard]] virtual Result<CodecEncodeResult> encode(
        const Frame& frame,
        FrameType frame_type,
        const SequenceStateView& state) = 0;
    [[nodiscard]] virtual Result<CodecDecodeResult> decode(
        std::span<const std::byte> payload,
        FrameType frame_type,
        Timestamp timestamp,
        const SequenceStateView& state) = 0;
    [[nodiscard]] virtual Result<void> flush() = 0;
    virtual void reset() noexcept = 0;

    // Directional hooks let codec sessions reset independently. Existing
    // backends retain their whole-backend reset behavior unless they override.
    virtual void reset_encoder() noexcept { reset(); }
    virtual void reset_decoder() noexcept { reset(); }

    // The base QP, 0 to 63, of the frames encoded from now on.
    [[nodiscard]] virtual Result<void> set_qp(std::uint32_t qp) {
        static_cast<void>(qp);
        return Error(ErrorCode::not_implemented, "this backend cannot change its QP", "codec");
    }

    // Take a direction back to its state from before its last `units` units, at most codec.kept_states of them and none
    // from before an intra unit.
    [[nodiscard]] virtual Result<void> rewind_encoder(std::size_t units) { return no_earlier_states(units); }
    [[nodiscard]] virtual Result<void> rewind_decoder(std::size_t units) { return no_earlier_states(units); }

private:
    static Error no_earlier_states(std::size_t) {
        return Error(ErrorCode::not_implemented, "this backend keeps no earlier states", "codec");
    }
};

struct Components final {
    std::unique_ptr<CodecBackend> codec;
};

}  // namespace nvcr::codec
