#pragma once

#include "nvcr/common/error.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace nvcr::dcvcrt {

// Upstream's recommended --force_zero_thres. A frame whose payload says
// skips_latents codes only the latents with a larger predicted scale; the
// others are zero residuals. The value is part of the payload syntax. Under
// nvcr.fx.v1 the limit is an entropy index instead (numerics.hpp).
inline constexpr float latent_skip_threshold = 0.12F;

struct IntraPayload final {
    std::uint32_t width;
    std::uint32_t height;
    std::uint32_t qp;
    bool two_coders;
    bool skips_latents;
    std::span<const std::byte> rans;
};

struct PredictedPayload final {
    std::uint32_t width;
    std::uint32_t height;
    std::uint32_t qp;
    bool two_coders;
    bool use_frame_reference;
    bool skips_latents;
    std::span<const std::byte> rans;
};

// The one limit on picture sizes. Payloads that state another size do not parse,
// so every encoder checks a frame before it codes it.
[[nodiscard]] Result<void> check_frame_dimensions(std::uint32_t width, std::uint32_t height);

[[nodiscard]] std::vector<std::byte> make_intra_payload(
    std::uint32_t width, std::uint32_t height, std::uint32_t qp,
    bool two_coders, std::span<const std::byte> rans, bool skips_latents = false);

[[nodiscard]] Result<IntraPayload> parse_intra_payload(
    std::span<const std::byte> payload);

[[nodiscard]] std::vector<std::byte> make_predicted_payload(
    std::uint32_t width, std::uint32_t height, std::uint32_t qp,
    bool two_coders, bool use_frame_reference, std::span<const std::byte> rans,
    bool skips_latents = false);

[[nodiscard]] Result<PredictedPayload> parse_predicted_payload(
    std::span<const std::byte> payload);

// In a compact access unit the predicted payload is its flags byte and the rANS
// stream; the unit and its sequence supply the QP and dimensions.
[[nodiscard]] std::vector<std::byte> compact_predicted_payload(
    std::span<const std::byte> payload);
[[nodiscard]] std::vector<std::byte> expand_predicted_payload(
    std::uint32_t width, std::uint32_t height, std::uint32_t qp,
    std::span<const std::byte> compact);

}  // namespace nvcr::dcvcrt
