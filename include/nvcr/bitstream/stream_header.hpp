#pragma once

#include "nvcr/bitstream/numerics_identity.hpp"
#include "nvcr/common/error.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace nvcr {

// What a container says about a whole stream, such as CodecPrivate in Matroska. Only a stream whose format no longer
// changes has one, and every keyframe repeats what it says: a player that skips it loses nothing but an early refusal.
//
// Version 1:
//   u8  1
//   u8  length (1..128) and characters, each: codec id, codec profile, model id
//   the numerics identity, as in numerics_identity.hpp
// A reader ignores what follows, so that a later version can add to it. The first byte changes only when version 1's
// fields do.
struct StreamHeader final {
    std::string codec_id;
    std::string codec_profile_id;  // the syntax of the units, for example "dcvc-rt.v1"
    std::string model_id;
    NumericsIdentity numerics;

    friend bool operator==(const StreamHeader&, const StreamHeader&) = default;
};

class StreamHeaderIO final {
public:
    static constexpr std::byte format_version{1};

    [[nodiscard]] static Result<std::vector<std::byte>> serialize(const StreamHeader& header);
    // unsupported_format for another version.
    [[nodiscard]] static Result<StreamHeader> deserialize(std::span<const std::byte> bytes);
};

}  // namespace nvcr
