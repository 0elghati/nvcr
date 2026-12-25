#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <vector>

// Redundant packets for a group of packets of a unit. With as many of them as were lost of the group, whichever they
// are, the lost ones can be computed. A Reed-Solomon code over GF(256) from a Cauchy matrix, which leaves the packets
// themselves as they are. A shorter packet counts as if zeros followed it.

namespace nvcr::live {

inline constexpr std::size_t most_protected = 64;  // packets in a group
inline constexpr std::size_t most_redundant = 32;

[[nodiscard]] std::vector<std::vector<std::byte>> protect(
    std::span<const std::vector<std::byte>> packets, std::size_t redundant);

// Computes the packets that are missing, as long as the longest redundant one. `redundant`: what arrived, by its place
// in what protect() returned. False if that is not enough.
[[nodiscard]] bool restore(
    std::span<std::optional<std::vector<std::byte>>> packets,
    const std::map<std::size_t, std::vector<std::byte>>& redundant);

// How many redundant packets a group needs so that nearly always enough of all arrive, when each is lost with this
// probability. At most half as many as the group has.
[[nodiscard]] std::size_t redundancy_for(std::size_t packets, double loss);

}  // namespace nvcr::live
