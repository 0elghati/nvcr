#include "redundancy.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace nvcr::live {
namespace {

using Bytes = std::vector<std::byte>;

// GF(256) with the polynomial x^8 + x^4 + x^3 + x^2 + 1.
struct Field final {
    std::array<std::uint8_t, 512> power{};
    std::array<std::uint8_t, 256> logarithm{};
    Field() {
        unsigned value = 1;
        for (std::size_t index = 0; index < 255; ++index) {
            power[index] = power[index + 255] = static_cast<std::uint8_t>(value);
            logarithm[value] = static_cast<std::uint8_t>(index);
            value <<= 1U;
            if (value > 255) value ^= 0x11DU;
        }
    }
    [[nodiscard]] std::uint8_t times(std::uint8_t a, std::uint8_t b) const {
        return a == 0 || b == 0 ? std::uint8_t{0} : power[std::size_t{logarithm[a]} + logarithm[b]];
    }
    [[nodiscard]] std::uint8_t inverse(std::uint8_t a) const { return power[255U - logarithm[a]]; }
};
const Field& field() {
    static const Field instance;
    return instance;
}

// Of packet `at` in redundant packet `row`. The rows and the packets are different elements, so that every square part of
// the matrix can be inverted.
std::uint8_t factor(std::size_t row, std::size_t at) {
    return field().inverse(static_cast<std::uint8_t>((255 - row) ^ at));
}

// out += factor * in
void add(Bytes& out, std::uint8_t by, const Bytes& in) {
    if (by == 0) return;
    std::array<std::byte, 256> product;
    for (std::size_t value = 0; value < 256; ++value) {
        product[value] = std::byte{field().times(by, static_cast<std::uint8_t>(value))};
    }
    const auto size = std::min(out.size(), in.size());
    for (std::size_t index = 0; index < size; ++index) out[index] ^= product[std::to_integer<std::size_t>(in[index])];
}

}  // namespace

std::vector<Bytes> protect(std::span<const Bytes> packets, std::size_t redundant) {
    std::size_t size = 0;
    for (const auto& packet : packets) size = std::max(size, packet.size());
    std::vector<Bytes> result(std::min(redundant, most_redundant), Bytes(size));
    if (packets.size() > most_protected) return {};
    for (std::size_t row = 0; row < result.size(); ++row) {
        for (std::size_t at = 0; at < packets.size(); ++at) add(result[row], factor(row, at), packets[at]);
    }
    return result;
}

bool restore(std::span<std::optional<Bytes>> packets, const std::map<std::size_t, Bytes>& redundant) {
    std::vector<std::size_t> missing;
    for (std::size_t at = 0; at < packets.size(); ++at) {
        if (!packets[at]) missing.push_back(at);
    }
    if (packets.size() > most_protected || redundant.size() < missing.size()) return false;
    // What the redundant packets say about the missing ones alone: one equation for each.
    std::vector<Bytes> sums;
    std::vector<std::vector<std::uint8_t>> factors;
    for (const auto& [row, bytes] : redundant) {
        if (sums.size() == missing.size()) break;
        if (row >= most_redundant) return false;
        sums.push_back(bytes);
        factors.emplace_back();
        for (std::size_t at = 0; at < packets.size(); ++at) {
            if (packets[at]) add(sums.back(), factor(row, at), *packets[at]);
        }
        for (const auto at : missing) factors.back().push_back(factor(row, at));
    }
    // Gauss-Jordan. No pivot is zero in a Cauchy matrix.
    for (std::size_t step = 0; step < missing.size(); ++step) {
        const auto scale = field().inverse(factors[step][step]);
        Bytes scaled(sums[step].size());
        add(scaled, scale, sums[step]);
        sums[step] = std::move(scaled);
        for (auto& value : factors[step]) value = field().times(value, scale);
        for (std::size_t other = 0; other < missing.size(); ++other) {
            const auto by = factors[other][step];
            if (other == step || by == 0) continue;
            add(sums[other], by, sums[step]);
            for (std::size_t at = 0; at < missing.size(); ++at) {
                factors[other][at] ^= field().times(by, factors[step][at]);
            }
        }
    }
    for (std::size_t step = 0; step < missing.size(); ++step) packets[missing[step]] = std::move(sums[step]);
    return true;
}

std::size_t redundancy_for(std::size_t packets, double loss) {
    constexpr double accepted = 0.005;  // of the groups can need packets to be sent again
    if (packets == 0 || loss <= 0) return 0;
    loss = std::min(loss, 0.3);
    for (std::size_t redundant = 0;; ++redundant) {
        // The probability that more than `redundant` of all packets are lost.
        const auto all = static_cast<double>(packets + redundant);
        double exactly = std::pow(1 - loss, all), enough = 0;
        for (std::size_t lost = 0; lost <= redundant; ++lost) {
            enough += exactly;
            exactly *= (all - static_cast<double>(lost)) / static_cast<double>(lost + 1) * loss / (1 - loss);
        }
        if (1 - enough < accepted || redundant >= std::min(most_redundant, packets / 2)) return redundant;
    }
}

}  // namespace nvcr::live
