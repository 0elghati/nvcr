#include "sha256.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <optional>
#include <span>
#include <sstream>
#include <utility>
#include <vector>

// Tests also build the portable code alone.
#if defined(__x86_64__) && !defined(NVCR_PORTABLE_SHA256)
#define NVCR_X86_SHA256 1
#else
#define NVCR_X86_SHA256 0
#endif
#if NVCR_X86_SHA256
#include <cpuid.h>
#include <immintrin.h>
#endif

namespace nvcr::detail {
namespace {

constexpr std::array<std::uint32_t, 64> round_constants{
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U,
    0x923f82a4U, 0xab1c5ed5U, 0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
    0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U, 0xe49b69c1U, 0xefbe4786U,
    0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U,
    0x06ca6351U, 0x14292967U, 0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
    0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U, 0xa2bfe8a1U, 0xa81a664bU,
    0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU,
    0x5b9cca4fU, 0x682e6ff3U, 0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
    0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U,
};

using State = std::array<std::uint32_t, 8>;

// Both take `blocks` blocks of 64 bytes into the state.
void transform_portable(State& state, const std::byte* data, std::size_t blocks) {
    for (; blocks > 0; --blocks, data += 64) {
        std::array<std::uint32_t, 64> words{};
        for (std::size_t index = 0; index < 16U; ++index) {
            for (std::size_t byte = 0; byte < 4U; ++byte) {
                words[index] = words[index] << 8U | std::to_integer<std::uint32_t>(data[index * 4U + byte]);
            }
        }
        for (std::size_t index = 16U; index < words.size(); ++index) {
            const auto s0 = std::rotr(words[index - 15U], 7) ^
                std::rotr(words[index - 15U], 18) ^ (words[index - 15U] >> 3U);
            const auto s1 = std::rotr(words[index - 2U], 17) ^
                std::rotr(words[index - 2U], 19) ^ (words[index - 2U] >> 10U);
            words[index] = words[index - 16U] + s0 + words[index - 7U] + s1;
        }
        auto [a, b, c, d, e, f, g, h] = state;
        for (std::size_t index = 0; index < words.size(); ++index) {
            const auto s1 = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
            const auto choose = (e & f) ^ (~e & g);
            const auto temporary1 = h + s1 + choose + round_constants[index] + words[index];
            const auto s0 = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
            const auto majority = (a & b) ^ (a & c) ^ (b & c);
            h = g;
            g = f;
            f = e;
            e = d + temporary1;
            d = c;
            c = b;
            b = a;
            a = temporary1 + s0 + majority;
        }
        const State added{a, b, c, d, e, f, g, h};
        for (std::size_t word = 0; word < state.size(); ++word) state[word] += added[word];
    }
}

#if NVCR_X86_SHA256
// With the CPU's SHA instructions, several times as fast.
__attribute__((target("sha,sse4.1"))) void transform_x86(State& state, const std::byte* data, std::size_t blocks) {
    const auto load = [](const void* from) { return _mm_loadu_si128(static_cast<const __m128i*>(from)); };
    const auto big_endian = _mm_set_epi64x(0x0c0d0e0f08090a0b, 0x0405060700010203);
    const auto badc = _mm_shuffle_epi32(load(&state[0]), 0xb1);
    const auto hgfe = _mm_shuffle_epi32(load(&state[4]), 0x1b);
    auto abef = _mm_alignr_epi8(badc, hgfe, 8);
    auto cdgh = _mm_blend_epi16(hgfe, badc, 0xf0);
    for (; blocks > 0; --blocks, data += 64) {
        const auto abef_before = abef;
        const auto cdgh_before = cdgh;
        __m128i words[4];  // the last 16
        for (std::size_t four = 0; four < 16U; ++four) {
            auto& next = words[four % 4U];
            if (four < 4U) {
                next = _mm_shuffle_epi8(load(data + 16U * four), big_endian);
            } else {
                const auto& last = words[(four + 3U) % 4U];
                next = _mm_add_epi32(_mm_sha256msg1_epu32(next, words[(four + 1U) % 4U]),
                                     _mm_alignr_epi8(last, words[(four + 2U) % 4U], 4));
                next = _mm_sha256msg2_epu32(next, last);
            }
            const auto added = _mm_add_epi32(next, load(&round_constants[4U * four]));
            cdgh = _mm_sha256rnds2_epu32(cdgh, abef, added);
            abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32(added, 0x0e));
        }
        abef = _mm_add_epi32(abef, abef_before);
        cdgh = _mm_add_epi32(cdgh, cdgh_before);
    }
    const auto feba = _mm_shuffle_epi32(abef, 0x1b);
    const auto dchg = _mm_shuffle_epi32(cdgh, 0xb1);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(&state[0]), _mm_blend_epi16(feba, dchg, 0xf0));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(&state[4]), _mm_alignr_epi8(dchg, feba, 8));
}

bool has_sha_instructions() {
    unsigned a = 0, b = 0, c = 0, d = 0;
    return __get_cpuid_count(7, 0, &a, &b, &c, &d) != 0 && (b >> 29U & 1U) != 0U && __builtin_cpu_supports("sse4.1");
}
#endif

void transform(State& state, const std::byte* data, std::size_t blocks) {
#if NVCR_X86_SHA256
    static const bool fast = has_sha_instructions();
    if (fast) return transform_x86(state, data, blocks);
#endif
    transform_portable(state, data, blocks);
}

class Sha256 final {
public:
    void update(std::span<const std::byte> input) {
        total_bytes_ += input.size();
        if (buffer_size_ > 0) {
            const auto taken = std::min(input.size(), buffer_.size() - buffer_size_);
            std::copy_n(input.begin(), taken, buffer_.begin() + static_cast<std::ptrdiff_t>(buffer_size_));
            buffer_size_ += taken;
            input = input.subspan(taken);
            if (buffer_size_ < buffer_.size()) return;
            transform(state_, buffer_.data(), 1);
        }
        transform(state_, input.data(), input.size() / buffer_.size());
        buffer_size_ = input.size() % buffer_.size();
        std::copy_n(input.end() - static_cast<std::ptrdiff_t>(buffer_size_), buffer_size_, buffer_.begin());
    }

    [[nodiscard]] std::array<std::uint8_t, 32> finish() {
        const auto bit_length = static_cast<std::uint64_t>(total_bytes_) * 8U;
        std::array<std::byte, 72> end{std::byte{0x80}};  // zeros up to a full block, and the length
        const auto zeros = (119U - buffer_size_) % 64U;
        for (std::size_t index = 0; index < 8U; ++index) {
            end[zeros + 8U - index] = static_cast<std::byte>(bit_length >> (index * 8U));
        }
        update(std::span(end.data(), zeros + 9U));

        std::array<std::uint8_t, 32> digest{};
        for (std::size_t word = 0; word < state_.size(); ++word) {
            for (std::size_t byte = 0; byte < 4U; ++byte) {
                digest[word * 4U + byte] =
                    static_cast<std::uint8_t>(state_[word] >> ((3U - byte) * 8U));
            }
        }
        return digest;
    }

private:
    State state_{
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U,
    };
    std::array<std::byte, 64> buffer_{};
    std::size_t buffer_size_{};
    std::size_t total_bytes_{};
};

template <class Digest>
std::string to_hex(const Digest& digest) {
    std::ostringstream output;
    output << std::hex << std::setfill('0');
    for (const auto byte : digest) output << std::setw(2) << static_cast<unsigned>(byte);
    return output.str();
}

}  // namespace

Result<std::string> sha256_file(
    const std::filesystem::path& path,
    std::string_view subsystem) {
    return sha256_files(std::span(&path, 1), subsystem);
}

Result<std::string> sha256_files(
    std::span<const std::filesystem::path> paths,
    std::string_view subsystem) {
    Sha256 sha256;
    std::vector<std::byte> buffer(1024U * 1024U);
    for (const auto& path : paths) {
        std::ifstream input(path, std::ios::binary);
        if (!input) {
            return Error(
                ErrorCode::io_error,
                "cannot open file for SHA-256: " + path.string(),
                std::string(subsystem));
        }
        while (input) {
            input.read(reinterpret_cast<char*>(buffer.data()),
                       static_cast<std::streamsize>(buffer.size()));
            const auto count = input.gcount();
            if (count > 0) {
                sha256.update(std::span(buffer.data(), static_cast<std::size_t>(count)));
            }
        }
        if (!input.eof()) {
            return Error(
                ErrorCode::io_error,
                "failed while hashing file: " + path.string(),
                std::string(subsystem));
        }
    }
    return to_hex(sha256.finish());
}

std::string sha256_text(std::string_view text) {
    Sha256 sha256;
    sha256.update(std::as_bytes(std::span(text.data(), text.size())));
    return to_hex(sha256.finish());
}

std::optional<std::array<std::byte, 32>> sha256_bytes(std::string_view hex) {
    if (hex.size() != 64) return std::nullopt;
    std::array<std::byte, 32> digest{};
    const auto nibble = [](char character) -> int {
        if (character >= '0' && character <= '9') return character - '0';
        if (character >= 'a' && character <= 'f') return character - 'a' + 10;
        return -1;
    };
    for (std::size_t index = 0; index < digest.size(); ++index) {
        const int high = nibble(hex[2 * index]);
        const int low = nibble(hex[2 * index + 1]);
        if (high < 0 || low < 0) return std::nullopt;
        digest[index] = static_cast<std::byte>((high << 4) | low);
    }
    return digest;
}

}  // namespace nvcr::detail
