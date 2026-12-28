#pragma once

#include <string_view>

// Numerics profile ids. A codec lists the profiles it runs under; a provider
// claims the exact ones it implements. native is the provider's own
// arithmetic: no stage is normative and the stream carries no numerics identity.
namespace nvcr::numerics {

inline constexpr std::string_view native = "native";
inline constexpr std::string_view intconv_v1 = "nvcr.intconv.v1";
inline constexpr std::string_view fx_v1 = "nvcr.fx.v1";
inline constexpr std::string_view fx_v2 = "nvcr.fx.v2";  // also runs the programs of nvcr.fx.v1

// Whether the normative stages are programs of NVCR's own fixed-point operations.
[[nodiscard]] constexpr bool is_fx(std::string_view profile) noexcept { return profile == fx_v1 || profile == fx_v2; }

// Whether the profile's arithmetic can still change (docs/spec/numerics-fx-v2.md). Another version may then not decode
// its streams.
[[nodiscard]] constexpr bool is_draft(std::string_view profile) noexcept { return profile == fx_v2; }

}  // namespace nvcr::numerics
