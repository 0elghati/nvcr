#pragma once

#include "nvcr/common/error.hpp"

#include <cstdint>
#include <string>

namespace nvcr::dcvcuf {

struct NativeEngine final {
    const char* profile;
    std::uint32_t width;
    std::uint32_t height;
};
inline constexpr NativeEngine small_engines[]{{"qcif", 176, 144}, {"cif", 352, 288}, {"360p", 640, 360}};

constexpr std::uint32_t picture_blocks(std::uint32_t width, std::uint32_t height) {
    return ((width + 15) / 16) * ((height + 15) / 16);
}

// TensorRT's FP16 plans for engines above CIF do not repeat their results on small pictures, so the decoder loses
// the encoder's entropy tables. In 16x16 blocks, measured on an RTX 4070 also with other work on the GPU:
// evidence/dcvcuf-native-picture-size-rtx4070-20261224.md.
constexpr bool native_plans_repeat(std::uint32_t engine_blocks, std::uint32_t blocks) {
    if (engine_blocks <= picture_blocks(352, 288)) return true;
    if (engine_blocks <= picture_blocks(640, 360)) return blocks >= picture_blocks(320, 240);
    return blocks >= picture_blocks(640, 360);
}

inline Result<void> check_native_picture(std::uint32_t engine_blocks, std::uint32_t width, std::uint32_t height) {
    const auto blocks = picture_blocks(width, height);
    if (native_plans_repeat(engine_blocks, blocks)) return {};
    std::string message = "this DCVC-UF engine is too large for native coding at " + std::to_string(width) + "x" +
        std::to_string(height) + ": the file might not decode. Encode with exact numerics (--numerics nvcr.fx.v1)";
    for (const auto& engine : small_engines) {
        if (width > engine.width || height > engine.height ||
            !native_plans_repeat(picture_blocks(engine.width, engine.height), blocks)) continue;
        message += std::string(" or install the ") + engine.profile +
            " engine: nvcr-artifacts install --backend dcvcuf --profile " + engine.profile;
        break;
    }
    return Error(ErrorCode::invalid_argument, std::move(message), "dcvcuf-tensorrt");
}

}  // namespace nvcr::dcvcuf
