// The compiled shaders. CMake makes the included files from shaders/ with glslc.

#include "device.hpp"

namespace nvcr::vulkan {
namespace {

constexpr std::uint32_t quick_curve1[] =
#include "quick_curve1.inc"
    ;
constexpr std::uint32_t quick_curve2[] =
#include "quick_curve2.inc"
    ;
constexpr std::uint32_t quick_curve4[] =
#include "quick_curve4.inc"
    ;
constexpr std::uint32_t quick_wide0[] =
#include "quick_wide0.inc"
    ;
constexpr std::uint32_t quick_wide1[] =
#include "quick_wide1.inc"
    ;
constexpr std::uint32_t quick_wide2[] =
#include "quick_wide2.inc"
    ;
constexpr std::uint32_t quick_last_bytes[] =
#include "quick_last_bytes.inc"
    ;
constexpr std::uint32_t quick_last_numbers[] =
#include "quick_last_numbers.inc"
    ;
constexpr std::uint32_t fix_curve1[] =
#include "fix_curve1.inc"
    ;
constexpr std::uint32_t fix_curve2[] =
#include "fix_curve2.inc"
    ;
constexpr std::uint32_t fix_curve4[] =
#include "fix_curve4.inc"
    ;
constexpr std::uint32_t fix_wide0[] =
#include "fix_wide0.inc"
    ;
constexpr std::uint32_t fix_wide1[] =
#include "fix_wide1.inc"
    ;
constexpr std::uint32_t fix_wide2[] =
#include "fix_wide2.inc"
    ;
constexpr std::uint32_t plain[] =
#include "gemm8_plain.inc"
    ;
constexpr std::uint32_t depthwise8[] =
#include "depthwise8.inc"
    ;
constexpr std::uint32_t rescale[] =
#include "rescale.inc"
    ;
constexpr std::uint32_t digits[] =
#include "digits.inc"
    ;
constexpr std::uint32_t gemm[] =
#include "gemm.inc"
    ;
constexpr std::uint32_t depthwise3x3[] =
#include "depthwise3x3.inc"
    ;
constexpr std::uint32_t integers[] =
#include "integers.inc"
    ;
constexpr std::uint32_t move[] =
#include "move.inc"
    ;
constexpr std::uint32_t host_load[] =
#include "host_load.inc"
    ;
constexpr std::uint32_t host_store[] =
#include "host_store.inc"
    ;

}  // namespace

std::span<const std::uint32_t> shader_code(Shader shader) {
    static const std::array<std::span<const std::uint32_t>, shader_count> all{
        quick_curve1, quick_curve2, quick_curve4, quick_wide0, quick_wide1, quick_wide2,
        quick_last_bytes, quick_last_numbers, fix_curve1, fix_curve2, fix_curve4, fix_wide0, fix_wide1, fix_wide2,
        plain, depthwise8, rescale, digits, gemm, depthwise3x3, integers, move, host_load, host_store};
    return all[static_cast<std::size_t>(shader)];
}

}  // namespace nvcr::vulkan
