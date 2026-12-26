// nvcr.fx.v1 and nvcr.fx.v2 reference arithmetic: rounding, saturation, tables and the
// failure rules (docs/spec/numerics-fx-v1.md, numerics-fx-v2.md), on hand-computed values.
#include "deterministic/fx.hpp"

#include <iostream>
#include <vector>

namespace {

namespace fx = nvcr::deterministic::fx;

int failures = 0;

void expect(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

fx::Tensor pixel(std::vector<std::int32_t> channels) {
    const auto count = static_cast<std::int32_t>(channels.size());
    return {count, 1, 1, std::move(channels)};
}

std::int32_t first(const nvcr::Result<fx::Tensor>& y) {
    return y ? y.value().values[0] : -1;
}

std::int32_t only(const fx::Tensor& y) {
    return y.values[0];
}

void rounding() {
    expect(fx::rsr(5, 1) == 3, "rsr rounds a positive tie up");
    expect(fx::rsr(-5, 1) == -2, "rsr rounds a negative tie up");
    expect(fx::rsr(-6, 2) == -1, "rsr floors after adding half");
    expect(fx::rsr(7, 0) == 7, "rsr with shift 0 is the identity");
}

void tables() {
    const fx::DeltaTable table{4, 1, {10, 20, 30, 40, 50}};
    expect(fx::delta_act(-5, table) == 0, "delta below -h is max(r, 0)");
    expect(fx::delta_act(-4, table) == 10, "delta at -h uses the first bin");
    expect(fx::delta_act(-3, table) == 10, "delta bins span 2^shift steps");
    expect(fx::delta_act(-2, table) == 20, "delta next bin");
    expect(fx::delta_act(0, table) == 30, "delta at zero");
    expect(fx::delta_act(4, table) == 54, "delta at h adds max(r, 0)");
    expect(fx::delta_act(5, table) == 5, "delta above h is r");

    const std::vector<std::int32_t> sigmoid{1, 2, 3, 4};
    const auto y = fx::sat_table(pixel({-3, -2, 1, 2}), sigmoid, 99);
    expect(y.values == std::vector<std::int32_t>{0, 1, 4, 99}, "saturating table edges");
}

void gemm() {
    fx::Gemm op;
    op.in_channels = 1;
    op.out_channels = 1;
    op.weights = {3};
    op.bias = {0};
    op.shift = {1};
    op.input_shift = 1;
    expect(first(fx::gemm(op, pixel({5}), {})) == 5, "gemm rounds its input, then its output");

    op.weights = {1};
    op.input_shift = 0;
    expect(first(fx::gemm(op, pixel({1 << 20}), {})) == 16320, "gemm saturates its input to two digits");

    op.in_channels = 2;
    op.weights = {32639, 32639};
    expect(!fx::gemm(op, pixel({32639, 32639}), {}), "gemm fails at |r| >= 2^29 - 1");

    op.in_channels = 1;
    op.out_channels = 2;
    op.weights = {1, 2};
    op.bias = {0, 0};
    op.shift = {1, 1};
    op.group = 2;
    const auto residual = pixel({10});
    const fx::Tensor* residuals[] = {&residual};
    expect(first(fx::gemm(op, pixel({4}), residuals)) == 16, "gemm sums adjacent rows, then residuals");
}

void elementwise() {
    fx::Depthwise dw{{0, 0, 0, 0, 4, 0, 0, 0, 0}, {2}, {1}};
    expect(first(fx::depthwise3x3(dw, pixel({3}))) == 7, "depthwise centre tap with bias");

    const auto product = fx::mul(pixel({3, 5}), pixel({2}), 1);
    expect(product && product.value().values == std::vector<std::int32_t>{3, 5}, "mul broadcasts one channel");
    const fx::Tensor plane{1, 1, 2, {3, 5}};
    const auto scaled = fx::mul(plane, pixel({4}), 2);
    expect(scaled && scaled.value().values == std::vector<std::int32_t>{3, 5}, "mul broadcasts a 1x1 factor");

    expect(first(fx::affine(pixel({1 << 14}), 3, 1 << 14, 1)) == 1 << 15, "affine quant step at sigmoid 1.0");
    expect(first(fx::add(pixel({1 << 30}), pixel({0}))) == 1 << 30, "a stored value of 2^30 is allowed");
    expect(!fx::add(pixel({1 << 30}), pixel({1})), "a stored value above 2^30 fails");
}

constexpr float whole = 12582912.0F;
constexpr float sixteenth = 1.0F / 65279.0F, zero = 32512.0F * sixteenth;  // of a wide number, whose range is 0 ... 1

void bytes() {
    using fx::Type;
    // A product reads 33 >> 4 = 2 and -33 >> 4 = -3: the sum is 10 * 2 + 4 * -3 = 8, and 2 * 8 + 4 sixteenths are 1.25 units.
    fx::Gemm8 linear;
    linear.in_channels = 2;
    linear.out_channels = 1;
    linear.weights = {10, 4};
    linear.factor = {0.0000306376F};
    linear.constant = {zero + 4 * sixteenth - 0.0000306376F * whole};
    const auto x = pixel({33, -33});
    expect(fx::gemm8(linear, 0, x, Type::wide, Type::wide, {}).values[0] == 1, "a wide result is the floor of its sixteenths");
    expect(fx::gemm8(linear, 0, pixel({2, -3}), Type::byte, Type::wide, {}).values[0] == 1, "bytes are read as they are");

    const auto three = pixel({3}), one = pixel({1});
    const fx::Tensor* some[]{&three, &one};
    linear.ratio = {1.5F * sixteenth, -0.5F * sixteenth};
    expect(fx::gemm8(linear, 0, x, Type::wide, Type::wide, some).values[0] == 5, "20 + 1.5 * 48 - 0.5 * 16 sixteenths");
    linear.factor = {0};
    linear.constant = {zero};
    linear.ratio = {0, 0.98F * sixteenth};
    expect(fx::gemm8(linear, 0, x, Type::wide, Type::wide, some).values[0] == 1, "15.7 sixteenths round to 16");
    linear.ratio = {0, 0.95F * sixteenth};
    expect(fx::gemm8(linear, 0, x, Type::wide, Type::wide, some).values[0] == 0, "15.2 sixteenths round to 15");
    linear.ratio = {0, 1.0e6F};
    expect(fx::gemm8(linear, 0, x, Type::wide, Type::wide, some).values[0] == 2047, "the largest wide number");
    linear.ratio = {0, -1.0e6F};
    expect(fx::gemm8(linear, 0, x, Type::wide, Type::wide, some).values[0] == -2032, "the smallest wide number");

    // With slope -1/2: 1 gives 1 + 1 - 1/16, -1 gives -1/16, 4 gives 8 and -4 gives 0.
    fx::Gemm8 curve;
    curve.in_channels = 1;
    curve.out_channels = 2;
    curve.group = 2;
    curve.curve = true;
    curve.slope = -0.5F;
    curve.weights = {1, -1};
    curve.factor = {1, 1};
    curve.constant = {-whole, -whole};
    curve.scale = {0.125F};
    curve.offset = {0.5F};
    expect(fx::gemm8(curve, 0, pixel({1}), Type::byte, Type::byte, {}).values[0] == 59, "255 (0.5 + 1.875 / 8) - 128 = 59.27");
    expect(fx::gemm8(curve, 0, pixel({4}), Type::byte, Type::byte, {}).values[0] == 127, "bytes saturate");
    curve.offset = {0};
    expect(fx::gemm8(curve, 0, pixel({4}), Type::byte, Type::byte, {}).values[0] == 127, "255 * 8 / 8 - 128 = 127");
    curve.scale = {-1};
    expect(fx::gemm8(curve, 0, pixel({4}), Type::byte, Type::byte, {}).values[0] == -128, "bytes saturate below");

    // Without an activation, bytes are of 10 * 33 + 4 * -33 = 198, and 255 * (198 / 512 + 1/2) - 128 = 98.1.
    fx::Gemm8 last;
    last.in_channels = 2;
    last.out_channels = 1;
    last.weights = {10, 4};
    last.factor = {0.001953125F};
    last.constant = {0.5F};
    expect(fx::gemm8(last, 0, x, Type::wide, Type::byte, {}).values[0] == 98, "the last layer reads all bits");

    // Or int32 numbers: 198 / 4 + 1 = 50.5 with the first set, 2 * 198 - 200.5 = 195.5 with the second.
    last.factor = {0.25F, 2};
    last.constant = {1, -200.5F};
    expect(fx::gemm8(last, 0, x, Type::wide, Type::int32, {}).values[0] == 50, "50.5 rounds to 50");
    expect(fx::gemm8(last, 1, x, Type::wide, Type::int32, {}).values[0] == 196, "195.5 rounds to 196");
    expect(fx::gemm8(last, 1, x, Type::byte, Type::int32, {}).values[0] == 196, "which is no different for bytes");
    last.weights = {10, 4, 0, 1};
    expect(fx::gemm8(last, 1, x, Type::wide, Type::int32, {}).values[0] == -266, "each set can have its own weights");
    last.factor = {0.25F, 1.0e9F};
    expect(fx::gemm8(last, 1, x, Type::wide, Type::int32, {}).values[0] == -(1 << 30), "int32 numbers saturate at 2^30");

    fx::Tensor shades{32, 1, 1, std::vector<std::int32_t>(32)};
    for (int c = 0; c < 32; ++c) shades.values[static_cast<std::size_t>(c)] = c - 128;
    const fx::Tensor* two[]{&shades, &shades};
    const auto picture = fx::pixels({4, {16}}, two);
    expect(picture.channels == 2 && picture.height == 4 && picture.width == 4 && picture.values[6] == 22 && picture.values[16] == 16,
           "a plane of 4x4 pixels from 16 channels of every input");

    const auto back = fx::from_pixels(picture, 4);
    expect(back && back.value().channels == 32 && back.value().values[6] == shades.values[22] && back.value().values[16] == shades.values[16],
           "16 channels of every plane of pixels");
    expect(!fx::from_pixels({1, 4, 4, std::vector<std::int32_t>(16, 256)}, 4), "a pixel is a byte");
    expect(fx::pad({1, 1, 2, {5, 6}}, 3).values == std::vector<std::int32_t>{5, 6, 6, 5, 6, 6, 5, 6, 6}, "the last row and column repeat");

    fx::Depthwise8 filter{{1, 1, 1, 1, 2, 1, 1, 1, 1}, {0.00390625F}, {-49152}, {10}};
    expect(fx::depthwise8(filter, pixel({3})).values[0] == -42, "255 * (8 * 10 + 2 * 3) / 256 - 128 = -42.3");

    fx::Rescale scales{{0.00390625F, 2, 2 * sixteenth}, {0.5F, 1, zero + sixteenth}};
    expect(only(fx::rescale(scales, 0, pixel({5}), Type::int32, Type::byte)) == 4, "255 (0.5 + 5 / 256) - 128 = 4.48");
    expect(only(fx::rescale(scales, 0, pixel({-300}), Type::int32, Type::byte)) == -128, "a byte of a small number");
    expect(only(fx::rescale(scales, 1, pixel({3}), Type::wide, Type::int32)) == 97, "a wide number is 16 of its units");
    expect(only(fx::rescale(scales, 2, pixel({-20}), Type::int32, Type::wide)) == -3, "-39 sixteenths are below -2");
}

}  // namespace

int main() {
    rounding();
    tables();
    gemm();
    elementwise();
    bytes();
    if (failures == 0) std::cout << "nvcr.fx reference tests passed\n";
    return failures == 0 ? 0 : 1;
}
