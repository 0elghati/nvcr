#pragma once

// Programs that show whether a provider computes nvcr.fx.v1 and nvcr.fx.v2 exactly. A provider's test has a class `Gpu` and,
// in its namespace, three functions with that as their first argument:
//   compare(gpu, program, inputs, what, kernels)  against the reference, however the provider can run a program
//   as_bytes(gpu, program, inputs, what)          with the only output, a picture, as bytes
//   from_bytes(gpu, program, inputs, what)        with the first two inputs, pictures, as bytes

#include "deterministic/fx_program.hpp"
#include "fx_inputs.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace nvcr::test::fx {

inline int failures = 0;

inline void expect(bool condition, const std::string& message) {
    if (condition) return;
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
}

// ---- small programs -------------------------------------------------------------------------------------------------

class Builder final {
public:
    explicit Builder(std::mt19937& rng) : rng_(rng) { program.name = "test"; }

    std::size_t tensor(int channels, det::Type type = det::Type::int32) {
        program.tensor_names.push_back("t" + std::to_string(program.tensor_names.size()));
        program.tensor_channels.push_back(channels);
        program.tensor_types.push_back(type);
        return program.tensor_names.size() - 1U;
    }
    std::size_t input(int channels, int height, int width, std::int64_t reach) {
        const auto id = tensor(channels);
        program.inputs.push_back(id);
        std::uniform_int_distribution<std::int64_t> any(-reach, reach);
        det::Tensor t{channels, height, width, {}};
        for (std::size_t i = 0; i < static_cast<std::size_t>(channels) * t.plane(); ++i) {
            t.values.push_back(static_cast<std::int32_t>(any(rng_)));
        }
        inputs.push_back(std::move(t));
        return id;
    }
    det::Node& add(det::Op op, std::vector<std::size_t> from, int channels, det::Type type = det::Type::int32) {
        det::Node node;
        node.op = op;
        node.inputs = std::move(from);
        node.output = tensor(channels, type);
        program.nodes.push_back(std::move(node));
        return program.nodes.back();
    }
    // Rows whose results stay near `scale` for inputs of any size, with shifts from `low` to `high`.
    std::size_t gemm(std::vector<std::size_t> from, int out, int group, bool curved, int low = 14, int high = 26) {
        const int in = program.tensor_channels[from[0]];
        auto& node = add(det::Op::gemm, std::move(from), out / group);
        std::uniform_int_distribution<int> shift(low, high), bits(8, 15), k(0, 5);
        std::uniform_int_distribution<std::int32_t> sign(-32639, 32639);
        node.gemm.in_channels = in;
        node.gemm.out_channels = out;
        node.gemm.group = group;
        node.gemm.input_shift = k(rng_);
        for (int o = 0; o < out; ++o) {
            const int less = 15 - bits(rng_) + (in > 512 ? 3 : 0);  // many large weights would not be accepted
            for (int c = 0; c < in; ++c) node.gemm.weights.push_back(sign(rng_) >> less);
            node.gemm.shift.push_back(shift(rng_));
            node.gemm.bias.push_back(std::int64_t{sign(rng_)} << std::min(node.gemm.shift.back(), 20));
        }
        if (curved) node.delta_table = curve();
        return node.output;
    }
    std::size_t depthwise(std::size_t from, int low = 14, int high = 22) {
        const int channels = program.tensor_channels[from];
        auto& node = add(det::Op::depthwise3x3, {from}, channels);
        std::uniform_int_distribution<int> shift(low, high);
        std::uniform_int_distribution<std::int32_t> weight(-32639, 32639);
        for (int c = 0; c < channels; ++c) {
            for (int i = 0; i < 9; ++i) node.depthwise.weights.push_back(weight(rng_) >> 2);
            node.depthwise.shift.push_back(shift(rng_));
            node.depthwise.bias.push_back(weight(rng_) * 1000);
        }
        return node.output;
    }
    // A DepthConvBlock, whose five nodes the executor runs in strips.
    std::size_t block(std::size_t x, int inner, int hidden, int group, bool extra) {
        const int channels = program.tensor_channels[x];
        const auto filtered = depthwise(gemm({x}, inner, 1, true));
        const auto middle = gemm({filtered, x}, channels, 1, false);
        const auto wide = gemm({middle}, hidden, group, true);
        return gemm(extra ? std::vector{wide, middle, x} : std::vector{wide, middle}, channels, 1, false);
    }
    // ---- nvcr.fx.v2 ----
    float between(double low, double high) { return static_cast<float>(std::uniform_real_distribution<double>(low, high)(rng_)); }
    // A value that is `center` there becomes the middle of the target's range, and one `reach` away from it leaves that a little.
    std::size_t rescale(std::size_t x, det::Type type, double center, double reach, int rows = 1, std::size_t row = 0) {
        const int channels = program.tensor_channels[x];
        auto& node = add(det::Op::rescale, rows == 1 ? std::vector{x} : std::vector{x, row}, channels, type);
        const bool small = type != det::Type::int32;  // whose range is 0 ... 1
        const double limit = small ? 0.6 : 3e6;
        for (int k = 0; k < rows * channels; ++k) {
            node.rescale.factor.push_back(static_cast<float>(limit / reach * between(0.5, 1)));
            node.rescale.constant.push_back(static_cast<float>((small ? 0.5 : 0) - center * node.rescale.factor.back() + between(-0.1, 0.1) * limit));
        }
        return node.output;
    }
    // Rows whose results fill the range of bytes or wide numbers and leave it now and then.
    std::size_t gemm8(std::vector<std::size_t> from, int out, int group, bool curved) {
        const int in = program.tensor_channels[from[0]];
        const auto residuals = static_cast<int>(from.size()) - 1;
        auto& node = add(det::Op::gemm8, std::move(from), out / group, curved ? det::Type::byte : det::Type::wide);
        auto& g = node.gemm8;
        for (int k = 0; k < residuals * out; ++k) g.ratio.push_back(between(0.2, 1.3) / 65279.0F);
        g.in_channels = in;
        g.out_channels = out;
        g.group = group;
        g.curve = curved;
        std::uniform_int_distribution<int> weight(-127, 127);
        const double usual = 73.0 * 73.0 * std::sqrt(in);  // of a sum
        for (int o = 0; o < out; ++o) {
            for (int c = 0; c < in; ++c) g.weights.push_back(static_cast<std::int8_t>(weight(rng_)));
            g.factor.push_back(static_cast<float>((curved ? 1.0 : 0.3) / usual * between(0.3, 1)));
            g.constant.push_back(static_cast<float>((curved ? 0.0 : 0.5) - 12582912.0 * g.factor.back() + between(-0.2, 0.2)));
        }
        if (curved) {
            g.slope = -0.5905F;
            for (int k = 0; k < (out + 15) / 16; ++k) {
                g.scale.push_back(between(0.1, 0.3) / static_cast<float>(group));
                g.offset.push_back(between(0.02, 0.1));
            }
        }
        return node.output;
    }
    // The last layer of a network, whose numbers now and then leave the range of bytes, or are around `size`. `row` chooses
    // one of its sets of factors.
    std::size_t last8(std::size_t x, int out, det::Type type = det::Type::byte, int sets = 1, std::size_t row = 0, bool own_weights = false,
                      double size = 1 << 30) {
        const int in = program.tensor_channels[x];
        auto& node = add(det::Op::gemm8, sets == 1 ? std::vector{x} : std::vector{x, row}, out, type);
        node.gemm8.in_channels = in;
        node.gemm8.out_channels = out;
        std::uniform_int_distribution<int> weight(-127, 127);
        for (int k = 0; k < (own_weights ? sets : 1) * out * in; ++k) node.gemm8.weights.push_back(static_cast<std::int8_t>(weight(rng_)));
        const double usual = 73.0 * (program.type(x) == det::Type::wide ? 1170.0 : 73.0) * std::sqrt(in);  // of a sum
        const double reach = type == det::Type::byte ? 1 : size;
        for (int o = 0; o < sets * out; ++o) {
            node.gemm8.factor.push_back(static_cast<float>(between(0.1, 0.4) * reach / usual));
            node.gemm8.constant.push_back(type == det::Type::byte ? between(0.3, 0.7) : static_cast<float>(between(-0.2, 0.2) * reach));
        }
        return node.output;
    }
    std::size_t cells(std::size_t x, int kernel, int stride) {
        const auto type = program.type(x);
        const int channels = program.tensor_channels[x], limit = type == det::Type::wide ? 2000 : 127;
        auto& node = add(det::Op::im2col, {x}, channels * kernel * kernel, type);
        node.kernel = kernel;
        node.stride = stride;
        std::uniform_int_distribution<int> any(-limit, limit);
        for (int c = 0; c < channels; ++c) node.outside.push_back(any(rng_));
        return node.output;
    }
    std::size_t pixels(std::vector<std::size_t> from, int factor, std::vector<std::int32_t> starts) {
        const auto planes = static_cast<int>(from.size() * starts.size());
        auto& node = add(det::Op::pixels, std::move(from), planes);
        node.pixels = {factor, std::move(starts)};
        return node.output;
    }
    std::size_t from_pixels(std::size_t x, int factor) {
        auto& node = add(det::Op::from_pixels, {x}, program.tensor_channels[x] * factor * factor, det::Type::byte);
        node.factor = factor;
        return node.output;
    }
    // A picture's bytes as int32 numbers.
    std::size_t picture(int planes, int height, int width) {
        const auto id = input(planes, height, width, 127);
        for (auto& v : inputs.back().values) v += 128;
        return id;
    }
    std::size_t depthwise8(std::size_t x) {
        const int channels = program.tensor_channels[x];
        auto& node = add(det::Op::depthwise8, {x}, channels, det::Type::byte);
        std::uniform_int_distribution<int> byte(-128, 127);
        for (int c = 0; c < channels; ++c) {
            for (int k = 0; k < 9; ++k) node.depthwise8.weights.push_back(static_cast<std::int8_t>(std::max(byte(rng_), -127)));
            node.depthwise8.factor.push_back(between(0.2, 1) / 50000.0F);
            node.depthwise8.constant.push_back(0.5F - 12582912.0F * node.depthwise8.factor.back());
            node.depthwise8.outside.push_back(static_cast<std::int8_t>(byte(rng_)));
        }
        return node.output;
    }
    // The block as nvcr.fx.v2 has it.
    std::size_t block8(std::size_t x, int inner, int hidden, int group, bool extra) {
        const int channels = program.tensor_channels[x];
        const auto middle = gemm8({depthwise8(gemm8({x}, inner, 1, true)), x}, channels, 1, false);
        const auto wide = gemm8({middle}, hidden, group, true);
        return gemm8(extra ? std::vector{wide, middle, x} : std::vector{wide, middle}, channels, 1, false);
    }
    int curve() {
        if (program.delta_tables.empty()) {
            std::uniform_int_distribution<int> any(-2000, 2000);
            det::DeltaTable table{4691, 3, {}};
            for (int i = 0; i <= (2 * 4691) >> 3; ++i) table.dc.push_back(static_cast<std::int16_t>(any(rng_)));
            program.delta_tables.push_back(std::move(table));
        }
        return 0;
    }

    det::Program program;
    std::vector<det::Tensor> inputs;

private:
    std::mt19937& rng_;
};

template <class Gpu>
void products(Gpu& gpu, std::mt19937& rng) {
    struct Case final {
        int in, out, group, residuals, height, width, low;
        bool curved;
    };
    // Every tile shape: few and many inputs, rows that do not fill a tile, sums of 1, 2 and 4, shifts below 8.
    for (const auto& c : std::vector<Case>{{4, 8, 1, 0, 5, 7, 14, false}, {32, 64, 1, 1, 9, 13, 14, true},
             {64, 128, 2, 1, 16, 24, 14, true}, {128, 256, 4, 2, 7, 5, 14, true}, {192, 192, 1, 1, 17, 11, 14, false},
             {256, 1024, 2, 0, 12, 10, 14, true}, {320, 320, 1, 1, 6, 9, 14, false}, {384, 1536, 4, 1, 5, 8, 14, true},
             {512, 256, 1, 2, 11, 6, 14, false}, {514, 257, 1, 1, 9, 3, 14, true}, {1024, 384, 1, 1, 7, 6, 14, false},
             {1152, 1024, 1, 0, 8, 9, 14, false}, {2048, 512, 2, 1, 4, 4, 14, true}, {33, 34, 2, 2, 3, 3, 14, true},
             {64, 96, 1, 1, 10, 10, 1, false}}) {
        Builder b(rng);
        const auto x = b.input(c.in, c.height, c.width, 1 << 20);
        std::vector<std::size_t> from{x};
        for (int k = 0; k < c.residuals; ++k) from.push_back(b.input(c.out / c.group, c.height, c.width, 1 << 24));
        // Small shifts need small weights to stay in range.
        const auto y = b.gemm(from, c.out, c.group, c.curved, c.low, c.low < 8 ? 9 : 26);
        if (c.low < 8) {
            for (auto& w : b.program.nodes.back().gemm.weights) w >>= 10;
        }
        b.program.outputs = {y};
        const std::string name = "product " + std::to_string(c.in) + " to " + std::to_string(c.out);
        compare(gpu, b.program, b.inputs, name);
        for (auto& w : b.program.nodes.back().gemm.weights) w = static_cast<std::int16_t>(w / 256 * 256);
        compare(gpu, b.program, b.inputs, name + " with weights of 8 bits");
    }
}

// Values as large as the profile allows and input shifts up to the largest one, for the digits that a stage's inputs, a
// product and a filter make.
template <class Gpu>
void input_shifts(Gpu& gpu, std::mt19937& rng) {
    for (const int shift : {0, 14, 15, 16, 23, 30}) {
        Builder b(rng);
        const auto y = b.gemm({b.input(48, 7, 9, std::int64_t{1} << 30)}, 64, 1, false);
        b.program.outputs = {b.gemm({b.depthwise(b.gemm({y}, 64, 1, false))}, 64, 1, false), y};
        for (auto& node : b.program.nodes) node.gemm.input_shift = shift;
        compare(gpu, b.program, b.inputs, "input shift " + std::to_string(shift));
    }
}

// The two limits, from both sides: |r| < 2^29 - 1 for a row, |y| <= 2^30 for a stored value.
template <class Gpu>
void limits(Gpu& gpu, std::mt19937& rng) {
    const auto single = [&](std::int64_t bias, std::int32_t weight, std::vector<std::int32_t> values, int group, const char* what) {
        Builder b(rng);
        const auto x = b.input(1, 1, 1, 0);
        b.inputs.back().values = {values[0]};
        std::vector<std::size_t> from{x};
        for (std::size_t k = 1; k < values.size(); ++k) {
            from.push_back(b.input(1, 1, 1, 0));
            b.inputs.back().values = {values[k]};
        }
        auto& node = b.add(det::Op::gemm, from, 1);
        node.gemm = {1, group, std::vector<std::int32_t>(static_cast<std::size_t>(group), weight),
                     std::vector<std::int64_t>(static_cast<std::size_t>(group), bias),
                     std::vector<std::int32_t>(static_cast<std::size_t>(group), 1), 0, nullptr, group};
        b.program.outputs = {node.output};
        compare(gpu, b.program, b.inputs, what);
    };
    const std::int64_t limit = (std::int64_t{1} << 29) - 1;
    const std::int32_t top = 1 << 30;
    single(2 * (limit - 1), 0, {0}, 1, "the largest row");
    single(2 * limit, 0, {0}, 1, "a row that is too large");
    single(-2 * (limit - 1), 0, {0}, 1, "the smallest row");
    single(-2 * limit, 0, {0}, 1, "a row that is too small");
    single(0, 2, {5, top - 5}, 1, "the largest sum");
    single(0, 2, {5, top - 4}, 1, "a sum that is too large");
    single(0, 2, {-5, -top + 5}, 1, "the smallest sum");
    single(0, 2, {-5, -top + 4}, 1, "a sum that is too small");
    single(0, 2, {5, top, -top}, 1, "inputs that cancel out");
    single(0, 2, {5, top, top}, 1, "a sum that wraps around");
    single(2 * (limit - 1), 0, {0, top, top}, 4, "a sum that wraps around to a small number");
    single(2 * (limit - 1), 0, {0, -top, -top + 8}, 4, "a large sum that its inputs cancel out");
}

template <class Gpu>
void everything_else(Gpu& gpu, std::mt19937& rng) {
    const auto unary = [&](const char* what, int channels, int out, std::int64_t reach, auto&& set) {
        Builder b(rng);
        const auto x = b.input(channels, 12, 20, reach);
        auto& node = b.add(det::Op::add, {x}, out);
        set(node, b);
        b.program.outputs = {node.output};
        compare(gpu, b.program, b.inputs, what);
    };
    using det::Op;
    unary("affine", 5, 5, 1 << 20, [](auto& n, auto&) { n.op = Op::affine; n.alpha = 3; n.beta = 1 << 14; n.shift = 1; });
    unary("affine beyond the range", 5, 5, 1 << 20, [](auto& n, auto&) { n.op = Op::affine; n.alpha = 2000; });
    unary("clamp", 3, 3, 1 << 20, [](auto& n, auto&) { n.op = Op::clamp; n.lo = 0; n.hi = 1 << 14; });
    unary("saturating table", 6, 6, 60, [](auto& n, auto&) {
        n.op = Op::sat_table;
        n.hi = 127;
        for (int i = 0; i < 100; ++i) n.table.push_back(i * i % 128);
    });
    unary("delta", 7, 7, 6000, [](auto& n, auto& b) { n.op = Op::delta; n.delta_table = b.curve(); });
    unary("shuffle", 48, 12, 1 << 29, [](auto& n, auto&) { n.op = Op::pixel_shuffle; n.factor = 2; });
    unary("unshuffle", 3, 48, 1 << 29, [](auto& n, auto&) { n.op = Op::pixel_unshuffle; n.factor = 4; });
    unary("3x3 cells", 4, 36, 1 << 29, [](auto& n, auto&) { n.op = Op::im2col; n.kernel = 3; n.stride = 1; });
    unary("3x3 cells, stride 2", 4, 36, 1 << 29, [](auto& n, auto&) { n.op = Op::im2col; n.kernel = 3; n.stride = 2; });
    unary("2x2 cells", 4, 16, 1 << 29, [](auto& n, auto&) { n.op = Op::im2col; n.kernel = 2; n.stride = 2; });
    for (const auto reach : {std::int64_t{1} << 25, std::int64_t{1} << 30}) {
        for (const int channels : {1, 9}) {
            Builder b(rng);
            const auto x = b.input(9, 10, 14, reach);
            const auto y = b.input(channels, 10, 14, reach);
            auto& product = b.add(Op::mul, {x, y}, 9);
            product.shift = 21;
            b.program.outputs = {product.output};
            compare(gpu, b.program, b.inputs, "mul of values up to " + std::to_string(reach));
        }
        Builder b(rng);
        const auto x = b.input(9, 10, 14, reach);
        const auto y = b.input(9, 10, 14, reach);
        b.program.outputs = {b.add(Op::add, {x, y}, 9).output};
        compare(gpu, b.program, b.inputs, "add of values up to " + std::to_string(reach));
    }
    for (const int low : {14, 1}) {  // the small shifts leave the range
        Builder b(rng);
        const auto x = b.input(100, 9, 21, 1 << 22);
        b.program.outputs = {b.depthwise(x, low)};
        compare(gpu, b.program, b.inputs, "depthwise with shifts from " + std::to_string(low));
    }
    // Parts of tensors: slices of slices, concats of computed, sliced and given parts, a parameter row, one tensor read
    // as digits at two scales, and outputs in the middle of it all.
    for (const int part : {8, 16, 48}) {
        Builder b(rng);
        const auto x = b.input(96, 14, 18, 1 << 20);
        const auto qp = b.input(1, 1, 1, 0);
        b.inputs.back().values = {2};
        const auto given = b.input(part, 14, 18, 1 << 18);
        const auto y = b.gemm({x}, 96, 1, true);
        auto& slice = b.add(Op::slice, {y}, 64);
        slice.begin = 2;
        slice.end = 66;
        const auto sliced = slice.output;
        auto& inner = b.add(Op::slice, {sliced}, part);
        inner.begin = 3;
        inner.end = 3 + part;
        const auto again = inner.output;
        auto& row = b.add(Op::param_row, {qp}, part);
        for (int i = 0; i < 4 * part; ++i) row.rows.push_back(100000 + 7 * i);
        const auto factors = row.output;
        auto& scale = b.add(Op::mul, {given, factors}, part);
        scale.shift = 18;
        const auto scaled = scale.output;
        const auto pair = b.add(Op::concat, {scaled, again}, 2 * part).output;
        const auto three = b.add(Op::concat, {pair, given}, 3 * part).output;
        const auto first = b.gemm({three}, 64, 2, false);
        const auto second = b.gemm({three}, 64, 2, false);
        b.program.outputs = {b.gemm({first, second}, 32, 1, true), pair, sliced, factors, scaled};
        compare(gpu, b.program, b.inputs, "parts of " + std::to_string(part) + " channels");
    }
}

template <class Gpu>
void blocks(Gpu& gpu, std::mt19937& rng) {
    // More than one chain, from one strip to several, with rows that do and do not end on a line of 8 positions.
    for (const auto& [height, width] : {std::pair{13, 20}, {190, 184}, {170, 212}, {145, 301}, {150, 226}}) {
        Builder b(rng);
        const auto x = b.input(64, height, width, 1 << 18);
        auto y = b.block(x, 64, 256, 4, false);
        std::size_t aside = 0;
        for (int more = 0; more < 5; ++more) {
            y = b.block(y, more % 2 == 0 ? 96 : 32, 64, 2, more % 3 == 0);
            if (more == 0) aside = b.add(det::Op::add, {y, x}, 64).output;  // which the last block does not need
        }
        b.program.outputs = {aside, y};
        compare(gpu, b.program, b.inputs, "six blocks at " + std::to_string(width) + "x" + std::to_string(height),
                det::Kernels::tiled);
    }
}

// Pictures from bytes, as int32 numbers and as the bytes they are.
template <class Gpu>
void pictures(Gpu& gpu, std::mt19937& rng) {
    constexpr int height = 5, width = 11;
    for (const auto& [factor, starts] : std::vector<std::pair<int, std::vector<std::int32_t>>>{{8, {0}}, {4, {64, 80}}, {8, {32, 16}}, {16, {0}}}) {
        Builder b(rng);
        std::vector<std::size_t> from;
        for (int k = 0; k < 3; ++k) {
            from.push_back(b.rescale(b.input(factor == 16 ? 256 : 96, height, width, 1 << 20), det::Type::byte, 0, 1 << 20));
        }
        b.program.outputs = {b.pixels(from, factor, starts)};
        const auto what = "pictures of " + std::to_string(factor) + "x" + std::to_string(factor) + " channels";
        compare(gpu, b.program, b.inputs, what);
        as_bytes(gpu, b.program, b.inputs, what);
    }
}

// Bytes from pictures of two sizes, put together with bytes from numbers. The caller has the pictures as numbers or bytes.
template <class Gpu>
void from_pictures(Gpu& gpu, std::mt19937& rng) {
    constexpr int height = 5, width = 11;
    for (const auto& [large, small] : {std::pair{8, 4}, {16, 8}, {4, 16}}) {
        Builder b(rng);
        const auto luma = b.picture(2, height * large, width * large), chroma = b.picture(4, height * small, width * small);
        const auto context = b.rescale(b.input(64, height, width, 1 << 20), det::Type::byte, 0, 1 << 20);
        const auto both = b.add(det::Op::concat, {b.from_pixels(luma, large), b.from_pixels(chroma, small)},
                                2 * large * large + 4 * small * small, det::Type::byte).output;
        const auto all = b.add(det::Op::concat, {both, context}, b.program.tensor_channels[both] + 64, det::Type::byte).output;
        b.program.outputs = {b.rescale(b.gemm8({all}, 64, 1, false), det::Type::int32, 0, 30000), b.rescale(all, det::Type::int32, 0, 200)};
        const auto what = "pictures of " + std::to_string(large) + "x" + std::to_string(large) + " cells";
        compare(gpu, b.program, b.inputs, what);
        from_bytes(gpu, b.program, b.inputs, what);
    }
    Builder b(rng);
    const auto x = b.picture(1, 8, 8);
    b.program.outputs = {b.pixels({b.from_pixels(x, 8)}, 8, {0})};
    b.inputs[0].values[9] = 256;
    compare(gpu, b.program, b.inputs, "a pixel that is not a byte");
    b.inputs[0].values[9] = -1;
    compare(gpu, b.program, b.inputs, "a negative pixel");
}

// The operations of nvcr.fx.v2.
template <class Gpu>
void on_bytes(Gpu& gpu, std::mt19937& rng) {
    using det::Type;
    // Every tile shape: many and few inputs, rows that do and do not fill a tile, sums of 1, 2 and 4, none to two residuals.
    struct Case final {
        int in, out, group, residuals, height, width;
        bool curved;
    };
    for (const auto& c : std::vector<Case>{{512, 256, 1, 0, 9, 13, true}, {512, 1024, 4, 0, 16, 24, true},
             {256, 1024, 2, 0, 12, 10, true}, {768, 3072, 4, 0, 5, 8, true}, {1024, 512, 2, 0, 4, 9, true}, {96, 64, 1, 0, 6, 9, true},
             {33, 60, 4, 0, 7, 5, true}, {1024, 64, 4, 0, 3, 3, true}, {256, 512, 1, 1, 9, 13, false}, {512, 256, 1, 2, 11, 6, false},
             {1024, 512, 1, 0, 8, 9, false}, {768, 768, 1, 2, 5, 8, false}, {40, 65, 1, 1, 17, 11, false}, {1024, 100, 1, 1, 3, 3, false},
             {1280, 512, 1, 0, 6, 11, false}}) {
        for (const auto type : {Type::wide, Type::byte}) {
            Builder b(rng);
            std::vector<std::size_t> from{b.rescale(b.input(c.in, c.height, c.width, 1 << 20), type, 0, 1 << 20)};
            for (int k = 0; k < c.residuals; ++k) {
                from.push_back(b.rescale(b.input(c.out / c.group, c.height, c.width, 1 << 20), Type::wide, 0, 1 << 20));
            }
            const auto y = b.gemm8(from, c.out, c.group, c.curved);
            b.program.outputs = {b.rescale(y, Type::int32, 0, 30000), y};
            compare(gpu, b.program, b.inputs, "product of bytes " + std::to_string(c.in) + " to " + std::to_string(c.out));
        }
    }
    for (const auto& [height, width] : {std::pair{1, 1}, {4, 24}, {7, 31}, {33, 50}}) {
        Builder b(rng);
        const auto x = b.rescale(b.input(150, height, width, 1 << 20), Type::byte, 0, 1 << 20);
        b.program.outputs = {b.rescale(b.depthwise8(x), Type::int32, 0, 200)};
        compare(gpu, b.program, b.inputs, "depthwise on bytes at " + std::to_string(width) + "x" + std::to_string(height));
    }
    // One of several rows of scales, and digits right from wide numbers.
    for (const int row : {0, 2, 3}) {
        Builder b(rng);
        const auto x = b.input(70, 10, 14, 1 << 30);
        const auto qp = b.input(1, 1, 1, 0);
        b.inputs.back().values = {row};
        const auto wide = b.rescale(x, Type::wide, 1000, 1 << 29, 3, qp);
        const auto y = b.rescale(wide, Type::int32, -200, 30000, 3, qp);
        b.program.outputs = {b.gemm({y}, 64, 1, true), y};
        if (row < 3) compare(gpu, b.program, b.inputs, "scales by a row");
        else expect(!det::run(b.program, b.inputs), "a missing row of scales fails");
    }
    for (const auto& [in, out] : {std::pair{256, 96}, {512, 64}, {70, 40}, {1040, 300}}) {
        Builder b(rng);
        const auto x = b.rescale(b.input(in, 9, 13, 1 << 20), Type::wide, 0, 1 << 20);
        b.program.outputs = {b.rescale(b.last8(x, out), Type::int32, 0, 200)};
        compare(gpu, b.program, b.inputs, "last layer from " + std::to_string(in) + " to " + std::to_string(out));
    }
    // Last layers that make int32 numbers, with a set of factors, and of weights, for every row.
    for (const auto& [in, out] : {std::pair{256, 96}, {384, 384}, {70, 40}, {2304, 128}, {1152, 200}}) {
        for (const auto type : {Type::byte, Type::wide}) {
            for (const auto to : {Type::int32, Type::byte}) {
                if (to == Type::byte && type == Type::byte) continue;
                Builder b(rng);
                const auto x = b.rescale(b.input(in, 9, 13, 1 << 20), type, 0, 1 << 20);
                const auto qp = b.input(1, 1, 1, 0);
                b.inputs.back().values = {2};
                const auto y = b.last8(x, out, to, 3, qp), z = b.last8(x, out, to, 3, qp, true);
                b.program.outputs = {y, z, b.last8(x, out, to)};
                if (to == Type::int32) {
                    b.program.outputs.push_back(b.gemm({y}, 64, 1, true));
                    b.program.outputs.push_back(b.last8(x, out, to, 3, qp, true, 20000));
                }
                compare(gpu, b.program, b.inputs, "sets of a last layer from " + std::to_string(in) + " to " + std::to_string(out));
            }
        }
    }
    // Sums beyond 2^22, which count differently, of results that have and have not left the range before.
    for (const double shrink : {1.0, 0.05}) {
        for (const int residuals : {0, 1}) {
            Builder b(rng);
            const auto x = b.input(1024, 7, 10, 127);
            b.program.tensor_types[x] = Type::byte;
            std::vector<std::size_t> from{x};
            if (residuals > 0) from.push_back(b.rescale(b.input(32, 7, 10, 1 << 20), Type::wide, 0, 1 << 20));
            const auto y = b.gemm8(from, 32, 1, false);
            auto& op = b.program.nodes.back().gemm8;
            for (std::size_t k = 0; k < op.factor.size(); ++k) {
                const auto middle = 12582912.0 * op.factor[k] + op.constant[k];
                op.factor[k] *= static_cast<float>(shrink);
                op.constant[k] = static_cast<float>(middle - 12582912.0 * op.factor[k]);
            }
            for (std::size_t c = 0; c < 1024U; ++c) {
                for (std::size_t p = 0; p < 70U; ++p) b.inputs[0].values[c * 70U + p] = (op.weights[p % 32U * 1024U + c] < 0) != (p % 3U == 0U) ? -127 : 127;
            }
            b.program.outputs = {y};
            compare(gpu, b.program, b.inputs, "large sums of bytes");
        }
    }
    // Everything that only moves small numbers.
    for (const auto& [height, width] : {std::pair{2, 2}, {8, 10}, {18, 26}}) {
        Builder b(rng);
        const auto qp = b.input(1, 1, 1, 0);
        b.inputs.back().values = {1};
        const auto wide = b.rescale(b.input(64, height, width, 1 << 20), Type::wide, 0, 1 << 20);
        const auto other = b.rescale(b.input(32, height, width, 1 << 20), Type::wide, 0, 1 << 20);
        const auto bytes = b.rescale(wide, Type::byte, 100, 30000, 3, qp);
        const auto again = b.rescale(bytes, Type::wide, 0, 100, 3, qp);
        const auto small = b.input(1, height - 1, width / 2, 0);
        const auto mixed = b.add(det::Op::concat, {bytes, wide}, 128, Type::byte).output;
        const auto twice = b.add(det::Op::concat, {mixed, bytes}, 192, Type::byte).output;
        const auto both = b.add(det::Op::concat, {b.add(det::Op::concat, {again, other}, 96, Type::wide).output, other}, 128, Type::wide).output;
        auto& shuffled = b.add(det::Op::pixel_shuffle, {twice}, 48, Type::byte);
        shuffled.factor = 2;
        const auto up = shuffled.output;
        auto& gathered = b.add(det::Op::pixel_unshuffle, {twice}, 768, Type::byte);
        gathered.factor = 2;
        const auto down = gathered.output;
        const auto less = b.add(det::Op::crop_like, {both, small}, 128, Type::wide).output;
        const auto fewer = b.add(det::Op::crop_like, {twice, small}, 192, Type::byte).output;
        b.program.outputs = {b.cells(both, 3, 1), b.cells(bytes, 3, 2), b.cells(bytes, 2, 2), up, down, less, fewer, both, twice, again, mixed,
                             b.gemm8({less}, 32, 1, false)};
        compare(gpu, b.program, b.inputs, "moves at " + std::to_string(width) + "x" + std::to_string(height));
    }
    {
        Builder b(rng);
        auto& node = b.add(det::Op::pad, {b.input(40, 9, 13, 1 << 20)}, 40);
        node.factor = 4;
        b.program.outputs = {node.output};
        compare(gpu, b.program, b.inputs, "pad");
    }
    for (const auto& [height, width] : {std::pair{13, 20}, {170, 212}}) {
        Builder b(rng);
        auto y = b.rescale(b.input(64, height, width, 1 << 18), Type::wide, 0, 1 << 18);
        for (int k = 0; k < 4; ++k) y = b.block8(y, k % 2 == 0 ? 96 : 32, 256, 4 >> k % 2, k % 3 == 0);
        b.program.outputs = {b.rescale(y, Type::int32, 0, 30000)};
        compare(gpu, b.program, b.inputs, "four blocks on bytes at " + std::to_string(width) + "x" + std::to_string(height));
    }
}

template <class Gpu>
void stages(Gpu& gpu, const std::filesystem::path& directory, const std::vector<std::pair<int, int>>& sizes) {
    std::mt19937 rng(7);
    std::vector<std::string> names;
    const std::string suffix = ".fxprog.json";
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
        const auto name = entry.path().filename().string();
        if (name.ends_with(suffix)) names.push_back(name.substr(0, name.size() - suffix.size()));
    }
    std::sort(names.begin(), names.end());
    expect(!names.empty(), directory.string() + " has fx programs");
    for (const auto& name : names) {
        auto program = det::load_program(directory, name);
        expect(static_cast<bool>(program), name + ": the program loads");
        if (!program) continue;
        for (const auto& [width, height] : sizes) {
            const auto inputs = nvcr::test::fx::stage_inputs(program.value(), width, height, rng);
            const auto what = name + " at " + std::to_string(width) + "x" + std::to_string(height);
            const int before = failures;
            compare(gpu, program.value(), inputs, what, det::Kernels::tiled);
            if (failures == before) std::cout << what << ": identical\n" << std::flush;
        }
    }
}

}  // namespace nvcr::test::fx
