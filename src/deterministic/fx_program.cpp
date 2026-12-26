#include "fx_program.hpp"

#include "../common/json.hpp"
#include "../common/sha256.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>

namespace nvcr::deterministic::fx {
namespace {

constexpr std::string_view subsystem = "deterministic.fx";
constexpr std::string_view format = "nvcr.fx-program.v1";
using Json = detail::json::Value;

Error invalid(std::string message) {
    return Error(ErrorCode::invalid_argument, "fx program: " + std::move(message), std::string(subsystem));
}

Error stage_failure(std::string message) {
    return Error(ErrorCode::malformed_bitstream, "exact numerics: " + std::move(message), std::string(subsystem));
}

Result<std::int64_t> integer(const Json& object, std::string_view key) {
    const auto* value = object.find(key);
    if (value == nullptr || !value->integer_value) return invalid("field '" + std::string(key) + "' must be an integer");
    return *value->integer_value;
}

Result<int> small(const Json& object, std::string_view key, std::int64_t lo, std::int64_t hi) {
    auto value = integer(object, key);
    if (!value) return value.error();
    if (value.value() < lo || value.value() > hi) return invalid("field '" + std::string(key) + "' out of range");
    return static_cast<int>(value.value());
}

// A [byte offset, element count] reference into the data file.
template <typename T>
Result<std::vector<T>> array(const Json& object, std::string_view key, const std::string& data) {
    const auto* value = object.find(key);
    if (value == nullptr || value->array_value.size() != 2 || !value->array_value[0].integer_value ||
        !value->array_value[1].integer_value) {
        return invalid("field '" + std::string(key) + "' must be [offset, count]");
    }
    const auto offset = *value->array_value[0].integer_value;
    const auto count = *value->array_value[1].integer_value;
    if (offset < 0 || count < 0 || static_cast<std::uint64_t>(offset) > data.size() ||
        static_cast<std::uint64_t>(count) > (data.size() - static_cast<std::size_t>(offset)) / sizeof(T)) {
        return invalid("field '" + std::string(key) + "' lies outside the data file");
    }
    std::vector<T> out(static_cast<std::size_t>(count));
    std::memcpy(out.data(), data.data() + offset, out.size() * sizeof(T));
    return out;
}

template <typename T>
bool within(const std::vector<T>& values, std::int64_t lo, std::int64_t hi) {
    for (const auto v : values) {
        if (v < lo || v > hi) return false;
    }
    return true;
}

const std::map<std::string, Op, std::less<>> op_names{
    {"gemm", Op::gemm}, {"depthwise3x3", Op::depthwise3x3}, {"mul", Op::mul},
    {"affine", Op::affine}, {"add", Op::add}, {"sat_table", Op::sat_table},
    {"delta", Op::delta}, {"clamp", Op::clamp}, {"concat", Op::concat}, {"slice", Op::slice},
    {"pixel_shuffle", Op::pixel_shuffle}, {"pixel_unshuffle", Op::pixel_unshuffle}, {"im2col", Op::im2col},
    {"param_row", Op::param_row}, {"crop_like", Op::crop_like},
    {"gemm8", Op::gemm8}, {"depthwise8", Op::depthwise8}, {"rescale", Op::rescale}, {"pixels", Op::pixels},
    {"from_pixels", Op::from_pixels}, {"pad", Op::pad},
};
const std::map<std::string, Type, std::less<>> type_names{{"int32", Type::int32}, {"wide", Type::wide}, {"byte", Type::byte}};

std::size_t input_count(Op op) {
    switch (op) {
    case Op::mul:
    case Op::add:
    case Op::concat:
    case Op::crop_like:
        return 2;
    default:
        return 1;
    }
}

std::int64_t highest(Type type) { return type == Type::int32 ? stored_max : type == Type::wide ? wide_max : 127; }
std::int64_t lowest(Type type) { return type == Type::int32 ? -stored_max : type == Type::wide ? wide_min : -128; }

bool moderate(const std::vector<float>& values) {
    return std::all_of(values.begin(), values.end(), [](float v) { return std::fabs(v) <= gemm8_reach; });
}

// The ops of nvcr.fx.v2.
Result<void> parse_on_bytes(const Json& json, const Program& program, const std::string& data, Node& node) {
    const auto type = [&](std::size_t k) { return program.type(node.inputs[k]); };
    const auto out = program.type(node.output);
    const auto channels = static_cast<std::size_t>(program.tensor_channels[node.output]);
    if (node.op == Op::pixels) {
        auto factor = small(json, "factor", 4, 16);
        auto starts = array<std::int32_t>(json, "starts", data);
        if (!factor) return factor.error();
        if (!starts) return starts.error();
        const auto f = factor.value(), given = program.tensor_channels[node.inputs[0]];
        const bool alike = std::all_of(node.inputs.begin(), node.inputs.end(), [&](std::size_t id) {
            return program.type(id) == Type::byte && program.tensor_channels[id] == given;
        });
        const bool inside = std::all_of(starts.value().begin(), starts.value().end(), [&](std::int32_t start) {
            return start >= 0 && start % 16 == 0 && start <= given - f * f;
        });
        if ((f != 4 && f != 8 && f != 16) || !alike || !inside || out != Type::int32 ||
            channels != node.inputs.size() * starts.value().size()) {
            return invalid("pixels parameters do not match its tensors");
        }
        node.pixels = {f, std::move(starts.value())};
        return {};
    }
    if (node.op == Op::from_pixels || node.op == Op::pad) {
        const bool pad = node.op == Op::pad;
        auto factor = small(json, "factor", pad ? 2 : 4, 16);
        if (!factor) return factor.error();
        node.factor = factor.value();
        const auto cells = pad ? 1U : static_cast<std::size_t>(node.factor * node.factor);
        if ((!pad && node.factor != 4 && node.factor != 8 && node.factor != 16) || type(0) != Type::int32 ||
            out != (pad ? Type::int32 : Type::byte) ||
            channels != cells * static_cast<std::size_t>(program.tensor_channels[node.inputs[0]])) {
            return invalid("from_pixels or pad parameters do not match its tensors");
        }
        return {};
    }
    if (node.op != Op::rescale) {
        auto weights = array<std::int8_t>(json, "weights", data);
        if (!weights) return weights.error();
        (node.op == Op::gemm8 ? node.gemm8.weights : node.depthwise8.weights) = std::move(weights.value());
    }
    auto factor = array<float>(json, "factor", data);
    auto constant = array<float>(json, "constant", data);
    if (!factor) return factor.error();
    if (!constant) return constant.error();
    if (!moderate(factor.value()) || !moderate(constant.value())) return invalid("a factor or constant is too large");
    switch (node.op) {
    case Op::gemm8: {
        auto& g = node.gemm8;
        auto in = small(json, "in_channels", 1, gemm8_inputs);
        auto rows = small(json, "out_channels", 1, 1 << 20);
        auto group = small(json, "group", 1, 4);
        for (const auto* check : {&in, &rows, &group}) {
            if (!*check) return check->error();
        }
        g.in_channels = in.value();
        g.out_channels = rows.value();
        g.group = group.value();
        g.factor = std::move(factor.value());
        g.constant = std::move(constant.value());
        g.curve = json.find("slope") != nullptr;
        const auto count = static_cast<std::size_t>(g.out_channels);
        // Which set of factors a last layer uses can depend on one more input.
        const bool chosen = node.inputs.size() > 1U && type(node.inputs.size() - 1U) == Type::int32;
        const auto residuals = node.inputs.size() - (chosen ? 2U : 1U);
        if (g.curve) {
            auto slope = array<float>(json, "slope", data);
            auto scale = array<float>(json, "scale", data);
            auto offset = array<float>(json, "offset", data);
            for (const auto* check : {&slope, &scale, &offset}) {
                if (!*check) return check->error();
                if (!moderate(check->value())) return invalid("a slope, scale or offset is too large");
            }
            if (slope.value().size() != 1U) return invalid("gemm8 has one slope");
            g.slope = slope.value()[0];
            g.scale = std::move(scale.value());
            g.offset = std::move(offset.value());
        } else if (residuals > 0U) {
            auto ratio = array<float>(json, "ratio", data);
            if (!ratio) return ratio.error();
            if (!moderate(ratio.value())) return invalid("a ratio is too large");
            g.ratio = std::move(ratio.value());
        }
        const auto shared = g.curve ? (count + gemm8_shared - 1U) / gemm8_shared : 0U;
        const auto one_set = count * static_cast<std::size_t>(g.in_channels);
        const auto sets = chosen ? g.factor.size() / count : 1U;
        if (g.group == 3 || g.out_channels % g.group != 0 || channels * static_cast<std::size_t>(g.group) != count ||
            sets == 0U || (g.weights.size() != one_set && g.weights.size() != sets * one_set) || g.factor.size() != sets * count ||
            g.constant.size() != sets * count || g.ratio.size() != residuals * count || g.scale.size() != shared || g.offset.size() != shared ||
            (!g.curve && g.group != 1) || (chosen && program.tensor_channels[node.inputs.back()] != 1)) {
            return invalid("gemm8 parameters do not match its shape");
        }
        const bool plain = std::all_of(node.inputs.begin() + 1, node.inputs.end() - (chosen ? 1 : 0),
                                       [&](std::size_t id) { return program.type(id) == Type::wide; });
        const bool last = !g.curve && out != Type::wide;  // reads all bits: of wide numbers, if it makes bytes
        if (type(0) == Type::int32 || (last && out == Type::byte && type(0) != Type::wide) || !plain ||
            (g.curve && out != Type::byte) || (out != Type::wide && residuals > 0U) || (chosen && !last)) {
            return invalid("gemm8 between tensors of the wrong types");
        }
        return {};
    }
    case Op::depthwise8: {
        auto outside = array<std::int8_t>(json, "outside", data);
        if (!outside) return outside.error();
        auto& d = node.depthwise8;
        d.factor = std::move(factor.value());
        d.constant = std::move(constant.value());
        d.outside = std::move(outside.value());
        if (d.weights.size() != 9U * channels || d.factor.size() != channels || d.constant.size() != channels ||
            d.outside.size() != channels || type(0) != Type::byte || out != Type::byte) {
            return invalid("depthwise8 parameters do not match its tensors");
        }
        return {};
    }
    default: {
        auto& r = node.rescale;
        r.factor = std::move(factor.value());
        r.constant = std::move(constant.value());
        const bool chosen = node.inputs.size() == 2U;
        if (r.factor.empty() || r.factor.size() % channels != 0U || r.constant.size() != r.factor.size() ||
            (!chosen && r.factor.size() != channels) ||
            (chosen && (type(1) != Type::int32 || program.tensor_channels[node.inputs[1]] != 1))) {
            return invalid("rescale parameters do not match its tensors");
        }
        return {};
    }
    }
}

// Reads one node's parameters and checks the spec's load-time bounds.
Result<Node> parse_node(const Json& json, const Program& program, const std::string& data) {
    Node node;
    const auto* op = json.find("op");
    const auto found = op ? op_names.find(op->string_value) : op_names.end();
    if (found == op_names.end()) return invalid("unknown op");
    node.op = found->second;
    const auto* inputs = json.find("inputs");
    if (inputs == nullptr) return invalid("node without inputs");
    for (const auto& input : inputs->array_value) {
        if (!input.integer_value || *input.integer_value < 0 ||
            static_cast<std::size_t>(*input.integer_value) >= program.tensor_names.size()) {
            return invalid("node input out of range");
        }
        node.inputs.push_back(static_cast<std::size_t>(*input.integer_value));
    }
    // Up to two residuals, or the index of a set of factors; the index of a row of scales; more pictures.
    const std::size_t extra = node.op == Op::gemm || node.op == Op::gemm8 ? 2 : node.op == Op::rescale ? 1
        : node.op == Op::pixels ? 63 : 0;
    if (node.inputs.size() < input_count(node.op) || node.inputs.size() > input_count(node.op) + extra) {
        return invalid("wrong number of node inputs");
    }
    auto output = small(json, "output", 0, static_cast<std::int64_t>(program.tensor_names.size()) - 1);
    if (!output) return output.error();
    node.output = static_cast<std::size_t>(output.value());
    if (node.op >= Op::gemm8) {
        if (auto parsed = parse_on_bytes(json, program, data, node); !parsed) return parsed.error();
        return node;
    }
    // All of nvcr.fx.v1's ops are on int32. Those that only move numbers can do that with others too, which are put
    // together in whole groups of 32 channels. Bytes and the upper bytes of wide numbers can lie side by side.
    const auto from = program.type(node.inputs[0]), to = program.type(node.output);
    bool fits = std::all_of(node.inputs.begin(), node.inputs.end(), [&](std::size_t id) { return program.type(id) == to; });
    switch (node.op) {
    case Op::concat:
        if (to == Type::byte) fits = from != Type::int32 && program.type(node.inputs[1]) != Type::int32;
        fits = fits && (to == Type::int32 || program.tensor_channels[node.inputs[0]] % 32 == 0);
        break;
    case Op::crop_like: fits = from == to; break;  // of the other input only the size matters
    case Op::im2col: break;
    case Op::pixel_shuffle:
    case Op::pixel_unshuffle: fits = fits && to != Type::wide; break;
    default: fits = fits && to == Type::int32;
    }
    if (!fits) return invalid("a node of nvcr.fx.v1 on tensors of the wrong types");
    const auto delta_ok = [&](int index) { return index >= -1 && index < static_cast<int>(program.delta_tables.size()); };

    switch (node.op) {
    case Op::gemm: {
        auto& g = node.gemm;
        auto in = small(json, "in_channels", 1, 1 << 20);
        auto out = small(json, "out_channels", 1, 1 << 20);
        auto group = small(json, "group", 1, 4);
        auto input_shift = small(json, "input_shift", 0, 30);
        auto table = small(json, "delta_table", -1, 1 << 20);
        auto weights = array<std::int16_t>(json, "weights", data);
        auto bias = array<std::int64_t>(json, "bias", data);
        auto shift = array<std::int32_t>(json, "shift", data);
        for (const auto* check : {&in, &out, &group, &input_shift, &table}) {
            if (!*check) return check->error();
        }
        if (!weights) return weights.error();
        if (!bias) return bias.error();
        if (!shift) return shift.error();
        g.in_channels = in.value();
        g.out_channels = out.value();
        g.group = group.value();
        g.input_shift = input_shift.value();
        node.delta_table = table.value();
        g.weights.assign(weights.value().begin(), weights.value().end());
        g.bias = std::move(bias.value());
        g.shift = std::move(shift.value());
        const auto rows = static_cast<std::size_t>(g.out_channels);
        if (g.group == 3 || g.out_channels % g.group != 0 || !delta_ok(node.delta_table) ||
            g.weights.size() != rows * static_cast<std::size_t>(g.in_channels) || g.bias.size() != rows ||
            g.shift.size() != rows) {
            return invalid("gemm parameters do not match its shape");
        }
        if (!within(g.weights, -digit2_max, digit2_max) || !within(g.bias, -(std::int64_t{1} << 52), std::int64_t{1} << 52) ||
            !within(g.shift, 1, 31)) {
            return invalid("gemm weights, bias or shifts exceed the profile's bounds");
        }
        break;
    }
    case Op::depthwise3x3: {
        auto weights = array<std::int32_t>(json, "weights", data);
        auto bias = array<std::int64_t>(json, "bias", data);
        auto shift = array<std::int32_t>(json, "shift", data);
        if (!weights) return weights.error();
        if (!bias) return bias.error();
        if (!shift) return shift.error();
        node.depthwise = {std::move(weights.value()), std::move(bias.value()), std::move(shift.value())};
        const auto channels = static_cast<std::size_t>(program.tensor_channels[node.inputs[0]]);
        const auto& d = node.depthwise;
        if (d.weights.size() != channels * 9 || d.bias.size() != channels || d.shift.size() != channels ||
            !within(d.weights, -(1 << 24), 1 << 24) || !within(d.bias, -(std::int64_t{1} << 52), std::int64_t{1} << 52) ||
            !within(d.shift, 0, 31)) {
            return invalid("depthwise parameters exceed the profile's bounds");
        }
        break;
    }
    case Op::mul: {
        auto shift = small(json, "shift", 0, 31);
        if (!shift) return shift.error();
        node.shift = shift.value();
        const auto b = program.tensor_channels[node.inputs[1]];
        if (b != 1 && b != program.tensor_channels[node.inputs[0]]) return invalid("mul factor channels");
        break;
    }
    case Op::param_row: {
        auto rows = array<std::int64_t>(json, "rows", data);
        if (!rows) return rows.error();
        node.rows = std::move(rows.value());
        const auto channels = static_cast<std::size_t>(program.tensor_channels[node.output]);
        if (program.tensor_channels[node.inputs[0]] != 1 || node.rows.empty() || node.rows.size() % channels != 0 ||
            !within(node.rows, -(1 << 24), 1 << 24)) {
            return invalid("param_row table does not match its output or exceeds 2^24");
        }
        break;
    }
    case Op::affine: {
        auto alpha = integer(json, "alpha");
        auto beta = integer(json, "beta");
        auto shift = small(json, "shift", 0, 31);
        if (!alpha) return alpha.error();
        if (!beta) return beta.error();
        if (!shift) return shift.error();
        node.alpha = alpha.value();
        node.beta = beta.value();
        node.shift = shift.value();
        if (node.alpha < -(1 << 24) || node.alpha > (1 << 24) || node.beta < -(std::int64_t{1} << 52) ||
            node.beta > (std::int64_t{1} << 52)) {
            return invalid("affine parameters exceed the profile's bounds");
        }
        break;
    }
    case Op::sat_table: {
        auto table = array<std::int32_t>(json, "table", data);
        auto top = integer(json, "top");
        if (!table) return table.error();
        if (!top) return top.error();
        node.table = std::move(table.value());
        node.hi = top.value();
        if (node.table.empty() || node.table.size() % 2 != 0 || node.hi < INT32_MIN || node.hi > INT32_MAX) {
            return invalid("sat_table needs an even, non-empty table");
        }
        break;
    }
    case Op::delta: {
        auto table = small(json, "delta_table", 0, 1 << 20);
        if (!table) return table.error();
        node.delta_table = table.value();
        if (!delta_ok(node.delta_table)) return invalid("delta table out of range");
        break;
    }
    case Op::clamp: {
        auto lo = integer(json, "lo");
        auto hi = integer(json, "hi");
        if (!lo) return lo.error();
        if (!hi) return hi.error();
        node.lo = lo.value();
        node.hi = hi.value();
        if (node.lo > node.hi || node.lo < INT32_MIN || node.hi > INT32_MAX) return invalid("clamp bounds invalid");
        break;
    }
    case Op::slice: {
        auto begin = small(json, "begin", 0, 1 << 20);
        auto end = small(json, "end", 1, 1 << 20);
        if (!begin) return begin.error();
        if (!end) return end.error();
        node.begin = begin.value();
        node.end = end.value();
        if (node.begin >= node.end || node.end > program.tensor_channels[node.inputs[0]]) {
            return invalid("slice range invalid");
        }
        break;
    }
    case Op::pixel_shuffle:
    case Op::pixel_unshuffle: {
        auto factor = small(json, "factor", 2, 16);
        if (!factor) return factor.error();
        node.factor = factor.value();
        break;
    }
    case Op::im2col: {
        auto kernel = small(json, "kernel", 2, 3);
        auto stride = small(json, "stride", 1, 2);
        if (!kernel) return kernel.error();
        if (!stride) return stride.error();
        node.kernel = kernel.value();
        node.stride = stride.value();
        if (node.kernel == 2 && node.stride != 2) return invalid("im2col 2x2 needs stride 2");
        if (to != Type::int32) {
            auto outside = array<std::int32_t>(json, "outside", data);
            if (!outside) return outside.error();
            node.outside = std::move(outside.value());
            if (node.outside.size() != static_cast<std::size_t>(program.tensor_channels[node.inputs[0]]) ||
                !within(node.outside, lowest(to), highest(to))) {
                return invalid("im2col has the wrong numbers around its picture");
            }
        }
        break;
    }
    case Op::add:
    case Op::concat:
    case Op::crop_like:
    default:
        break;
    }
    return node;
}

// Of what is wide, the `drop` lowest bits stay behind.
Tensor concat(const Tensor& a, int drop_a, const Tensor& b, int drop_b) {
    Tensor y{a.channels + b.channels, a.height, a.width, {}};
    y.values.reserve(a.values.size() + b.values.size());
    for (const auto v : a.values) y.values.push_back(v >> drop_a);
    for (const auto v : b.values) y.values.push_back(v >> drop_b);
    return y;
}

Tensor slice(const Tensor& x, int begin, int end) {
    const auto plane = x.plane();
    Tensor y{end - begin, x.height, x.width, {}};
    y.values.assign(x.values.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(begin) * plane),
                    x.values.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(end) * plane));
    return y;
}

// PyTorch pixel_shuffle / pixel_unshuffle: in[c r^2 + i r + j][y][x] <-> out[c][y r + i][x r + j].
Tensor shuffle(const Tensor& x, int r, bool up) {
    Tensor y = up ? Tensor{x.channels / (r * r), x.height * r, x.width * r, {}}
                  : Tensor{x.channels * r * r, x.height / r, x.width / r, {}};
    y.values.resize(x.values.size());
    const Tensor& deep = up ? x : y;  // the tensor with r^2 channels per output channel
    for (std::int32_t c = 0; c < deep.channels; ++c) {
        const int base = c / (r * r);
        const int i = (c / r) % r;
        const int j = c % r;
        for (std::int32_t yy = 0; yy < deep.height; ++yy) {
            for (std::int32_t xx = 0; xx < deep.width; ++xx) {
                const auto d = (static_cast<std::size_t>(c) * static_cast<std::size_t>(deep.height) + static_cast<std::size_t>(yy)) *
                        static_cast<std::size_t>(deep.width) + static_cast<std::size_t>(xx);
                const auto wide_w = static_cast<std::size_t>(deep.width) * static_cast<std::size_t>(r);
                const auto wide_h = static_cast<std::size_t>(deep.height) * static_cast<std::size_t>(r);
                const auto s = (static_cast<std::size_t>(base) * wide_h + static_cast<std::size_t>(yy * r + i)) * wide_w +
                    static_cast<std::size_t>(xx * r + j);
                if (up) {
                    y.values[s] = x.values[d];
                } else {
                    y.values[d] = x.values[s];
                }
            }
        }
    }
    return y;
}

// Channels (c, i, j) of the k x k taps; zero outside unless there are numbers for that. 3x3: padding 1; 2x2: padding 0.
Tensor im2col(const Tensor& x, int k, int stride, const std::vector<std::int32_t>& outside) {
    const int pad = k == 3 ? 1 : 0;
    const int h = (x.height + 2 * pad - k) / stride + 1;
    const int w = (x.width + 2 * pad - k) / stride + 1;
    Tensor y{x.channels * k * k, h, w, {}};
    y.values.assign(static_cast<std::size_t>(y.channels) * y.plane(), 0);
    for (std::int32_t c = 0; c < x.channels; ++c) {
        for (int i = 0; i < k; ++i) {
            for (int j = 0; j < k; ++j) {
                const auto out_c = static_cast<std::size_t>((c * k + i) * k + j);
                if (!outside.empty()) {
                    std::fill_n(y.values.begin() + static_cast<std::ptrdiff_t>(out_c * y.plane()), y.plane(), outside[static_cast<std::size_t>(c)]);
                }
                for (int oy = 0; oy < h; ++oy) {
                    for (int ox = 0; ox < w; ++ox) {
                        const int iy = oy * stride - pad + i;
                        const int ix = ox * stride - pad + j;
                        if (iy < 0 || iy >= x.height || ix < 0 || ix >= x.width) continue;
                        y.values[out_c * y.plane() + static_cast<std::size_t>(oy * w + ox)] =
                            x.values[static_cast<std::size_t>(c) * x.plane() + static_cast<std::size_t>(iy * x.width + ix)];
                    }
                }
            }
        }
    }
    return y;
}

}  // namespace

Result<std::string> program_digest(const std::filesystem::path& directory, std::string_view stage) {
    return detail::sha256_file(directory / (std::string(stage) + ".fxprog.json"), subsystem);
}

Result<Program> load_program(const std::filesystem::path& directory, std::string_view stage, std::string_view profile) {
    auto json = detail::json::parse_file(directory / (std::string(stage) + ".fxprog.json"), subsystem);
    if (!json) return json.error();
    const auto& root = json.value();
    const auto* format_value = root.find("format");
    const auto* made_for = root.find("profile");
    const auto* data_info = root.find("data");
    if (format_value == nullptr || format_value->string_value != format || data_info == nullptr || made_for == nullptr ||
        !numerics::is_fx(made_for->string_value)) {
        return invalid("not an nvcr.fx-program.v1 program for nvcr.fx.v1 or nvcr.fx.v2");
    }
    const bool second = made_for->string_value == numerics::fx_v2;
    if (second && profile != numerics::fx_v2) {
        return invalid(std::string(stage) + " is a program for nvcr.fx.v2, not for " + std::string(profile));
    }
    const auto* file = data_info->find("file");
    const auto* sha = data_info->find("sha256");
    if (file == nullptr || sha == nullptr || file->string_value.find('/') != std::string::npos) {
        return invalid("data file reference invalid");
    }
    const auto data_path = directory / file->string_value;
    std::ifstream stream(data_path, std::ios::binary | std::ios::ate);
    std::string data(stream ? static_cast<std::size_t>(stream.tellg()) : 0U, '\0');
    stream.seekg(0);
    if (!stream.read(data.data(), static_cast<std::streamsize>(data.size()))) {
        return Error(ErrorCode::io_error, "cannot read " + data_path.string(), std::string(subsystem));
    }
    if (detail::sha256_text(data) != sha->string_value) {
        return Error(ErrorCode::digest_mismatch, "fx program data digest mismatch: " + data_path.string(),
                     std::string(subsystem));
    }

    Program program;
    program.name = std::string(stage);
    auto fa = small(root, "fa", 0, 24);
    if (!fa) return fa.error();
    program.fa = fa.value();
    const auto* tensors = root.find("tensors");
    if (tensors == nullptr || tensors->array_value.empty()) return invalid("program without tensors");
    for (const auto& tensor : tensors->array_value) {
        const auto* name = tensor.find("name");
        auto channels = small(tensor, "channels", 1, 1 << 20);
        if (name == nullptr || !channels) return invalid("tensor needs a name and channels");
        const auto* type = tensor.find("type");
        const auto known = type == nullptr ? type_names.find("int32") : type_names.find(type->string_value);
        if (known == type_names.end() || (known->second != Type::int32 && !second)) return invalid("tensor of an unknown type");
        program.tensor_names.push_back(name->string_value);
        program.tensor_channels.push_back(channels.value());
        program.tensor_types.push_back(known->second);
    }
    for (const auto* key : {"inputs", "outputs"}) {
        const auto* list = root.find(key);
        if (list == nullptr || list->array_value.empty()) return invalid(std::string(key) + " missing");
        for (const auto& id : list->array_value) {
            if (!id.integer_value || *id.integer_value < 0 ||
                static_cast<std::size_t>(*id.integer_value) >= program.tensor_names.size()) {
                return invalid(std::string(key) + " out of range");
            }
            (std::string_view(key) == "inputs" ? program.inputs : program.outputs)
                .push_back(static_cast<std::size_t>(*id.integer_value));
        }
    }
    if (const auto* tables = root.find("delta_tables")) {
        for (const auto& table : tables->array_value) {
            auto h = integer(table, "h");
            auto shift = small(table, "shift", 0, 30);
            auto dc = array<std::int16_t>(table, "dc", data);
            if (!h || !shift || !dc) return invalid("delta table needs h, shift and dc");
            if (h.value() < 0 || h.value() > stored_max ||
                dc.value().size() != static_cast<std::size_t>(((2 * h.value()) >> shift.value()) + 1)) {
                return invalid("delta table size does not match h and shift");
            }
            program.delta_tables.push_back({h.value(), shift.value(), std::move(dc.value())});
        }
    }
    const auto* nodes = root.find("nodes");
    if (nodes == nullptr || nodes->array_value.empty()) return invalid("program without nodes");
    for (const auto& json_node : nodes->array_value) {
        auto node = parse_node(json_node, program, data);
        if (!node) return node.error();
        if (node.value().op >= Op::gemm8 && !second) return invalid("an op of nvcr.fx.v2 in a program for nvcr.fx.v1");
        program.nodes.push_back(std::move(node.value()));
    }
    return program;
}

std::vector<std::size_t> waypoints(const Program& program, std::size_t output) {
    std::vector<std::size_t> last_use(program.tensor_names.size(), 0);  // the node after it; 0: nobody needs the tensor
    last_use[output] = program.nodes.size() + 1U;
    for (std::size_t at = program.nodes.size(); at-- > 0U;) {
        if (last_use[program.nodes[at].output] == 0U) continue;
        for (const auto id : program.nodes[at].inputs) last_use[id] = std::max(last_use[id], at + 1U);
    }
    std::vector<std::size_t> found;
    std::vector<std::size_t> live;
    for (std::size_t at = 0; at < program.nodes.size() && program.nodes[at].output != output; ++at) {
        if (last_use[program.nodes[at].output] == 0U) continue;
        live.push_back(program.nodes[at].output);
        std::erase_if(live, [&](std::size_t id) { return last_use[id] <= at + 1U; });
        if (live.size() == 1U && (found.empty() || found.back() != live[0])) found.push_back(live[0]);
    }
    return found;
}

Result<std::vector<Tensor>> run(const Program& program, std::span<const Tensor> inputs, Kernels kernels) {
    if (inputs.size() != program.inputs.size()) return invalid(program.name + ": wrong number of inputs");
    std::vector<std::optional<Tensor>> tensors(program.tensor_names.size());
    for (std::size_t slot = 0; slot < inputs.size(); ++slot) {
        const auto id = program.inputs[slot];
        const auto& x = inputs[slot];
        if (x.channels != program.tensor_channels[id] || x.values.size() != static_cast<std::size_t>(x.channels) * x.plane()) {
            return invalid(program.name + ": input " + program.tensor_names[id] + " has the wrong shape");
        }
        const auto type = program.type(id);
        for (const auto v : x.values) {
            if (v > highest(type) || v < lowest(type)) return stage_failure(program.name + ": input value out of range");
        }
        tensors[id] = x;
    }
    for (const auto& node : program.nodes) {
        std::vector<const Tensor*> in;
        for (const auto id : node.inputs) {
            if (!tensors[id]) return invalid(program.name + ": tensor read before it is written");
            in.push_back(&*tensors[id]);
        }
        const Tensor& x = *in[0];
        const bool sized = node.op == Op::gemm || node.op == Op::gemm8 || node.op == Op::add || node.op == Op::concat ||
            node.op == Op::pixels;
        // Which row or set of parameters a node uses, where one more input says so.
        const bool chosen = (node.op == Op::rescale || node.op == Op::gemm8) && in.size() > 1U &&
            program.type(node.inputs.back()) == Type::int32;
        std::size_t set = 0;
        if (chosen) {
            const auto rows = (node.op == Op::gemm8 ? node.gemm8.factor.size() : node.rescale.factor.size()) /
                static_cast<std::size_t>(program.tensor_channels[node.output]);
            const std::int32_t row = in.back()->values.size() == 1U ? in.back()->values[0] : -1;
            if (row < 0 || static_cast<std::size_t>(row) >= rows) {
                return stage_failure(program.name + ": qp outside the parameter table");
            }
            set = static_cast<std::size_t>(row);
            in.pop_back();
        }
        for (const auto* t : in) {
            if (sized && (t->height != x.height || t->width != x.width)) {
                return invalid(program.name + ": node inputs differ in size");
            }
        }
        Result<Tensor> y = Tensor{};
        switch (node.op) {
        case Op::gemm: {
            Gemm op = node.gemm;
            op.activation = node.delta_table >= 0 ? &program.delta_tables[static_cast<std::size_t>(node.delta_table)] : nullptr;
            if (x.channels != op.in_channels) return invalid(program.name + ": gemm input channels");
            for (std::size_t r = 1; r < in.size(); ++r) {
                if (in[r]->channels != op.out_channels / op.group) return invalid(program.name + ": residual channels");
            }
            const auto residuals = std::span<const Tensor* const>(in).subspan(1);
            y = kernels == Kernels::tiled ? gemm_tiled(op, x, residuals) : gemm(op, x, residuals);
            break;
        }
        case Op::depthwise3x3:
            y = kernels == Kernels::tiled ? depthwise3x3_tiled(node.depthwise, x) : depthwise3x3(node.depthwise, x);
            break;
        case Op::mul: {
            const Tensor& b = *in[1];
            if (b.plane() != 1 && (b.height != x.height || b.width != x.width)) {
                return invalid(program.name + ": mul factor size");
            }
            y = mul(x, b, node.shift);
            break;
        }
        case Op::param_row: {
            const auto channels = static_cast<std::size_t>(program.tensor_channels[node.output]);
            if (x.values.size() != 1 || x.values[0] < 0 ||
                static_cast<std::size_t>(x.values[0]) >= node.rows.size() / channels) {
                return stage_failure(program.name + ": qp outside the parameter table");
            }
            const auto row = static_cast<std::size_t>(x.values[0]) * channels;
            Tensor out{static_cast<std::int32_t>(channels), 1, 1, {}};
            for (std::size_t c = 0; c < channels; ++c) out.values.push_back(static_cast<std::int32_t>(node.rows[row + c]));
            y = std::move(out);
            break;
        }
        case Op::crop_like: {
            const Tensor& ref = *in[1];
            if (ref.height > x.height || ref.width > x.width) return invalid(program.name + ": crop larger than input");
            Tensor out{x.channels, ref.height, ref.width, {}};
            for (std::int32_t c = 0; c < x.channels; ++c) {
                for (std::int32_t row = 0; row < ref.height; ++row) {
                    const auto from = x.values.begin() +
                        static_cast<std::ptrdiff_t>((static_cast<std::size_t>(c) * static_cast<std::size_t>(x.height) +
                                                     static_cast<std::size_t>(row)) * static_cast<std::size_t>(x.width));
                    out.values.insert(out.values.end(), from, from + ref.width);
                }
            }
            y = std::move(out);
            break;
        }
        case Op::affine: y = affine(x, node.alpha, node.beta, node.shift); break;
        case Op::add:
            if (in[1]->channels != x.channels) return invalid(program.name + ": add channels");
            y = add(x, *in[1]);
            break;
        case Op::sat_table: y = sat_table(x, node.table, static_cast<std::int32_t>(node.hi)); break;
        case Op::delta: y = delta(x, program.delta_tables[static_cast<std::size_t>(node.delta_table)]); break;
        case Op::clamp: y = clamp(x, static_cast<std::int32_t>(node.lo), static_cast<std::int32_t>(node.hi)); break;
        case Op::concat: {
            const auto drop = [&](std::size_t k) { return program.type(node.inputs[k]) == program.type(node.output) ? 0 : 4; };
            y = concat(x, drop(0), *in[1], drop(1));
            break;
        }
        case Op::slice: y = slice(x, node.begin, node.end); break;
        case Op::pixel_shuffle:
        case Op::pixel_unshuffle: {
            const int r = node.factor;
            const bool up = node.op == Op::pixel_shuffle;
            if (up ? x.channels % (r * r) != 0 : (x.height % r != 0 || x.width % r != 0)) {
                return invalid(program.name + ": pixel shuffle size");
            }
            y = shuffle(x, r, up);
            break;
        }
        case Op::im2col: y = im2col(x, node.kernel, node.stride, node.outside); break;
        case Op::gemm8:
            if (x.channels != node.gemm8.in_channels) return invalid(program.name + ": gemm8 input channels");
            for (std::size_t r = 1; r < in.size(); ++r) {
                if (in[r]->channels != node.gemm8.out_channels) return invalid(program.name + ": residual channels");
            }
            y = gemm8(node.gemm8, set, x, program.type(node.inputs[0]), program.type(node.output),
                      std::span<const Tensor* const>(in).subspan(1));
            break;
        case Op::depthwise8:
            if (x.channels != program.tensor_channels[node.output]) return invalid(program.name + ": depthwise8 channels");
            y = depthwise8(node.depthwise8, x);
            break;
        case Op::pixels:
            for (const auto* t : in) {
                if (t->channels != program.tensor_channels[node.inputs[0]]) return invalid(program.name + ": pixels channels");
            }
            y = pixels(node.pixels, in);
            break;
        case Op::from_pixels:
            if (x.height % node.factor != 0 || x.width % node.factor != 0) return invalid(program.name + ": from_pixels size");
            y = from_pixels(x, node.factor);
            break;
        case Op::pad: y = pad(x, node.factor); break;
        case Op::rescale:
            if (x.channels != program.tensor_channels[node.output]) return invalid(program.name + ": rescale channels");
            y = rescale(node.rescale, set, x, program.type(node.inputs[0]), program.type(node.output));
            break;
        }
        if (!y) return y.error();
        if (y.value().channels != program.tensor_channels[node.output]) {
            return invalid(program.name + ": node output has the wrong channel count");
        }
        tensors[node.output] = std::move(y.value());
    }
    std::vector<Tensor> outputs;
    for (const auto id : program.outputs) {
        if (!tensors[id]) return invalid(program.name + ": output not produced");
        outputs.push_back(*tensors[id]);
    }
    return outputs;
}

}  // namespace nvcr::deterministic::fx
