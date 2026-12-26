#include "fx_executor.hpp"

#include "fx_ops.hpp"
#include "memory.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <list>
#include <mutex>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace nvcr::cuda {
namespace {

namespace exact = deterministic::fx;
using exact::Op;
using exact::Type;

constexpr std::string_view subsystem = "cuda.fx";
constexpr std::size_t none = ~std::size_t{0};
constexpr std::size_t kept_plans = 16;  // per program
constexpr std::int64_t digit_offset = 32896;
constexpr int tile_positions = 16;            // a product reads whole tiles of digits,
constexpr std::size_t digit_slack = 1024;     // and 128 inputs at a time
// Blocks run in strips of rows, so that their tensors stay in the GPU's cache: a few blocks in a row take turns, each
// some rows behind the one before because its filter reads beyond its strip.
// shortcut: sized for the 36 MB cache of an RTX 4070, and no other size was faster on a Jetson Orin Nano; measure before
// tuning it for other GPUs.
constexpr std::size_t strip_bytes = 13'000'000;
constexpr std::size_t chained_blocks = 3;  // each adds one whole tensor to the workspace
constexpr std::size_t block_nodes = 5;

Error failure(std::string message) {
    return Error(ErrorCode::backend_error, "exact programs: " + std::move(message), std::string(subsystem));
}
Error unusable(std::string message) {
    return Error(ErrorCode::invalid_argument, "exact programs: " + std::move(message), std::string(subsystem));
}
Error refused(std::string message) {
    return Error(ErrorCode::not_implemented, "exact programs: " + std::move(message), std::string(subsystem));
}
Result<void> check(cudaError_t status, const char* what) {
    if (status == cudaSuccess) return {};
    return failure(std::string(what) + ": " + cudaGetErrorString(status));
}

template <class T>
constexpr T round_up(T value, T multiple) { return (value + multiple - 1) / multiple * multiple; }
int positions(const Extent& extent) { return extent.height * extent.width; }

// ---- programs on the device -----------------------------------------------------------------------------------------

struct Node final {
    exact::Node is;                           // without its weights and tables
    fx::Product product;                      // gemm
    fx::SmallProduct small;                   // gemm8
    const fx::SmallFilter* filters{nullptr};  // depthwise8, and
    const std::int8_t* outside{nullptr};      // what lies around its picture
    const fx::Scaled* scaled{nullptr};        // rescale: by row, if there are several, and channel
    const fx::DepthwiseRow* filter{nullptr};  // depthwise3x3,
    bool check{false};                        // whether its results can leave the range
    const std::int32_t* table{nullptr};       // sat_table, param_row, pixels, im2col
    std::int64_t entries{0};                  // of that table, rows of `scaled`, or sets of a gemm8's parameters
    std::int64_t set_rows{0};                 // from one set to the next,
    std::int64_t set_weights{0};              // unless they share the weights
    const std::int16_t* curve{nullptr};       // delta
    int curve_reach{0};
    int curve_shift{0};
};

struct Plan;
struct Loaded final {
    std::string name;
    float one{1};  // 2^fa
    std::vector<std::string> tensor_names;
    std::vector<int> channels;
    std::vector<Type> types;
    std::vector<Node> nodes;
    std::vector<std::byte> host;  // the nodes' data until it is uploaded
    std::byte* device{nullptr};
    std::list<Plan> plans;        // most recently used first

    [[nodiscard]] std::size_t find(std::string_view tensor) const {
        return static_cast<std::size_t>(std::find(tensor_names.begin(), tensor_names.end(), tensor) - tensor_names.begin());
    }
    // Whether a node's last input says which row or set of its parameters it uses.
    [[nodiscard]] bool chooses(const exact::Node& is) const {
        return (is.op == Op::rescale || is.op == Op::gemm8) && is.inputs.size() > 1U && types[is.inputs.back()] == Type::int32;
    }
    // Room for some data, zeros so far. Returns its offset.
    std::size_t add(std::size_t bytes) {
        const auto offset = round_up(host.size(), std::size_t{256});
        host.resize(offset + bytes);
        return offset;
    }
    // Keeps a copy and returns its offset.
    template <class T>
    std::size_t keep(const std::vector<T>& values) {
        const auto offset = add(values.size() * sizeof(T));
        std::memcpy(host.data() + offset, values.data(), values.size() * sizeof(T));
        return offset;
    }
};

std::int64_t magnitude(std::int64_t value) { return value < 0 ? -value : value; }

// The largest magnitudes a gemm's rows can have before and after its activation, whatever the input.
struct RowBounds final {
    std::int64_t sum{0};  // of the products, bias and rounding, over 2^min(shift, 8)
    std::int64_t row{0};
};

RowBounds bounds(const exact::Gemm& op, std::size_t row) {
    const auto inputs = static_cast<std::size_t>(op.in_channels);
    std::int64_t weights = 0;
    for (std::size_t k = 0; k < inputs; ++k) weights += magnitude(op.weights[row * inputs + k]);
    const int shift = op.shift[row];
    const std::int64_t total = weights * exact::digit2_max + magnitude(op.bias[row]) + (std::int64_t{1} << (shift - 1));
    return {total >> std::min(shift, 8), (total >> shift) + 1};
}

constexpr int line_inputs = 16;  // 8 rows of them lie back to back

// Where a product kernel wants a row in its tile: a warp's 8 F rows are arranged so that each thread finishes 2 F neighbours.
int line_of(int row, int fragments, int tile_rows) {
    const int own = 2 * fragments;
    const int in_warp = row % (4 * own);
    const int j = in_warp % own;
    return row % tile_rows - in_warp + 8 * (j / 2) + 2 * (in_warp / own) + j % 2;
}

// The order in which product_kernel reads weights: tiles of rows; parts of the inputs; the low, then the high signed
// digits; 8 rows by 16 inputs back to back.
void arrange(const exact::Gemm& op, const fx::Product& layer, std::byte* weights, std::vector<fx::ProductRow>& rows) {
    const int tile_rows = 32 * layer.fragments;
    for (int row = 0; row < op.out_channels; ++row) {
        const int tile = row / tile_rows;
        const int line = line_of(row, layer.fragments, tile_rows);
        const auto r = static_cast<std::size_t>(row);
        const auto* from = op.weights.data() + r * static_cast<std::size_t>(op.in_channels);
        std::int64_t sum = 0;
        for (int input = 0; input < op.in_channels; input += line_inputs, from += line_inputs) {
            const int part = input / layer.part * layer.part;
            const int width = std::min(layer.part, layer.inputs - part);
            auto* low = weights + static_cast<std::size_t>(tile * layer.inputs + part) * static_cast<std::size_t>(layer.planes * tile_rows) +
                (line / 8 * (width / line_inputs) + (input - part) / line_inputs) * fx::line_bytes + line % 8 * line_inputs;
            auto* high = low + (layer.planes - 1) * tile_rows * width;  // over the low digits when those are all zero
            for (int k = 0; k < std::min(line_inputs, op.in_channels - input); ++k) {
                sum += from[k];
                low[k] = static_cast<std::byte>(from[k] & 255);  // as a signed digit, which the high one makes up for
                high[k] = static_cast<std::byte>((from[k] + 128) >> 8 & 255);
            }
        }
        const int shift = op.shift[r];
        const std::int64_t constant = op.bias[r] + (std::int64_t{1} << (shift - 1)) - digit_offset * sum;
        rows[r] = {static_cast<std::int32_t>(constant >> 8), static_cast<std::int32_t>(constant & 255), shift - 8, 0};
    }
}

Result<void> load_gemm(Node& node, const std::vector<exact::DeltaTable>& tables, std::vector<std::int64_t>& reach,
                       Loaded& program, std::vector<std::size_t>& offsets, int shared_bytes) {
    auto& op = node.is.gemm;
    auto& layer = node.product;
    layer.inputs = round_up(op.in_channels, 32);
    layer.planes = std::all_of(op.weights.begin(), op.weights.end(), [](std::int16_t w) { return w % 256 == 0; }) ? 1 : 2;
    // Four fragments per warp reuse the inputs best, which is worth a fifth more rows to fill the last tile. Two hold
    // the weights of more inputs.
    const auto fit = [&](int fragments) { return layer.inputs <= fx::resident_inputs(fragments, layer.planes, shared_bytes); };
    const int unused = round_up(op.out_channels, 128) - op.out_channels;
    layer.fragments = (unused >= 64 && 5 * unused > op.out_channels) || (!fit(4) && fit(2)) ? 2 : 4;
    layer.part = fit(layer.fragments) ? layer.inputs : fx::product_part;
    layer.row_tiles = (op.out_channels + 32 * layer.fragments - 1) / (32 * layer.fragments);
    layer.group = op.group;

    std::int64_t largest = 0;
    std::int64_t widest = 0;
    for (std::size_t row = 0; row < static_cast<std::size_t>(op.out_channels); ++row) {
        const auto limit = bounds(op, row);
        largest = std::max(largest, limit.row);
        widest = std::max(widest, limit.sum);
        layer.fine = layer.fine || op.shift[row] < 8;
    }
    std::int64_t added = 0;
    if (node.is.delta_table >= 0) {
        const auto& table = tables[static_cast<std::size_t>(node.is.delta_table)];
        layer.table_reach = static_cast<int>(table.h);
        layer.table_shift = table.shift;
        for (const auto value : table.dc) added = std::max(added, magnitude(value));
        widest += table.h;
    }
    if (op.in_channels > 65536 || widest >= std::numeric_limits<std::int32_t>::max()) {
        return refused(program.name + ": the sums of " + program.tensor_names[node.is.output] + " need more than 32 bits");
    }
    layer.check_rows = largest >= exact::gemm_limit;
    std::int64_t sum = (std::min(largest, exact::gemm_limit) + added) * op.group;
    for (std::size_t k = 1; k < node.is.inputs.size(); ++k) sum += reach[node.is.inputs[k]];
    layer.check_sums = sum > exact::stored_max;
    reach[node.is.output] = std::min(sum, exact::stored_max);

    std::vector<fx::ProductRow> rows(static_cast<std::size_t>(layer.row_tiles * 32 * layer.fragments));
    const auto weights = program.add(rows.size() * static_cast<std::size_t>(layer.inputs * layer.planes));
    arrange(op, layer, program.host.data() + weights, rows);
    offsets = {weights, program.keep(rows)};
    op.weights = {};
    op.bias = {};
    op.shift = {};
    return {};
}

void load_depthwise(Node& node, std::vector<std::int64_t>& reach, Loaded& program, std::vector<std::size_t>& offsets) {
    auto& op = node.is.depthwise;
    std::vector<fx::DepthwiseRow> rows(op.shift.size());
    std::int64_t largest = 0;
    for (std::size_t c = 0; c < rows.size(); ++c) {
        std::int64_t weights = 0;
        for (std::size_t k = 0; k < 9U; ++k) {
            rows[c].weights[k] = op.weights[9U * c + k];
            weights += magnitude(rows[c].weights[k]);
        }
        const std::int64_t half = std::int64_t{1} << (op.shift[c] - 1);
        const std::int64_t constant = op.bias[c] + half;
        rows[c].shift = op.shift[c];
        rows[c].constant_low = static_cast<std::uint32_t>(constant & 0xFFFFFFFF);
        rows[c].constant_high = static_cast<std::int32_t>(constant >> 32);
        largest = std::max(largest, ((weights * reach[node.is.inputs[0]] + magnitude(op.bias[c]) + half) >> op.shift[c]) + 1);
    }
    node.check = largest > exact::stored_max;
    reach[node.is.output] = std::min(largest, exact::stored_max);
    offsets = {program.keep(rows)};
    op = {};
}

Result<void> load_gemm8(Node& node, Loaded& program, std::vector<std::size_t>& offsets, int shared_bytes) {
    auto& op = node.is.gemm8;
    auto& layer = node.small;
    const auto in = program.types[node.is.inputs[0]], out = program.types[node.is.output];
    layer.way = op.curve ? fx::Way::curve : out == Type::wide ? fx::Way::wide : out == Type::byte ? fx::Way::last
        : in == Type::wide ? fx::Way::number12 : fx::Way::number;
    layer.slope = op.slope;
    layer.group = op.group;
    layer.inputs = round_up(op.in_channels, 32);
    layer.split = fx::split_rows(op.out_channels, layer.inputs, layer.way, shared_bytes);
    if (layer.split.fragments == 0) {
        return refused(program.name + ": the weights of " + program.tensor_names[node.is.output] + " need more shared memory");
    }
    const int tile_rows = layer.split.rows();
    layer.row_tiles = (op.out_channels + tile_rows - 1) / tile_rows;
    const auto rows = static_cast<std::size_t>(layer.row_tiles * tile_rows), inputs = static_cast<std::size_t>(op.in_channels);
    const auto outputs = static_cast<std::size_t>(op.out_channels), sets = op.factor.size() / outputs;
    const auto weight_sets = op.weights.size() / (outputs * inputs);
    node.entries = static_cast<std::int64_t>(sets);
    node.set_rows = static_cast<std::int64_t>(rows);
    node.set_weights = weight_sets > 1U ? static_cast<std::int64_t>(rows) * layer.inputs : 0;
    std::vector<fx::Scaled> scaled(sets * rows), scales(rows / static_cast<std::size_t>(exact::gemm8_shared));
    const auto weights = program.add(weight_sets * rows * static_cast<std::size_t>(layer.inputs));
    for (std::size_t set = 0; set < weight_sets; ++set) {
        for (int row = 0; row < op.out_channels; ++row) {
            const int line = line_of(row, layer.split.fragments, tile_rows);
            const auto* from = op.weights.data() + (set * outputs + static_cast<std::size_t>(row)) * inputs;
            auto* tile = program.host.data() + weights + (set * rows + static_cast<std::size_t>(row / tile_rows * tile_rows)) *
                static_cast<std::size_t>(layer.inputs);
            for (int input = 0; input < op.in_channels; input += line_inputs) {
                std::memcpy(tile + (line / 8 * (layer.inputs / line_inputs) + input / line_inputs) * fx::line_bytes + line % 8 * line_inputs,
                            from + input, static_cast<std::size_t>(std::min(line_inputs, op.in_channels - input)));
            }
        }
    }
    for (std::size_t k = 0; k < op.factor.size(); ++k) scaled[k / outputs * rows + k % outputs] = {op.factor[k], op.constant[k]};
    for (std::size_t k = 0; k < op.scale.size(); ++k) scales[k] = {op.scale[k], op.offset[k]};
    std::vector<std::array<float, 2>> ratios(rows);
    for (std::size_t k = 0; k < op.ratio.size(); ++k) ratios[k % outputs][k / outputs] = op.ratio[k];
    offsets = {weights, program.keep(scaled), op.curve ? program.keep(scales) : program.keep(ratios)};
    op = {};
    return {};
}

void load_depthwise8(Node& node, Loaded& program, std::vector<std::size_t>& offsets) {
    auto& op = node.is.depthwise8;
    const auto channels = op.factor.size();
    std::vector<fx::SmallFilter> filters(round_up(channels, std::size_t{fx::small_channels}));
    for (std::size_t c = 0; c < channels; ++c) {
        for (std::size_t k = 0; k < 9U; ++k) filters[c].weights[k % 3U][k / 3U] = op.weights[9U * c + k];
        filters[c].scaled = {op.factor[c], op.constant[c]};
    }
    op.outside.resize(filters.size());
    offsets = {program.keep(filters), program.keep(op.outside)};
    op = {};
}

// Whether the node's tensors have the channels its kernel will assume.
bool consistent(const Node& node, const Loaded& program, const std::vector<exact::DeltaTable>& tables) {
    const auto& is = node.is;
    const auto& channels = program.channels;
    const auto parts = is.inputs.size() - (program.chooses(is) ? 1U : 0U);
    const auto in = [&](std::size_t k) { return channels[is.inputs[k]]; };
    const int out = channels[is.output];
    const auto squared = [](int value) { return value * value; };
    const bool curve = is.delta_table >= 0 && static_cast<std::size_t>(is.delta_table) < tables.size() &&
        tables[static_cast<std::size_t>(is.delta_table)].h < (std::int64_t{1} << 29);
    switch (is.op) {
    case Op::gemm: {
        if (parts < 1U || parts > 3U || in(0) != is.gemm.in_channels || out * is.gemm.group != is.gemm.out_channels) return false;
        for (std::size_t k = 1; k < parts; ++k) {
            if (in(k) != out) return false;
        }
        const auto rows = static_cast<std::size_t>(is.gemm.out_channels);
        return (is.gemm.group == 1 || is.gemm.group == 2 || is.gemm.group == 4) && (is.delta_table < 0 || curve) &&
            is.gemm.weights.size() == rows * static_cast<std::size_t>(in(0)) && is.gemm.bias.size() == rows &&
            is.gemm.shift.size() == rows;
    }
    case Op::depthwise3x3:
        return parts == 1U && in(0) == out && is.depthwise.shift.size() == static_cast<std::size_t>(out) &&
            is.depthwise.bias.size() == static_cast<std::size_t>(out) &&
            is.depthwise.weights.size() == 9U * static_cast<std::size_t>(out);
    case Op::mul: return parts == 2U && in(0) == out && (in(1) == out || in(1) == 1);
    case Op::add: return parts == 2U && in(0) == out && in(1) == out;
    case Op::affine:
    case Op::sat_table:
    case Op::clamp: return parts == 1U && in(0) == out;
    case Op::delta: return parts == 1U && in(0) == out && curve;
    case Op::concat: return parts == 2U && in(0) + in(1) == out;
    case Op::slice: return parts == 1U && is.begin >= 0 && is.begin < is.end && is.end <= in(0) && is.end - is.begin == out;
    case Op::pixel_shuffle: return parts == 1U && in(0) == out * squared(is.factor);
    case Op::pixel_unshuffle: return parts == 1U && out == in(0) * squared(is.factor);
    case Op::im2col:
        return parts == 1U && out == in(0) * squared(is.kernel) &&
            is.outside.size() == (program.types[is.output] == Type::int32 ? 0U : static_cast<std::size_t>(in(0)));
    case Op::param_row: return parts == 1U && in(0) == 1 && is.rows.size() % static_cast<std::size_t>(out) == 0U;
    case Op::crop_like: return parts == 2U && in(0) == out;
    case Op::gemm8: {
        const auto rows = static_cast<std::size_t>(is.gemm8.out_channels);
        const auto shared = is.gemm8.curve ? round_up(rows, std::size_t{exact::gemm8_shared}) / exact::gemm8_shared : 0U;
        const auto sets = program.chooses(is) ? is.gemm8.factor.size() / rows : 1U, weights = rows * static_cast<std::size_t>(in(0));
        return parts <= 3U && in(0) == is.gemm8.in_channels && out * is.gemm8.group == is.gemm8.out_channels &&
            (parts < 2U || in(1) == out) && (parts < 3U || in(2) == out) && is.gemm8.scale.size() == shared &&
            is.gemm8.ratio.size() == (parts - 1U) * rows && (parts == 1U || !is.gemm8.curve) && sets > 0U &&
            (is.gemm8.weights.size() == weights || is.gemm8.weights.size() == sets * weights) &&
            is.gemm8.factor.size() == sets * rows && is.gemm8.constant.size() == sets * rows &&
            is.gemm8.offset.size() == shared && (is.gemm8.curve || is.gemm8.group == 1);
    }
    case Op::depthwise8: {
        const auto rows = static_cast<std::size_t>(out);
        return in(0) == out && is.depthwise8.weights.size() == 9U * rows && is.depthwise8.factor.size() == rows &&
            is.depthwise8.constant.size() == rows && is.depthwise8.outside.size() == rows;
    }
    case Op::pixels: return out == static_cast<int>(parts * is.pixels.starts.size());
    case Op::from_pixels: return parts == 1U && out == in(0) * squared(is.factor);
    case Op::pad: return parts == 1U && out == in(0);
    case Op::rescale:
        return in(0) == out && is.rescale.factor.size() % static_cast<std::size_t>(out) == 0U &&
            is.rescale.constant.size() == is.rescale.factor.size();
    }
    return false;
}

// ---- plans ----------------------------------------------------------------------------------------------------------

// Channels from `channel` on of one of a plan's memories.
struct Place final {
    std::size_t memory{none};
    int channel{0};
};

// Values, [position][channel], digits, or the wide numbers and bytes of nvcr.fx.v2.
enum class Kind : std::uint8_t { values, digits, wide, bytes };
Kind kind_of(Type type) { return type == Type::int32 ? Kind::values : type == Type::wide ? Kind::wide : Kind::bytes; }
FxTensor::Type packed(Type type) {
    return type == Type::int32 ? FxTensor::Type::int32 : type == Type::wide ? FxTensor::Type::wide : FxTensor::Type::byte;
}
bool is_packed(FxTensor::Type type) { return type == FxTensor::Type::wide || type == FxTensor::Type::byte; }

struct Memory final {
    int channels{0};
    int positions{0};
    Kind kind{Kind::values};
    std::size_t caller{none};  // the caller's tensor that is this memory
    std::size_t offset{0};     // in the workspace
    bool used{false};
    Buffer life;

    [[nodiscard]] std::size_t digit_row() const { return static_cast<std::size_t>(channels) * fx::line_positions; }
    [[nodiscard]] std::size_t digit_plane() const {
        return static_cast<std::size_t>(round_up(positions, tile_positions) / fx::line_positions) * digit_row() + digit_slack;
    }
    [[nodiscard]] std::size_t small_plane() const {
        return static_cast<std::size_t>(round_up(positions, fx::small_positions) / fx::line_positions) * digit_row() + fx::small_slack;
    }
    [[nodiscard]] std::size_t bytes() const {
        switch (kind) {
        case Kind::digits: return 2U * digit_plane();
        case Kind::wide:
            return small_plane() + static_cast<std::size_t>(round_up(positions, fx::small_positions)) *
                static_cast<std::size_t>(channels) / 2U + fx::small_slack / 2;
        case Kind::bytes: return small_plane();
        default: return static_cast<std::size_t>(channels) * static_cast<std::size_t>(positions) * sizeof(std::int32_t);
        }
    }
    // Channels from `channel` on, in whole groups of 32, of the wide numbers or bytes that start at `base`.
    [[nodiscard]] fx::Small small(void* base, int channel = 0) const {
        const auto plane = static_cast<std::int64_t>(small_plane());
        return {static_cast<std::int8_t*>(base) + channel * fx::line_positions,
                kind == Kind::wide ? plane - channel * fx::line_positions / 2 : 0, static_cast<std::int64_t>(digit_row())};
    }
};
fx::Small small_of(const FxTensor& tensor) {
    const Memory memory{tensor.channels, positions(tensor.extent), tensor.type == FxTensor::Type::wide ? Kind::wide : Kind::bytes, none, 0, true, {}};
    return memory.small(tensor.data);
}

struct Supply final {
    int shift{0};
    Place place;
};
struct Conversion final {
    std::size_t tensor{0};
    Supply to;
};

struct Step final {
    std::vector<std::size_t> nodes;       // one, or the nodes of some blocks that run in strips together
    std::vector<Conversion> conversions;  // values to turn into digits first
    std::vector<std::size_t> gathered;    // parts of a concat that are not computed in place
    std::size_t scratch{none};            // the memory of the blocks' temporary tensors

    [[nodiscard]] std::size_t blocks() const { return nodes.size() / block_nodes; }
};

struct Known final {
    std::size_t id{0};
    Extent extent;
    bool interleaved{false};
    FxTensor::Type type{FxTensor::Type::int32};
    bool operator==(const Known&) const = default;
};

// How to run part of a program for one set of sizes.
struct Plan final {
    std::vector<Known> given;
    std::vector<Known> wanted;
    std::vector<Step> steps;
    std::vector<Extent> extents;
    std::vector<Place> values;                 // by tensor; without a memory when nobody needs them
    std::vector<std::vector<Supply>> digits;   // by tensor: what its node writes besides values
    std::vector<std::vector<Supply>> read;     // by tensor: the digits the products read
    std::vector<Memory> memories;
    std::vector<std::size_t> reordered;        // inputs that get an interleaved copy
    std::size_t workspace_bytes{0};
};

struct Strips final {
    int rows{0};
    int halo{0};  // rows read beyond a strip: more than one where one would split a line of digits
};

Strips strips_for(int channels, const Extent& extent) {
    const int unit = fx::line_positions / std::gcd(extent.width, fx::line_positions);
    const auto bytes = static_cast<std::size_t>(channels) * static_cast<std::size_t>(positions(extent)) * sizeof(std::int32_t);
    const auto count = static_cast<int>((bytes + strip_bytes - 1U) / strip_bytes);
    const int rows = round_up((extent.height + count - 1) / count, unit);
    if (rows >= extent.height) return {extent.height, 0};
    return {rows, unit};
}

class Planner final {
public:
    Planner(const Loaded& program, std::vector<Known> given, std::vector<Known> wanted) : program_(program) {
        plan_.given = std::move(given);
        plan_.wanted = std::move(wanted);
        const auto tensors = program.channels.size();
        plan_.extents.resize(tensors);
        plan_.values.resize(tensors);
        plan_.digits.resize(tensors);
        plan_.read.resize(tensors);
        given_.assign(tensors, nullptr);
        wanted_.assign(tensors, nullptr);
        producer_.assign(tensors, none);
        valued_.assign(tensors, false);
        interleaved_.assign(tensors, false);
        for (const auto& item : plan_.given) given_[item.id] = &item;
        for (const auto& item : plan_.wanted) wanted_[item.id] = &item;
    }

    Result<Plan> make() {
        if (auto found = find_nodes(); !found) return found.error();
        find_blocks();
        request_digits();
        find_values();
        place_values();
        set_lives();
        return std::move(plan_);
    }

private:
    const exact::Node& node(std::size_t index) const { return program_.nodes[index].is; }
    Error problem(std::size_t tensor, const char* what) const {
        return unusable(program_.name + ", " + program_.tensor_names[tensor] + ": " + what);
    }

    // The nodes `wanted` needs when `given` is available, in order, and the size of every tensor they touch.
    Result<void> find_nodes() {
        std::vector<bool> needed(program_.channels.size(), false);
        for (const auto& item : plan_.wanted) {
            if (given_[item.id] != nullptr) return problem(item.id, "both an input and an output");
            needed[item.id] = true;
        }
        for (std::size_t index = program_.nodes.size(); index-- > 0U;) {
            const auto& is = node(index);
            if (!needed[is.output] || given_[is.output] != nullptr) continue;
            nodes_.push_back(index);
            producer_[is.output] = index;
            for (const auto id : is.inputs) needed[id] = true;
        }
        std::reverse(nodes_.begin(), nodes_.end());
        auto& extents = plan_.extents;
        for (std::size_t id = 0; id < needed.size(); ++id) {
            if (!needed[id]) continue;
            if (given_[id] != nullptr) extents[id] = given_[id]->extent;
            else if (producer_[id] == none) return problem(id, "missing");
        }
        for (const auto index : nodes_) {
            const auto& is = node(index);
            const auto in = extents[is.inputs[0]];
            const auto second = is.inputs.size() > 1U ? extents[is.inputs[1]] : in;
            const bool chooses = program_.chooses(is);
            auto& out = extents[is.output];
            out = in;
            bool fits = !chooses || positions(extents[is.inputs.back()]) == 1;
            switch (is.op) {
            case Op::gemm:
            case Op::gemm8:
            case Op::add:
            case Op::concat:
            case Op::pixels:
                fits = fits && std::all_of(is.inputs.begin(), is.inputs.end() - (chooses ? 1 : 0),
                                           [&](std::size_t id) { return extents[id] == in; });
                if (is.op == Op::pixels) out = {in.height * is.pixels.factor, in.width * is.pixels.factor};
                break;
            case Op::mul: fits = second == in || positions(second) == 1; break;
            case Op::pixel_shuffle: out = {in.height * is.factor, in.width * is.factor}; break;
            case Op::from_pixels:
            case Op::pixel_unshuffle:
                fits = in.height % is.factor == 0 && in.width % is.factor == 0;
                out = {in.height / is.factor, in.width / is.factor};
                break;
            case Op::pad: out = {round_up(in.height, is.factor), round_up(in.width, is.factor)}; break;
            case Op::im2col: {
                const int padding = is.kernel == 3 ? 1 : 0;
                out = {(in.height + 2 * padding - is.kernel) / is.stride + 1, (in.width + 2 * padding - is.kernel) / is.stride + 1};
                break;
            }
            case Op::param_row: fits = positions(in) == 1; break;
            case Op::crop_like:
                fits = second.height <= in.height && second.width <= in.width;
                out = second;
                break;
            default: break;
            }
            if (!fits || out.height < 1 || out.width < 1) return problem(is.output, "its inputs do not fit together");
        }
        for (const auto& item : plan_.wanted) {
            if (extents[item.id] != item.extent) return problem(item.id, "wrong size");
        }
        return {};
    }

    // DepthConvBlock: a product with an activation and a depthwise filter; three more products, of which the second
    // to last reads what the one before it wrote, and which add their inputs. All that lies between is temporary.
    bool starts_block(std::size_t at, const std::vector<int>& uses) const {
        constexpr std::array<Op, 5> ops{Op::gemm, Op::depthwise3x3, Op::gemm, Op::gemm, Op::gemm};
        if (at + ops.size() > nodes_.size()) return false;
        std::array<const exact::Node*, 5> n{};
        for (std::size_t k = 0; k < ops.size(); ++k) {
            n[k] = &node(nodes_[at + k]);
            if (n[k]->op != ops[k] || (k + 1U < ops.size() && wanted_[n[k]->output] != nullptr)) return false;
        }
        return n[0]->inputs.size() == 1U && n[1]->inputs[0] == n[0]->output && n[2]->inputs.size() == 2U &&
            n[2]->inputs[0] == n[1]->output && n[3]->inputs.size() == 1U && n[3]->inputs[0] == n[2]->output &&
            n[4]->inputs.size() >= 2U && n[4]->inputs[0] == n[3]->output && n[4]->inputs[1] == n[2]->output &&
            uses[n[0]->output] == 1 && uses[n[1]->output] == 1 && uses[n[2]->output] == 2 && uses[n[3]->output] == 1;
    }

    void find_blocks() {
        std::vector<int> uses(program_.channels.size(), 0);
        for (const auto index : nodes_) {
            for (const auto id : node(index).inputs) ++uses[id];
        }
        for (std::size_t at = 0; at < nodes_.size();) {
            Step step;
            const auto take = [&](std::size_t count) {
                for (; count > 0U; --count, ++at) step.nodes.push_back(nodes_[at]);
            };
            if (starts_block(at, uses)) {
                do take(block_nodes);
                while (step.blocks() < chained_blocks && starts_block(at, uses) &&
                       node(nodes_[at]).inputs[0] == node(nodes_[at - 1U]).output);
            } else {
                take(1U);
            }
            plan_.steps.push_back(std::move(step));
        }
    }

    std::size_t add_memory(int channels, int count, Kind kind, std::size_t caller = none) {
        plan_.memories.push_back({caller == none ? round_up(channels, 32) : channels, count, kind, caller, 0, false, {}});
        return plan_.memories.size() - 1U;
    }

    // Whether a kernel writes the tensor, so that it can go where a concat wants it,
    bool computed(std::size_t id) const {
        if (producer_[id] == none) return false;
        const auto op = node(producer_[id]).op;
        return op != Op::slice && op != Op::param_row && op != Op::concat && op != Op::pixels;
    }

    // and whether it can also write its digits.
    bool writes_digits(std::size_t id) const { return computed(id) && node(producer_[id]).op != Op::gemm8; }

    // Whether the tensor is pictures that the caller has as bytes and that the kernels only write or read like that.
    bool only_pictures(std::size_t id) const {
        const auto* caller = given_[id] != nullptr ? given_[id] : wanted_[id];
        const bool made = producer_[id] != none && node(producer_[id]).op == Op::pixels;
        return caller != nullptr && caller->type == FxTensor::Type::uint8 && (given_[id] != nullptr || made) &&
            std::none_of(nodes_.begin(), nodes_.end(), [&](std::size_t index) {
                const auto& inputs = node(index).inputs;
                return node(index).op != Op::from_pixels && std::find(inputs.begin(), inputs.end(), id) != inputs.end();
            });
    }

    // Has the digits of a tensor written to `to`: by its node, piece by piece for a concat, or from its values.
    void supply(std::size_t id, const Supply& to, Step& reader) {
        if (producer_[id] != none && node(producer_[id]).op == Op::concat) {
            const auto& parts = node(producer_[id]).inputs;
            const int first = program_.channels[parts[0]];
            if (first % fx::line_channels == 0) {
                supply(parts[0], to, reader);
                supply(parts[1], {to.shift, {to.place.memory, to.place.channel + first}}, reader);
                return;
            }
        }
        if (writes_digits(id) && plan_.digits[id].empty()) {
            plan_.digits[id].push_back(to);
            return;
        }
        reader.conversions.push_back({id, to});
        valued_[id] = true;
    }

    void request_digits() {
        for (auto& step : plan_.steps) {
            for (std::size_t at = 0; at < step.nodes.size(); at += block_nodes) {
                const auto& is = node(step.nodes[at]);
                if (is.op != Op::gemm) continue;
                const auto id = is.inputs[0];
                auto& ready = plan_.read[id];
                if (std::any_of(ready.begin(), ready.end(), [&](const auto& s) { return s.shift == is.gemm.input_shift; })) continue;
                const Supply to{is.gemm.input_shift, {add_memory(program_.channels[id], positions(plan_.extents[id]), Kind::digits), 0}};
                ready.push_back(to);
                supply(id, to, step);
            }
        }
    }

    // Which tensors somebody reads as values, and which of those have to be interleaved.
    void find_values() {
        const auto read = [&](std::size_t id, bool interleaved = false) {
            valued_[id] = true;
            if (interleaved) interleaved_[id] = true;
        };
        for (const auto& item : plan_.wanted) valued_[item.id] = true;
        for (auto step = plan_.steps.rbegin(); step != plan_.steps.rend(); ++step) {
            for (std::size_t block = 0; block < step->blocks(); ++block) {
                const auto* nodes = &step->nodes[block * block_nodes];
                const auto& last = node(nodes[4]);
                read(last.output);
                read(node(nodes[2]).inputs[1], true);
                for (std::size_t k = 2; k < last.inputs.size(); ++k) read(last.inputs[k], true);
            }
            if (step->blocks() > 0U) continue;
            const auto& is = node(step->nodes[0]);
            switch (is.op) {
            case Op::gemm:
                for (std::size_t k = 1; k < is.inputs.size(); ++k) read(is.inputs[k], true);
                break;
            case Op::depthwise3x3:
            case Op::rescale: read(is.inputs[0], true); break;
            case Op::slice:
            case Op::concat:
                if (!valued_[is.output]) break;
                for (const auto id : is.inputs) read(id, interleaved_[is.output] && is.op == Op::slice);
                break;
            case Op::param_row: break;
            case Op::crop_like: read(is.inputs[0]); break;
            case Op::gemm8:
                for (std::size_t k = 0; k + (program_.chooses(is) ? 1U : 0U) < is.inputs.size(); ++k) read(is.inputs[k]);
                break;
            default:
                for (const auto id : is.inputs) read(id);
            }
        }
    }

    // Gives a tensor that is not part of another one its memory: the caller's if the kernels can use that.
    void settle(std::size_t id) {
        auto& place = plan_.values[id];
        if (place.memory != none) return;
        const auto* caller = given_[id] != nullptr ? given_[id] : wanted_[id];
        const int channels = program_.channels[id];
        const int count = positions(plan_.extents[id]);
        // gemm8 writes int32 numbers in whole groups of channels, which the caller's memory may have no room for.
        const bool room = producer_[id] == none || node(producer_[id]).op != Op::gemm8 || channels % fx::small_channels == 0;
        const bool direct = only_pictures(id) || (caller != nullptr && caller->type == packed(program_.types[id]) &&
            ((caller->interleaved && room) || is_packed(caller->type) || (given_[id] != nullptr && !interleaved_[id])));
        place = {add_memory(channels, count, kind_of(program_.types[id]), direct ? id : none), 0};
        if (given_[id] != nullptr && !direct) plan_.reordered.push_back(id);
    }

    void place_values() {
        // Later concats first, so that the parts of parts find their place too.
        for (auto step = plan_.steps.rbegin(); step != plan_.steps.rend(); ++step) {
            const auto& is = node(step->nodes[0]);
            if (is.op != Op::concat || !valued_[is.output]) continue;
            settle(is.output);
            const auto whole = plan_.values[is.output];
            int channel = whole.channel;
            for (const auto id : is.inputs) {
                const int channels = program_.channels[id];
                const bool nested = producer_[id] != none && node(producer_[id]).op == Op::concat;
                const bool alike = program_.types[id] == program_.types[is.output];
                const int unit = alike && program_.types[id] == Type::int32 && (nested || writes_digits(id)) ? 8 : fx::small_channels;
                const bool caller_reads = wanted_[id] != nullptr && (wanted_[id]->interleaved || is_packed(wanted_[id]->type));
                if (alike && (computed(id) || nested) && plan_.values[id].memory == none && !caller_reads && channel % unit == 0 &&
                    channels % unit == 0) {
                    plan_.values[id] = {whole.memory, channel};
                } else {
                    step->gathered.push_back(id);
                }
                channel += channels;
            }
        }
        for (std::size_t id = 0; id < valued_.size(); ++id) {
            const bool pictures = producer_[id] != none && node(producer_[id]).op == Op::pixels;
            if (valued_[id] && (given_[id] != nullptr || computed(id) || pictures)) settle(id);
        }
        for (const auto& step : plan_.steps) {
            const auto& is = node(step.nodes[0]);
            if (is.op != Op::slice || !valued_[is.output]) continue;
            const auto& from = plan_.values[is.inputs[0]];
            const bool misaligned = interleaved_[is.output] && (from.channel + is.begin) % 4 != 0;
            if (from.memory == none || misaligned) settle(is.output);  // gets a copy
            else plan_.values[is.output] = {from.memory, from.channel + is.begin};
        }
    }

    void touch(const Place& place, std::size_t step) {
        if (place.memory == none) return;
        auto& memory = plan_.memories[place.memory];
        if (!memory.used) memory.life.first = memory.life.last = step;
        memory.used = true;
        memory.life.first = std::min(memory.life.first, step);
        memory.life.last = std::max(memory.life.last, step);
    }

    void set_lives() {
        for (const auto id : plan_.reordered) touch(plan_.values[id], 0);
        for (std::size_t at = 0; at < plan_.steps.size(); ++at) {
            auto& step = plan_.steps[at];
            for (const auto& conversion : step.conversions) {
                touch(plan_.values[conversion.tensor], at);
                touch(conversion.to.place, at);
            }
            for (const auto index : step.nodes) {
                const auto& is = node(index);
                for (const auto id : is.inputs) touch(plan_.values[id], at);
                if (is.op == Op::gemm) {
                    for (const auto& supply : plan_.read[is.inputs[0]]) {
                        if (supply.shift == is.gemm.input_shift) touch(supply.place, at);
                    }
                }
                touch(plan_.values[is.output], at);
                for (const auto& supply : plan_.digits[is.output]) touch(supply.place, at);
            }
            if (step.blocks() > 0U) {
                step.scratch = add_memory(1, 1, Kind::values);
                plan_.memories[step.scratch].life.bytes = Scratch(program_, step, plan_.extents[node(step.nodes[0]).output]).total;
                touch({step.scratch, 0}, at);
            }
        }
        // Copies for the caller come last.
        for (const auto& item : plan_.wanted) touch(plan_.values[item.id], plan_.steps.size() - 1U);
        std::vector<Buffer> buffers;
        for (auto& memory : plan_.memories) {
            if (memory.caller != none || !memory.used) continue;
            if (memory.life.bytes == 0U) memory.life.bytes = memory.bytes();
            memory.life.offset = &memory.offset;
            buffers.push_back(memory.life);
        }
        plan_.workspace_bytes = place(buffers);
    }

public:
    // The temporary tensors of one strip of one block, with room for the largest of a chain.
    struct Scratch final {
        Strips strips;
        Memory expanded;  // values of the first product
        Memory filtered;  // digits of the depthwise filter
        Memory middle;    // digits of the second product
        Memory hidden;    // digits of the third: takes the place of `expanded`
        std::size_t total{0};

        Scratch(const Loaded& program, const Step& step, const Extent& extent) {
            const auto channels = [&](std::size_t k) {
                int most = 0;
                for (; k < step.nodes.size(); k += block_nodes) {
                    most = std::max(most, program.channels[program.nodes[step.nodes[k]].is.output]);
                }
                return round_up(most, 32);
            };
            strips = strips_for(channels(4), extent);
            // The last strip also catches up on the rows the later blocks were behind.
            const int count = std::min(extent.height, strips.rows + (static_cast<int>(step.blocks()) - 1) * strips.halo) *
                extent.width;
            expanded = {channels(0), count + 2 * strips.halo * extent.width, Kind::values, none, 0, true, {}};
            filtered = {channels(1), count, Kind::digits, none, 0, true, {}};
            middle = {channels(2), count, Kind::digits, none, 0, true, {}};
            hidden = {channels(3), count, Kind::digits, none, 0, true, {}};
            filtered.offset = round_up(std::max(expanded.bytes(), hidden.bytes()), std::size_t{256});
            middle.offset = round_up(filtered.offset + filtered.bytes(), std::size_t{256});
            total = middle.offset + middle.bytes();
        }
    };

private:
    const Loaded& program_;
    Plan plan_;
    std::vector<std::size_t> nodes_;
    std::vector<const Known*> given_;   // by tensor
    std::vector<const Known*> wanted_;
    std::vector<std::size_t> producer_;
    std::vector<bool> valued_;
    std::vector<bool> interleaved_;
};

}  // namespace

// ---- running --------------------------------------------------------------------------------------------------------

struct FxExecutor::Impl final {
    fx::Run run_on;
    int shared_bytes{0};  // that a block may use
    std::byte* workspace{nullptr};
    std::size_t workspace_bytes{0};
    std::list<Loaded> programs;
    int device{0};
    std::mutex uploading;

    ~Impl() {
        if (run_on.failed != nullptr) static_cast<void>(cudaStreamSynchronize(run_on.stream));
        for (const auto& program : programs) static_cast<void>(cudaFree(program.device));
        static_cast<void>(cudaFree(workspace));
        static_cast<void>(cudaFree(run_on.failed));
    }

    Result<void> open(cudaStream_t stream) {
        run_on.stream = stream;
        if (auto status = check(cudaGetDevice(&device), "cudaGetDevice"); !status) return status;
        if (auto status = check(cudaDeviceGetAttribute(&run_on.cores, cudaDevAttrMultiProcessorCount, device),
                                "cudaDeviceGetAttribute"); !status) {
            return status;
        }
        void* word = nullptr;
        if (auto status = check(device_malloc(&word, sizeof(std::uint32_t)), "cannot allocate the failure word"); !status) {
            return status;
        }
        run_on.failed = static_cast<std::uint32_t*>(word);
        if (auto status = check(cudaMemsetAsync(word, 0, sizeof(std::uint32_t), stream), "cudaMemsetAsync"); !status) {
            return status;
        }
        if (auto status = check(cudaDeviceGetAttribute(&shared_bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device),
                                "cudaDeviceGetAttribute"); !status) {
            return status;
        }
        if (auto status = check(fx::prepare(shared_bytes), "cannot prepare the kernels"); !status) return status;
        return check(fx::prepare_small(shared_bytes), "cannot prepare the kernels");
    }

    Result<std::size_t> load(exact::Program source) {
        Loaded program;
        program.name = std::move(source.name);
        program.one = std::ldexp(1.0F, source.fa);
        program.tensor_names = std::move(source.tensor_names);
        program.channels.assign(source.tensor_channels.begin(), source.tensor_channels.end());
        for (std::size_t id = 0; id < program.channels.size(); ++id) program.types.push_back(source.type(id));
        std::size_t weights = 0;
        for (const auto& node : source.nodes) {
            weights += node.gemm.weights.size() * sizeof(std::int16_t) + node.gemm8.weights.size();
        }
        program.host.reserve(weights + weights / 8U);  // tiles and the rest need a little more
        std::vector<std::size_t> curves;
        for (const auto& table : source.delta_tables) curves.push_back(program.keep(table.dc));
        std::vector<std::int64_t> reach(program.channels.size(), exact::stored_max);
        std::vector<std::vector<std::size_t>> offsets;
        std::vector<bool> written(program.channels.size(), false);
        for (const auto id : source.inputs) written[id] = true;
        for (auto& is : source.nodes) {
            program.nodes.push_back({});
            auto& node = program.nodes.back();
            node.is = std::move(is);
            auto& at = offsets.emplace_back();
            const auto& tensors = node.is.inputs;
            if (tensors.empty() || !consistent(node, program, source.delta_tables) || written[node.is.output] ||
                !std::all_of(tensors.begin(), tensors.end(), [&](std::size_t id) { return written[id]; })) {
                return unusable(program.name + ": the node of " + program.tensor_names[node.is.output] + " is inconsistent");
            }
            written[node.is.output] = true;
            if (node.is.op == Op::concat && program.types[node.is.output] != Type::int32 &&
                program.channels[tensors[0]] % fx::small_channels != 0) {
                return refused(program.name + ": " + program.tensor_names[node.is.output] + " does not start with whole groups of channels");
            }
            const auto in = reach[tensors[0]];
            std::int64_t out = in;
            switch (node.is.op) {
            case Op::gemm:
                if (auto status = load_gemm(node, source.delta_tables, reach, program, at, shared_bytes); !status) {
                    return status.error();
                }
                continue;
            case Op::depthwise3x3: load_depthwise(node, reach, program, at); continue;
            case Op::gemm8:
                if (auto status = load_gemm8(node, program, at, shared_bytes); !status) return status.error();
                continue;
            case Op::depthwise8: load_depthwise8(node, program, at); continue;
            case Op::rescale: {
                auto& op = node.is.rescale;
                std::vector<fx::Scaled> scaled(op.factor.size());
                for (std::size_t k = 0; k < scaled.size(); ++k) scaled[k] = {op.factor[k], op.constant[k]};
                node.entries = static_cast<std::int64_t>(scaled.size()) / program.channels[node.is.output];
                at = {program.keep(scaled)};
                op = {};
                out = std::int64_t{1} << 22;
                break;
            }
            case Op::im2col:
                if (!node.is.outside.empty()) at = {program.keep(node.is.outside)};
                break;
            case Op::from_pixels: out = 128; break;
            case Op::pixels:
                node.entries = static_cast<std::int64_t>(node.is.pixels.starts.size());
                at = {program.keep(node.is.pixels.starts)};
                out = 255;
                break;
            case Op::param_row: {
                std::vector<std::int32_t> rows(node.is.rows.begin(), node.is.rows.end());  // the loader bounds them by 2^24
                out = 0;
                for (const auto value : rows) out = std::max(out, magnitude(value));
                node.entries = static_cast<std::int64_t>(rows.size()) / program.channels[node.is.output];
                at = {program.keep(rows)};
                node.is.rows = {};
                break;
            }
            case Op::sat_table:
                out = magnitude(node.is.hi);
                for (const auto value : node.is.table) out = std::max(out, magnitude(value));
                node.entries = static_cast<std::int64_t>(node.is.table.size());
                at = {program.keep(node.is.table)};
                node.is.table = {};
                break;
            case Op::delta: {
                const auto& table = source.delta_tables[static_cast<std::size_t>(node.is.delta_table)];
                node.curve_reach = static_cast<int>(table.h);
                node.curve_shift = table.shift;
                out += std::int64_t{1} << 15;
                break;
            }
            case Op::add: out += reach[tensors[1]]; break;
            case Op::concat: out = std::max(in, reach[tensors[1]]); break;
            case Op::clamp: out = std::min(in, std::max(magnitude(node.is.lo), magnitude(node.is.hi))); break;
            case Op::mul: out = ((in * reach[tensors[1]]) >> node.is.shift) + 1; break;
            case Op::affine: out = exact::stored_max; break;
            default: break;
            }
            reach[node.is.output] = std::min(out, exact::stored_max);
        }

        const std::lock_guard one_at_a_time(uploading);
        if (auto status = check(cudaSetDevice(device), "cudaSetDevice"); !status) return status.error();
        void* memory = nullptr;
        if (auto status = check(device_malloc(&memory, program.host.size()), "cannot allocate the weights"); !status) {
            return status.error();
        }
        program.device = static_cast<std::byte*>(memory);
        programs.push_back(std::move(program));
        auto& kept = programs.back();
        if (auto status = check(cudaMemcpyAsync(kept.device, kept.host.data(), kept.host.size(), cudaMemcpyHostToDevice,
                                                run_on.stream), "cannot upload the weights"); !status) {
            return status.error();
        }
        if (auto status = check(cudaStreamSynchronize(run_on.stream), "cannot upload the weights"); !status) {
            return status.error();
        }
        kept.host = {};
        const auto curve = [&](int table) {
            return table < 0 ? nullptr
                             : reinterpret_cast<const std::int16_t*>(kept.device + curves[static_cast<std::size_t>(table)]);
        };
        for (std::size_t index = 0; index < kept.nodes.size(); ++index) {
            auto& node = kept.nodes[index];
            const auto& at = offsets[index];
            switch (node.is.op) {
            case Op::gemm:
                node.product.weights = reinterpret_cast<const std::int8_t*>(kept.device + at[0]);
                node.product.rows = reinterpret_cast<const fx::ProductRow*>(kept.device + at[1]);
                node.product.table = curve(node.is.delta_table);
                break;
            case Op::depthwise3x3: node.filter = reinterpret_cast<const fx::DepthwiseRow*>(kept.device + at[0]); break;
            case Op::param_row:
            case Op::pixels:
            case Op::sat_table: node.table = reinterpret_cast<const std::int32_t*>(kept.device + at[0]); break;
            case Op::im2col:
                if (!at.empty()) node.table = reinterpret_cast<const std::int32_t*>(kept.device + at[0]);
                break;
            case Op::delta: node.curve = curve(node.is.delta_table); break;
            case Op::gemm8:
                node.small.weights = reinterpret_cast<const std::int8_t*>(kept.device + at[0]);
                node.small.rows = reinterpret_cast<const fx::Scaled*>(kept.device + at[1]);
                if (node.small.way == fx::Way::curve) node.small.scales = reinterpret_cast<const fx::Scaled*>(kept.device + at[2]);
                else node.small.ratios = reinterpret_cast<const float(*)[2]>(kept.device + at[2]);
                break;
            case Op::depthwise8:
                node.filters = reinterpret_cast<const fx::SmallFilter*>(kept.device + at[0]);
                node.outside = reinterpret_cast<const std::int8_t*>(kept.device + at[1]);
                break;
            case Op::rescale: node.scaled = reinterpret_cast<const fx::Scaled*>(kept.device + at[0]); break;
            default: break;
            }
        }
        return programs.size() - 1U;
    }

    Result<const Plan*> plan_for(Loaded& program, std::vector<Known> given, std::vector<Known> wanted) {
        auto& plans = program.plans;
        for (auto plan = plans.begin(); plan != plans.end(); ++plan) {
            if (plan->given == given && plan->wanted == wanted) {
                plans.splice(plans.begin(), plans, plan);
                return &plans.front();
            }
        }
        auto made = Planner(program, std::move(given), std::move(wanted)).make();
        if (!made) return made.error();
        take_from_file_cache(0);  // CUDA itself allocates when kernels run for the first time
        if (made.value().workspace_bytes > workspace_bytes) {
            if (auto status = check(cudaStreamSynchronize(run_on.stream), "cudaStreamSynchronize"); !status) {
                return status.error();
            }
            static_cast<void>(cudaFree(workspace));
            workspace = nullptr;
            workspace_bytes = 0;
            void* memory = nullptr;
            if (auto status = check(device_malloc(&memory, made.value().workspace_bytes), "cannot allocate the workspace");
                !status) {
                return status.error();
            }
            workspace = static_cast<std::byte*>(memory);
            workspace_bytes = made.value().workspace_bytes;
        }
        if (plans.size() >= kept_plans) plans.pop_back();
        plans.push_front(std::move(made.value()));
        return &plans.front();
    }

    static fx::Values view(const FxTensor& tensor) {
        auto* data = static_cast<std::int32_t*>(tensor.data);
        if (tensor.interleaved) return {data, tensor.channels, 1};
        return {data, 1, positions(tensor.extent)};
    }

    // One run's tensors.
    struct Tensors final {
        const Loaded& program;
        const Plan& plan;
        std::byte* workspace;
        std::vector<const FxTensor*> callers;       // by tensor
        std::vector<const std::int32_t*> rows;      // by tensor: the parameter row it is
        std::vector<std::int64_t> chosen;           // by tensor: the row that made it, where that depends on an input

        fx::Values at(const Place& place) const {
            const auto& memory = plan.memories[place.memory];
            if (memory.caller != none) {
                auto values = view(*callers[memory.caller]);
                values.data += place.channel * values.channel_step;
                return values;
            }
            return {reinterpret_cast<std::int32_t*>(workspace + memory.offset) + place.channel, memory.channels, 1};
        }
        // Rows from the table are only read.
        fx::Values values(std::size_t id) const {
            if (rows[id] != nullptr) return {const_cast<std::int32_t*>(rows[id]), 0, 1};
            return plan.values[id].memory == none ? fx::Values{} : at(plan.values[id]);
        }
        // Of a tensor that is not int32, from `channel` on.
        fx::Small small(std::size_t id, int channel = 0) const {
            const auto& place = plan.values[id];
            const auto& memory = plan.memories[place.memory];
            void* const base = memory.caller != none ? callers[memory.caller]->data : workspace + memory.offset;
            return memory.small(base, place.channel + channel);
        }
        static fx::Digits digits(const Memory& memory, std::byte* base, int channel, int shift) {
            return {reinterpret_cast<std::uint8_t*>(base + memory.offset) + channel / fx::line_channels * fx::line_bytes,
                    static_cast<std::int64_t>(memory.digit_plane()), static_cast<std::int64_t>(memory.digit_row()), shift};
        }
        fx::Digits digits(const Supply& supply) const {
            return digits(plan.memories[supply.place.memory], workspace, supply.place.channel, supply.shift);
        }
        fx::Digits digits_of(std::size_t id, int shift) const {
            const auto& ready = plan.read[id];
            return digits(*std::find_if(ready.begin(), ready.end(), [&](const auto& s) { return s.shift == shift; }));
        }
        // A caller's pictures, where the kernels use those as they are.
        unsigned char* pictures(std::size_t id) const {
            const bool direct = plan.memories[plan.values[id].memory].caller == id && callers[id]->type == FxTensor::Type::uint8;
            return direct ? static_cast<unsigned char*>(callers[id]->data) : nullptr;
        }
        fx::Target target(std::size_t id) const {
            const auto& extent = plan.extents[id];
            return {values(id), plan.digits[id].empty() ? fx::Digits{} : digits(plan.digits[id].front()),
                    program.channels[id], positions(extent), extent.width};
        }
    };

    static fx::Digits from_position(fx::Digits digits, int position) {
        if (digits.data != nullptr) digits.data += position / fx::line_positions * digits.row;
        return digits;
    }
    static fx::Values from_position(fx::Values values, int position) {
        if (values.data != nullptr) values.data += position * values.position_step;
        return values;
    }

    cudaError_t blocks(const Tensors& t, const Step& step) const {
        const auto extent = t.plan.extents[t.program.nodes[step.nodes[0]].is.output];
        const Planner::Scratch s(t.program, step, extent);
        // Where a block stops when the first one has reached row `end`.
        const auto stop = [&](int end, int block) {
            return end >= extent.height ? extent.height : std::max(0, end - block * s.strips.halo);
        };
        for (int top = 0; top < extent.height; top += s.strips.rows) {
            for (int index = 0; index < static_cast<int>(step.blocks()); ++index) {
                const int from = top == 0 ? 0 : stop(top, index);
                const int to = stop(top + s.strips.rows, index);
                if (from == to) continue;
                const auto status = block(t, step, static_cast<std::size_t>(index), s, from, to - from);
                if (status != cudaSuccess) return status;
            }
        }
        return cudaSuccess;
    }

    // Five nodes for some rows of the picture.
    cudaError_t block(const Tensors& t, const Step& step, std::size_t index, const Planner::Scratch& s, int top,
                      int rows) const {
        const auto node = [&](std::size_t k) -> const Node& { return t.program.nodes[step.nodes[index * block_nodes + k]]; };
        const auto& first = node(0).is;
        const auto& second = node(2).is;
        const auto& last = node(4).is;
        const auto extent = t.plan.extents[last.output];
        auto* const base = t.workspace + t.plan.memories[step.scratch].offset;
        const auto temporary = [&](const Memory& memory, std::size_t reader) {
            return Tensors::digits(memory, base, 0, node(reader).is.gemm.input_shift);
        };
        const fx::Values expanded{reinterpret_cast<std::int32_t*>(base), s.expanded.channels, 1};
        const auto x = t.digits_of(first.inputs[0], first.gemm.input_shift);
        const auto shortcut = t.values(second.inputs[1]);
        const auto extra = last.inputs.size() > 2U ? t.values(last.inputs[2]) : fx::Values{};
        const auto out = t.target(last.output);
        const auto channels = [&](const exact::Node& is) { return t.program.channels[is.output]; };
        const int width = extent.width;
        const int above = std::min(s.strips.halo, top);
        const int below = std::min(s.strips.halo, extent.height - top - rows);
        const int start = top * width;
        const int count = rows * width;
        const auto to = from_position(out.values, start);
        const fx::Values nothing[2]{};
        auto status = fx::product(node(0).product, from_position(x, start - above * width), nothing,
                                  {expanded, {}, channels(first), (above + rows + below) * width, width}, run_on);
        if (status != cudaSuccess) return status;
        status = fx::depthwise(node(1).filter, node(1).check, from_position(expanded, above * width), above > 0, below > 0,
                               {{}, temporary(s.filtered, 2), channels(node(1).is), count, width}, run_on);
        if (status != cudaSuccess) return status;
        const fx::Values input[2]{from_position(shortcut, start), {}};
        status = fx::product(node(2).product, temporary(s.filtered, 2), input,
                             {to, temporary(s.middle, 3), channels(second), count, width}, run_on);
        if (status != cudaSuccess) return status;
        status = fx::product(node(3).product, temporary(s.middle, 3), nothing,
                             {{}, temporary(s.hidden, 4), channels(node(3).is), count, width}, run_on);
        if (status != cudaSuccess) return status;
        const fx::Values inputs[2]{to, from_position(extra, start)};
        return fx::product(node(4).product, temporary(s.hidden, 4), inputs,
                           {to, from_position(out.digits, start), channels(last), count, width}, run_on);
    }

    cudaError_t single(const Tensors& t, const Step& step) const {
        const auto& node = t.program.nodes[step.nodes[0]];
        const auto& is = node.is;
        const auto in = is.inputs[0];
        const auto extent = t.plan.extents[in];
        const auto type = [&](std::size_t id) { return t.program.types[id]; };
        if (type(in) != Type::int32 || type(is.output) != Type::int32) {
            const int channels = t.program.channels[is.output];
            const auto to = t.plan.extents[is.output];
            if (is.op == Op::gemm8) {
                fx::Small residuals[2]{};
                for (std::size_t k = 1; k + (t.program.chooses(is) ? 1U : 0U) < is.inputs.size(); ++k) residuals[k - 1U] = t.small(is.inputs[k]);
                const bool numbers = type(is.output) == Type::int32;
                auto layer = node.small;
                layer.rows += t.chosen[is.output] * node.set_rows;
                layer.weights += t.chosen[is.output] * node.set_weights;
                return fx::product(layer, t.small(in), residuals, numbers ? fx::Small{} : t.small(is.output),
                                   numbers ? t.values(is.output) : fx::Values{}, channels, positions(extent), run_on);
            }
            if (is.op == Op::depthwise8) {
                return fx::depthwise(node.filters, node.outside, t.small(in), t.small(is.output), channels, extent.height,
                                     extent.width, run_on);
            }
            if (is.op == Op::pixels) {
                const int count = static_cast<int>(node.entries), factor = is.pixels.factor;
                auto* picture = t.pictures(is.output);
                fx::Target part{picture != nullptr ? fx::Values{} : t.values(is.output), {}, count,
                                positions(t.plan.extents[is.output]), t.plan.extents[is.output].width};
                for (const auto id : is.inputs) {
                    const auto status = picture != nullptr
                        ? fx::pixels(t.small(id), node.table, count, factor, extent.height, extent.width, picture, run_on)
                        : fx::pixels(t.small(id), node.table, factor, extent.width, part, run_on);
                    if (status != cudaSuccess) return status;
                    if (picture != nullptr) picture += static_cast<std::ptrdiff_t>(count) * part.positions;
                    else part.values.data += count * part.values.channel_step;
                }
                return cudaSuccess;
            }
            if (is.op == Op::from_pixels) {
                const auto small = t.plan.extents[is.output];
                const auto* picture = t.pictures(in);
                return fx::from_pixels(picture, picture != nullptr ? fx::Values{} : t.values(in), t.program.channels[in], is.factor,
                                       small.height, small.width, t.small(is.output), run_on);
            }
            if (is.op == Op::concat) {
                int channel = 0;
                for (const auto id : is.inputs) {
                    if (std::find(step.gathered.begin(), step.gathered.end(), id) != step.gathered.end()) {
                        const auto status = fx::crop(t.small(id), extent.width, t.small(is.output, channel), t.program.channels[id],
                                                     positions(extent), extent.width, run_on);
                        if (status != cudaSuccess) return status;
                    }
                    channel += t.program.channels[id];
                }
                return cudaSuccess;
            }
            if (is.op == Op::crop_like) {
                return fx::crop(t.small(in), extent.width, t.small(is.output), channels, positions(to), to.width, run_on);
            }
            if (is.op == Op::pixel_shuffle) {
                return fx::shuffle(t.small(in), extent.width, is.factor, t.small(is.output), channels, positions(to), to.width, run_on);
            }
            if (is.op == Op::pixel_unshuffle || is.op == Op::im2col) {
                const bool cells = is.op == Op::im2col;
                return fx::unfold(t.small(in), node.table, extent.height, extent.width, cells ? is.kernel : is.factor,
                                  cells ? is.stride : is.factor, cells && is.kernel == 3 ? 1 : 0, t.small(is.output), channels,
                                  positions(to), to.width, run_on);
            }
            if (is.op != Op::rescale) return cudaErrorInvalidValue;
            const auto* scaled = node.scaled + t.chosen[is.output] * channels;
            if (type(in) == Type::int32) return fx::shrink(scaled, t.values(in), t.small(is.output), channels, positions(extent), run_on);
            if (type(is.output) == Type::int32) return fx::grow(scaled, t.small(in), t.target(is.output), run_on);
            return fx::rescale(scaled, t.small(in), t.small(is.output), channels, positions(extent), run_on);
        }
        const auto out = t.target(is.output);
        const auto x = t.values(in);
        switch (is.op) {
        case Op::gemm: {
            fx::Values residuals[2]{};
            for (std::size_t k = 1; k < is.inputs.size(); ++k) residuals[k - 1U] = t.values(is.inputs[k]);
            return fx::product(node.product, t.digits_of(in, is.gemm.input_shift), residuals, out, run_on);
        }
        case Op::depthwise3x3: return fx::depthwise(node.filter, node.check, x, false, false, out, run_on);
        case Op::mul: {
            auto b = t.values(is.inputs[1]);
            if (positions(t.plan.extents[is.inputs[1]]) == 1) b.position_step = 0;
            if (t.program.channels[is.inputs[1]] == 1) b.channel_step = 0;
            return fx::multiply(x, b, is.shift, out, run_on);
        }
        case Op::add: return fx::add(x, t.values(is.inputs[1]), out, run_on);
        case Op::affine: return fx::affine(x, is.alpha, is.beta, is.shift, out, run_on);
        case Op::clamp: {
            const auto limit = [](std::int64_t v) { return static_cast<int>(std::clamp<std::int64_t>(v, INT32_MIN, INT32_MAX)); };
            return fx::clamp(x, limit(is.lo), limit(is.hi), out, run_on);
        }
        case Op::sat_table: return fx::saturating_table(x, node.table, node.entries / 2, static_cast<int>(is.hi), out, run_on);
        case Op::delta: return fx::delta(x, node.curve, node.curve_reach, node.curve_shift, out, run_on);
        case Op::crop_like: return fx::crop(x, extent.width, out, run_on);
        case Op::pad: return fx::pad(x, extent.height, extent.width, out, run_on);
        case Op::pixel_shuffle: return fx::shuffle(x, extent.width, is.factor, out, run_on);
        case Op::pixel_unshuffle:
            return fx::unfold(x, extent.height, extent.width, is.factor, is.factor, 0, out, run_on);
        case Op::im2col:
            return fx::unfold(x, extent.height, extent.width, is.kernel, is.stride, is.kernel == 3 ? 1 : 0, out, run_on);
        case Op::concat: {
            auto part = out;
            part.digits = {};  // its parts have written those
            for (const auto id : is.inputs) {
                part.channels = t.program.channels[id];
                if (std::find(step.gathered.begin(), step.gathered.end(), id) != step.gathered.end()) {
                    if (const auto status = fx::crop(t.values(id), part.width, part, run_on); status != cudaSuccess) return status;
                }
                part.values.data += part.channels;
            }
            return cudaSuccess;
        }
        case Op::slice: {
            const auto& from = t.plan.values[in];
            const auto& to = t.plan.values[is.output];
            if (to.memory == none || (to.memory == from.memory && to.channel == from.channel + is.begin)) return cudaSuccess;
            return fx::crop({x.data + is.begin * x.channel_step, x.position_step, x.channel_step}, extent.width, out, run_on);
        }
        case Op::param_row: return cudaSuccess;
        default: break;
        }
        return cudaErrorInvalidValue;
    }

    Result<void> run(std::size_t index, std::span<const FxTensor> inputs, std::span<const FxTensor> outputs) {
        if (index >= programs.size()) return unusable("no such program");
        auto& program = *std::next(programs.begin(), static_cast<std::ptrdiff_t>(index));
        const auto tensors = program.channels.size();
        std::vector<const FxTensor*> callers(tensors, nullptr);
        std::vector<Known> given;
        std::vector<Known> wanted;
        for (const auto group : {inputs, outputs}) {
            for (const auto& tensor : group) {
                const auto id = program.find(tensor.name);
                const bool as_is = tensor.interleaved || is_packed(tensor.type), numbers = tensor.type == FxTensor::Type::int32;
                if (id == tensors || tensor.data == nullptr || tensor.channels != program.channels[id] ||
                    (as_is && !FxTensor::can_interleave(tensor.channels)) || (tensor.interleaved && !numbers) ||
                    (!numbers && tensor.type != packed(program.types[id]) && (is_packed(tensor.type) || program.types[id] != Type::int32))) {
                    return unusable(program.name + ": missing or misshapen tensor " + std::string(tensor.name));
                }
                callers[id] = &tensor;
                (group.data() == inputs.data() ? given : wanted).push_back({id, tensor.extent, tensor.interleaved, tensor.type});
            }
        }
        auto found = plan_for(program, std::move(given), std::move(wanted));
        if (!found) return found.error();
        const auto& plan = *found.value();
        Tensors t{program, plan, workspace, std::move(callers), std::vector<const std::int32_t*>(tensors, nullptr),
                  std::vector<std::int64_t>(tensors, 0)};

        for (const auto& step : plan.steps) {
            const auto& node = program.nodes[step.nodes[0]];
            const bool chooses = program.chooses(node.is);
            if (node.is.op != Op::param_row && !chooses) continue;
            auto row = read_value(t, node.is.inputs.back());
            if (!row) return row.error();
            if (row.value() < 0 || row.value() >= node.entries) {
                return Error(ErrorCode::malformed_bitstream, program.name + ": parameter row " + std::to_string(row.value()) +
                             " does not exist", std::string(subsystem));
            }
            t.chosen[node.is.output] = row.value();
            if (!chooses) t.rows[node.is.output] = node.table + std::int64_t{row.value()} * program.channels[node.is.output];
        }
        for (const auto id : plan.reordered) {
            const auto& caller = *t.callers[id];
            const auto extent = plan.extents[id];
            if (program.types[id] != Type::int32) {
                if (auto status = check(fx::shrink(nullptr, view(caller), t.small(id), caller.channels, positions(extent), run_on),
                                        "copy of an input"); !status) {
                    return status;
                }
                continue;
            }
            const fx::Target to{t.values(id), {}, program.channels[id], positions(extent), extent.width};
            const auto copied = caller.type == FxTensor::Type::int32 ? fx::crop(view(caller), extent.width, to, run_on)
                : caller.type == FxTensor::Type::half ? fx::from_halves(caller.data, program.one, to, run_on)
                : fx::widen(caller.data, caller.type == FxTensor::Type::int8, to, run_on);
            if (auto status = check(copied, "copy of an input"); !status) return status;
        }
        for (const auto& step : plan.steps) {
            for (const auto& conversion : step.conversions) {
                const auto id = conversion.tensor;
                const auto extent = plan.extents[id];
                if (auto status = check(fx::crop(t.values(id), extent.width, {{}, t.digits(conversion.to), program.channels[id],
                                                 positions(extent), extent.width}, run_on), "digits"); !status) {
                    return status;
                }
            }
            const auto ran = step.blocks() > 0U ? blocks(t, step) : single(t, step);
            if (auto status = check(ran, program.name.c_str()); !status) return status;
        }
        for (const auto& item : plan.wanted) {
            const auto& place = plan.values[item.id];
            if (t.rows[item.id] == nullptr && plan.memories[place.memory].caller == item.id) continue;
            const auto& caller = *t.callers[item.id];
            const int width = item.extent.width;
            const int count = positions(item.extent);
            const auto copied = program.types[item.id] != Type::int32
                ? fx::grow(nullptr, t.small(item.id), {view(caller), {}, caller.channels, count, width}, run_on)
                : caller.type == FxTensor::Type::int32
                ? fx::crop(t.values(item.id), width, {view(caller), {}, caller.channels, count, width}, run_on)
                : caller.type == FxTensor::Type::half
                ? fx::to_halves(t.values(item.id), caller.data, program.one, caller.channels, count, run_on)
                : fx::narrow(t.values(item.id), caller.data, caller.type == FxTensor::Type::int8, caller.channels, count, run_on);
            if (auto status = check(copied, "copy of an output"); !status) return status;
        }
        return {};
    }

    // The one value of a caller's tensor.
    Result<std::int32_t> read_value(const Tensors& t, std::size_t id) const {
        if (t.callers[id] == nullptr) return refused(t.program.name + ": the index of a parameter row must be an input");
        if (t.callers[id]->type != FxTensor::Type::int32) return unusable(t.program.name + ": the index of a parameter row is a byte");
        const auto* data = static_cast<const std::int32_t*>(t.callers[id]->data);
        cudaPointerAttributes attributes{};
        if (auto status = check(cudaPointerGetAttributes(&attributes, data), "cudaPointerGetAttributes"); !status) {
            return status.error();
        }
        if (attributes.type != cudaMemoryTypeDevice) return *data;
        std::int32_t value = 0;
        if (auto status = check(cudaMemcpyAsync(&value, data, sizeof(value), cudaMemcpyDeviceToHost, run_on.stream),
                                "cannot read the index of a parameter row"); !status) {
            return status.error();
        }
        if (auto status = check(cudaStreamSynchronize(run_on.stream), "cudaStreamSynchronize"); !status) return status.error();
        return value;
    }
};

FxExecutor::FxExecutor(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
FxExecutor::~FxExecutor() = default;

Result<std::unique_ptr<FxExecutor>> FxExecutor::create(CUstream_st* stream) {
    auto impl = std::make_unique<Impl>();
    if (auto opened = impl->open(stream); !opened) return opened.error();
    return std::unique_ptr<FxExecutor>(new FxExecutor(std::move(impl)));
}

Result<std::size_t> FxExecutor::load(exact::Program program) { return impl_->load(std::move(program)); }

Result<void> FxExecutor::run(std::size_t program, std::span<const FxTensor> inputs, std::span<const FxTensor> outputs) {
    return impl_->run(program, inputs, outputs);
}

FxTensor::Type FxExecutor::type(std::size_t program, std::string_view tensor) const {
    const auto& loaded = *std::next(impl_->programs.begin(), static_cast<std::ptrdiff_t>(program));
    const auto id = loaded.find(tensor);
    return id < loaded.types.size() ? packed(loaded.types[id]) : FxTensor::Type::int32;
}

std::size_t FxTensor::packed_bytes(Type type, int channels, Extent extent) noexcept {
    return Memory{channels, positions(extent), type == Type::wide ? Kind::wide : Kind::bytes, none, 0, true, {}}.bytes();
}

Result<void> FxExecutor::copy(const FxTensor& from, const FxTensor& to) {
    const bool numbers = from.type == FxTensor::Type::int32;
    if (from.channels != to.channels || from.extent != to.extent || to.type != FxTensor::Type::int32 ||
        (!numbers && !is_packed(from.type))) {
        return unusable("a copy between different sizes or types");
    }
    const fx::Target target{Impl::view(to), {}, to.channels, positions(to.extent), to.extent.width};
    return check(numbers ? fx::crop(Impl::view(from), from.extent.width, target, impl_->run_on)
                         : fx::grow(nullptr, small_of(from), target, impl_->run_on), "copy");
}

Result<void> FxExecutor::report_failure(std::uint32_t* host) {
    return check(cudaMemcpyAsync(host, impl_->run_on.failed, sizeof(*host), cudaMemcpyDeviceToHost, impl_->run_on.stream),
                 "cannot read the failure word");
}

Result<void> FxExecutor::clear_failure() {
    return check(cudaMemsetAsync(impl_->run_on.failed, 0, sizeof(std::uint32_t), impl_->run_on.stream),
                 "cannot clear the failure word");
}

}  // namespace nvcr::cuda
