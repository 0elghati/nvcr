#include "fx_executor.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>

namespace nvcr::vulkan {
namespace {

using fx::Op;
using fx::Type;

constexpr std::string_view subsystem = "vulkan.fx";
constexpr std::size_t none = std::numeric_limits<std::size_t>::max();
constexpr int block_rows = 16;          // rows of weights that lie together, of nvcr.fx.v2
constexpr int most_rows = 4096;         // that the uniform buffers of the quick shaders have room for
constexpr int most_inputs = 4096;       // of which a window holds a block
constexpr std::size_t window_bytes = 65536;
constexpr std::uint64_t work_at_once = 8'000'000'000;  // products, after which the GPU can do something else

Error invalid(std::string message) { return Error(ErrorCode::invalid_argument, std::move(message), std::string(subsystem)); }
Error refused(std::string message) { return Error(ErrorCode::incompatible_precision, std::move(message), std::string(subsystem)); }

template <class T> constexpr T round_up(T value, T multiple) { return (value + multiple - 1) / multiple * multiple; }
template <class T> std::size_t at(T value) { return static_cast<std::size_t>(value); }
std::uint32_t bits(float v) { return std::bit_cast<std::uint32_t>(v); }

// ---- the parameters of the shaders, in their order -------------------------------------------------------------------

struct Channels final { std::int32_t first{0}, count{0}; };  // where a tensor is in the channels of its memory

struct QuickPush final {
    std::int32_t slot, places;
    Channels x, y, a, b;  // in fours of channels
    std::int32_t ratios_b, capacity, zero;
    std::uint32_t slope;
};
struct LastPush final {
    std::int32_t places, lower;
    Channels x, y;
    std::int32_t zero;
};
struct PlainPush final {
    Channels x, y, first, second;
    std::int32_t from, to, places, channels, steps, group, residuals, curve, last, rows, scales, weights;
    std::uint32_t slope;
    std::int32_t zero;
};
struct Depthwise8Push final { Channels x, y; std::int32_t width, height, channels, zero; };
struct RescalePush final { Channels x, y; std::int32_t from, to, places, channels, parameters, zero; };
struct DigitsPush final { Channels x; std::int32_t count, places, channels, shift; };
struct GemmPush final {
    Channels y, first, second;
    std::int32_t count, width, places, channels, steps, group, residuals, planes, curve, reach, bits, zero;
};
struct Depthwise3x3Push final { Channels x, y; std::int32_t width, height, zero; };
struct IntegersPush final {
    Channels x, other, y;
    std::int32_t op, width, places, one_channel, one_position, shift, lo, hi;
    std::int64_t alpha, beta;
    std::int32_t zero;
};
enum class Move : std::int32_t { copy, shuffle, unshuffle, cells, pad, from_pixels, pixels };
struct MovePush final {
    Channels x, y;
    std::int32_t op, from, to, channels, width, height, x_width, x_height, factor, stride, begin, cut, zero;
};
struct LoadPush final { Channels y; std::int32_t type, to, channels, width, height, offset; float scale; };
struct StorePush final { Channels x; std::int32_t type, from, channels, width, height, offset, half_exponent, factor, across; };
constexpr std::int32_t picture = 4;  // of StorePush::type, after those of HostType

// ---- programs in the device's memory ----------------------------------------------------------------------------------

// Where the parameters of a node are, in bytes.
struct Parameters final {
    std::size_t weights{0};
    std::size_t rows{0};
    std::size_t scales{0};
    std::size_t weights_size{0};
    std::int32_t steps{0};        // of four inputs
    std::int64_t set_rows{0};     // in fours of words, and
    std::int64_t set_weights{0};  // texels, from a set to the next one
    std::int64_t sets{1};
    std::int32_t entries{0};      // of a table
    std::vector<VkDescriptorSet> quick;  // for the quick shaders: of each set its parts; none if they cannot compute the layer
    std::int32_t part{0};         // rows in a part
    std::int32_t per{0};          // blocks in a window
};

bool chooses(const fx::Program& program, const fx::Node& node) {
    return (node.op == Op::rescale || node.op == Op::gemm8) && node.inputs.size() > 1U && program.type(node.inputs.back()) == Type::int32;
}

// The constants of a program as they will be in the device's memory.
class Constants final {
public:
    template <class T> std::size_t keep(const std::vector<T>& values) {
        const auto offset = reserve(values.size() * sizeof(T));
        std::memcpy(bytes.data() + offset, values.data(), values.size() * sizeof(T));
        return offset;
    }
    std::size_t reserve(std::size_t size) {
        const auto offset = bytes.size();
        bytes.resize(round_up(offset + std::max<std::size_t>(size, 1), alignment));
        return offset;
    }
    std::vector<std::byte> bytes;
};

struct Quick final {  // offsets, of a part of a layer
    std::size_t node, blocks, weights, pairs, starts, scales, ratios, checks, rows, shared;
};

// Whether all sums of products with bytes stay where 1.5 2^23 plus them is what the profile makes of them. A larger sum is
// fine if the result has left the range before, whatever the residuals are.
bool moderate_sums(const fx::Gemm8& op) {
    for (std::size_t row = 0; row < at(op.out_channels); ++row) {
        std::int64_t most = 0, least = 0;
        for (std::size_t k = 0; k < at(op.in_channels); ++k) {
            const std::int64_t w = op.weights[row * at(op.in_channels) + k];
            most += w > 0 ? 127 * w : -128 * w;
            least += w > 0 ? -128 * w : 127 * w;
        }
        if (most <= 1 << 22 && least >= -(1 << 22)) continue;
        double others = 0.01;
        for (std::size_t k = row; k < op.ratio.size(); k += at(op.out_channels)) others += 32768 * std::fabs(static_cast<double>(op.ratio[k]));
        const double factor = op.factor[row], middle = 12582912 * factor + op.constant[row], reach = (1 << 22) * std::fabs(factor);
        if (op.curve || middle - reach + others > 0 || middle + reach - others < 1) return false;
    }
    return true;
}

// The parameters of the quick shaders for some rows of a layer, and how wrong their results can be. u bounds the error of
// one rounding to nearest, 2 u that of one operation of the GPU, which can round either way.
Quick prepare_quick(const fx::Gemm8& op, Type to, std::size_t set, std::size_t first, std::size_t rows, int steps, Constants& constants) {
    constexpr double u = 0x1p-24, more = 1.05;
    const auto inputs = at(op.in_channels), blocks = rows / block_rows, texels = at(steps) / 4U + 1U, all_rows = at(op.out_channels);
    const bool last = !op.curve && to != Type::wide;
    const double whole = last ? 0 : 12582912, most = last ? 0x1p29 : 0x1p26;  // the sums have to stay within 32 bits
    const auto* const factors = op.factor.data() + set * all_rows + first;
    const auto* const added = op.constant.data() + set * all_rows + first;
    const auto* const weights = op.weights.data() + ((op.weights.size() > all_rows * inputs ? set * all_rows : 0U) + first) * inputs;
    std::vector<float> pairs(2U * rows), scales(4U * blocks), ratios(op.ratio.size() / all_rows * rows);
    std::vector<std::int32_t> starts(rows), checks(4U * blocks * texels);
    for (std::size_t block = 0; block < blocks; ++block) {
        double left = 0, constant = 0;
        double ratio[2]{};
        for (std::size_t row = block * block_rows; row < (block + 1U) * block_rows; ++row) {
            const double factor = factors[row], all = added[row] + whole * factor;
            const double start = factor == 0 || std::fabs(all / factor) > most ? 0 : std::nearbyint(all / factor);
            starts[row] = static_cast<std::int32_t>(start);
            pairs[2U * row] = factors[row];
            pairs[2U * row + 1U] = static_cast<float>(all - start * factor);
            left = std::max(left, std::fabs(all - start * factor));
            constant = std::max(constant, std::fabs(static_cast<double>(added[row])));
            for (std::size_t k = 0; k < op.ratio.size() / all_rows; ++k) {
                const auto value = op.ratio[k * all_rows + first + row];
                ratios[k * rows + row] = value * 0x1p-16F;
                ratio[k] = std::max(ratio[k], std::fabs(static_cast<double>(value)));
            }
        }
        std::array<double, 4> e{};
        if (op.curve) {
            // Each activated number is within 21 u z + (6.4 knee + 11.3 left) u of the profile's.
            const double knee = 1 / -static_cast<double>(op.slope), scale = op.scale[first / block_rows + block], offset = op.offset[first / block_rows + block];
            e = {scale, offset, more * u * (255 * (32 * std::fabs(offset) + std::fabs(scale) * op.group * (9 * knee + 11.5 * left)) + 8), 0};
        } else if (last) {
            // The result is within (10 v + 5 left + constant) u of the profile's, which rounds the sum too.
            e[2] = more * u * ((to == Type::byte ? 255 : 1) * (5 * left + constant) + 8);
        } else {
            // With a residual b and another one c: 13 v + 5 left + 9 b + 12 c, in 4080ths. A residual is at most 32768 ratios.
            e[2] = more * u * (4080 * (5.5 * left + 32768 * (9 * ratio[0] + 12 * ratio[1])) + 8);
        }
        for (std::size_t k = 0; k < 4U; ++k) scales[4U * block + k] = static_cast<float>(e[k]);
        // The sum of the block's rows, modulo 256, as signed bytes.
        auto* check = checks.data() + 4U * block * texels;
        for (std::size_t k = 0; k < inputs; ++k) {
            unsigned sum = 0;
            for (std::size_t row = block * block_rows; row < (block + 1U) * block_rows; ++row) {
                sum += static_cast<unsigned>(weights[row * inputs + k]);
            }
            reinterpret_cast<std::uint8_t*>(check)[k] = static_cast<std::uint8_t>(sum);
        }
        unsigned sum = 0;
        for (std::size_t row = block * block_rows; row < (block + 1U) * block_rows; ++row) sum += static_cast<unsigned>(starts[row]);
        check[4U * (texels - 1U)] = static_cast<std::int32_t>(sum);
    }
    Quick made{};
    made.blocks = blocks;
    made.pairs = constants.keep(pairs);
    made.starts = constants.keep(starts);
    made.scales = constants.keep(scales);
    made.ratios = constants.keep(ratios);
    made.checks = constants.keep(checks);
    return made;
}

Parameters load_gemm8(const fx::Gemm8& op, Constants& constants) {
    Parameters made;
    const auto rows = at(op.out_channels), inputs = at(op.in_channels), sets = op.factor.size() / rows;
    const auto weight_sets = op.weights.size() / (rows * inputs);
    const auto blocks = (rows + block_rows - 1U) / block_rows, held = round_up<std::size_t>(inputs, 16);
    made.steps = static_cast<std::int32_t>(held / 4U);
    made.sets = static_cast<std::int64_t>(sets);
    made.set_rows = static_cast<std::int64_t>(rows);
    made.set_weights = weight_sets > 1U ? static_cast<std::int64_t>(blocks * held) : 0;
    made.weights_size = weight_sets * blocks * held * block_rows;
    made.weights = constants.reserve(made.weights_size);
    // Texels of 4 rows with 4 inputs each: those of a block of 16 rows, then its next inputs.
    for (std::size_t row = 0; row < weight_sets * rows; ++row) {
        const auto set = row / rows, n = row % rows;
        auto* to = constants.bytes.data() + made.weights + (set * blocks + n / block_rows) * held * block_rows + n % block_rows * 4U;
        for (std::size_t k = 0; k < inputs; ++k) to[k / 4U * 4U * block_rows + k % 4U] = static_cast<std::byte>(op.weights[row * inputs + k]);
    }
    std::vector<std::uint32_t> table(4U * sets * rows), scales(4U * op.scale.size());
    for (std::size_t k = 0; k < sets * rows; ++k) {
        table[4U * k] = bits(op.factor[k]);
        table[4U * k + 1U] = bits(op.constant[k]);
    }
    for (std::size_t k = 0; k < op.ratio.size(); ++k) table[4U * (k % rows) + 2U + k / rows] = bits(op.ratio[k]);
    for (std::size_t k = 0; k < op.scale.size(); ++k) {
        scales[4U * k] = bits(op.scale[k]);
        scales[4U * k + 1U] = bits(op.offset[k]);
    }
    made.rows = constants.keep(table);
    made.scales = constants.keep(scales);
    return made;
}

Parameters load_gemm(const fx::Gemm& op, Constants& constants) {
    Parameters made;
    const auto rows = at(op.out_channels), inputs = at(op.in_channels), held = round_up<std::size_t>(rows, 4), steps = (inputs + 3U) / 4U;
    made.steps = static_cast<std::int32_t>(steps);
    const auto plane = held * steps * 4U;
    made.weights_size = 2U * plane;
    made.weights = constants.reserve(made.weights_size);
    auto* low = constants.bytes.data() + made.weights;
    std::vector<std::uint32_t> table(4U * held);
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t k = 0; k < inputs; ++k) {
            const auto w = op.weights[row * inputs + k];
            const auto to = (row / 4U * steps + k / 4U) * 16U + row % 4U * 4U + k % 4U;
            low[to] = static_cast<std::byte>(w & 255);  // as a signed digit, which the high one makes up for
            low[plane + to] = static_cast<std::byte>((w + 128) >> 8 & 255);
        }
        const auto bias = static_cast<std::uint64_t>(op.bias[row]);
        table[4U * row] = static_cast<std::uint32_t>(bias);
        table[4U * row + 1U] = static_cast<std::uint32_t>(bias >> 32U);
        table[4U * row + 2U] = static_cast<std::uint32_t>(op.shift[row]);
    }
    made.rows = constants.keep(table);
    return made;
}

Parameters load_depthwise3x3(const fx::Depthwise& op, Constants& constants) {
    std::vector<std::uint32_t> table;
    for (std::size_t c = 0; c < op.shift.size(); ++c) {
        for (std::size_t k = 0; k < 9U; ++k) table.push_back(static_cast<std::uint32_t>(op.weights[9U * c + k]));
        const auto bias = static_cast<std::uint64_t>(op.bias[c]);
        table.insert(table.end(), {static_cast<std::uint32_t>(bias), static_cast<std::uint32_t>(bias >> 32U), static_cast<std::uint32_t>(op.shift[c])});
    }
    Parameters made;
    made.rows = constants.keep(table);
    return made;
}

Parameters load_depthwise8(const fx::Depthwise8& op, Constants& constants) {
    std::vector<std::uint32_t> table;
    for (std::size_t c = 0; c < op.factor.size(); ++c) {
        for (std::size_t row = 0; row < 3U; ++row) {
            std::uint32_t word = 0;
            for (std::size_t k = 0; k < 3U; ++k) word |= (static_cast<std::uint32_t>(op.weights[9U * c + 3U * row + k]) & 255U) << 8U * k;
            table.push_back(word);
        }
        const double rest = op.constant[c] + 12582912.0 * op.factor[c], u = 0x1p-24;
        table.insert(table.end(), {bits(op.factor[c]), bits(op.constant[c]), bits(static_cast<float>(rest)),
                                   bits(static_cast<float>(1.1 * u * 255 * (8 + 3 * std::fabs(rest)))),
                                   static_cast<std::uint32_t>(std::int32_t{op.outside[c]})});
    }
    table.resize(round_up<std::size_t>(table.size(), 32));  // four channels at once
    Parameters made;
    made.rows = constants.keep(table);
    return made;
}

// Whether the node's tensors have the channels its shader will assume. What a loaded program's parameters must be like is
// checked where it is read.
bool consistent(const fx::Program& program, const fx::Node& node) {
    const auto parts = node.inputs.size() - (chooses(program, node) ? 1U : 0U);
    const auto in = [&](std::size_t k) { return program.tensor_channels[node.inputs[k]]; };
    const int out = program.tensor_channels[node.output], square = node.factor * node.factor;
    const bool alike = std::all_of(node.inputs.begin() + 1, node.inputs.begin() + static_cast<std::ptrdiff_t>(parts),
                                   [&](std::size_t id) { return program.tensor_channels[id] == out; });
    switch (node.op) {
    case Op::gemm: return in(0) == node.gemm.in_channels && out * node.gemm.group == node.gemm.out_channels && alike;
    case Op::gemm8: return in(0) == node.gemm8.in_channels && out * node.gemm8.group == node.gemm8.out_channels && alike;
    case Op::mul: return in(0) == out && (in(1) == out || in(1) == 1);
    case Op::concat: return in(0) + in(1) == out;
    case Op::slice: return node.end - node.begin == out && node.end <= in(0);
    case Op::pixel_shuffle: return in(0) == out * square;
    case Op::pixel_unshuffle:
    case Op::from_pixels: return out == in(0) * square;
    case Op::im2col: return out == in(0) * node.kernel * node.kernel;
    case Op::param_row: return in(0) == 1;
    case Op::pixels: return at(out) == parts * node.pixels.starts.size();
    case Op::add: return in(0) == out && in(1) == out;
    default: return in(0) == out;
    }
}

// ---- plans ------------------------------------------------------------------------------------------------------------

// Channels of a memory that hold a tensor.
struct View final {
    std::size_t memory{none};
    int first{0};
};
struct Size final {
    int height{0};
    int width{0};
    bool operator==(const Size&) const = default;
    [[nodiscard]] int across() const { return (width + 3) / 4; }
    [[nodiscard]] int places() const { return across() * height; }
};
std::size_t tiles(Size size) { return (at(size.places()) + 63U) / 64U; }

struct Memory final {
    int channels{0};            // a multiple of 16
    std::size_t upper{0};       // the bytes of its planes
    std::size_t lower{0};
    std::shared_ptr<Buffer> buffer;  // null: a part of the workspace, from `offset` on
    std::size_t offset{0};
    std::size_t born{none};     // the first and last step that uses it
    std::size_t dies{0};
};

struct Use final {
    std::uint32_t slot{0};
    std::size_t memory{0};
    std::size_t offset{0};
    std::size_t bytes{0};
    bool written{false};
};

struct Step final {
    Kind kind;
    std::array<std::byte, push_bytes> push{};
    std::uint32_t push_size{0};
    std::int64_t groups_x{0};
    std::int64_t groups_y{0};
    std::vector<Use> uses;
    VkDescriptorSet layer{};
    std::optional<std::size_t> indirect;  // of the headers: the number of groups is there
    std::uint64_t work{0};
};

std::int32_t form_of(Type type) { return type == Type::int32 ? 0 : type == Type::wide ? 1 : 2; }
int channels_at_once(Type type) { return type == Type::int32 ? 1 : type == Type::byte ? 4 : 8; }
Memory memory_for(Type form, int channels, Size size) {
    Memory made;
    made.channels = round_up(channels, 16);
    const auto plane = tiles(size) * 64U * 16U * at(made.channels);
    made.upper = form == Type::int32 ? plane : plane / 4U;
    made.lower = form == Type::wide ? plane / 8U : 0U;
    return made;
}

constexpr std::size_t header_bytes = 16;

}  // namespace

struct FxExecutor::Loaded final {
    fx::Program is;  // without weights
    std::vector<Parameters> parameters;  // of the nodes
    std::vector<std::size_t> curves;     // where the delta tables are
    std::shared_ptr<Buffer> constants;
    std::shared_ptr<Device> device;
    VkDescriptorPool pool{};
    ~Loaded() {
        if (pool != VK_NULL_HANDLE) device->vk.DestroyDescriptorPool(device->handle, pool, nullptr);
    }
};

namespace {

class Planner final {
public:
    Planner(const fx::Program& program, const std::vector<Parameters>& parameters, const std::vector<std::size_t>& curves,
            const std::shared_ptr<Buffer>& constants, const VkPhysicalDeviceLimits& limits, bool quick)
        : is_(program), parameters_(parameters), curves_(curves), limits_(limits), quick_(quick), places_(program.tensor_names.size()),
          sizes_(program.tensor_names.size()), given_(program.tensor_names.size()), wanted_(program.tensor_names.size()),
          part_of_(program.tensor_names.size()), needed_(program.nodes.size()), index_(program.tensor_names.size()) {
        Memory all;
        all.upper = constants->size();
        all.buffer = constants;
        memories.push_back(std::move(all));
    }

    [[nodiscard]] Result<void> plan(std::span<const FxTensor> tensors);

    std::vector<Memory> memories;  // the first one: the constants
    std::vector<Step> steps;
    std::size_t workspace{0};
    std::size_t headers{0};        // where they are in the workspace, and
    std::size_t header_count{0};

private:
    enum class Plane : std::uint8_t { upper, lower };

    [[nodiscard]] Error wrong(std::string_view what, std::size_t tensor) const {
        return invalid(is_.name + ", " + is_.tensor_names[tensor] + ": " + std::string(what));
    }
    [[nodiscard]] Channels channels(const View& view) const { return {view.first, memories[view.memory].channels}; }
    [[nodiscard]] Channels fours(const View& view) const { return {view.first / 4, memories[view.memory].channels / 4}; }

    template <class Push>
    Step& add(Shader shader, const Push& push, std::int64_t groups_x, std::int64_t groups_y) {
        static_assert(sizeof(Push) <= push_bytes);
        Step step;
        step.kind.shader = shader;
        std::memcpy(step.push.data(), &push, sizeof push);
        step.push_size = sizeof push;
        step.groups_x = groups_x;
        step.groups_y = groups_y;
        step.work = static_cast<std::uint64_t>(groups_x * groups_y) * 4096U;
        steps.push_back(std::move(step));
        return steps.back();
    }
    template <class Push>
    Step& over(Shader shader, const Push& push, Size size, int channels, int at_once) {
        return add(shader, push, (size.places() + 63) / 64, (channels + at_once - 1) / at_once);
    }
    static void use(Step& step, std::uint32_t slot, std::size_t memory, std::size_t offset, std::size_t bytes, bool written = false) {
        step.uses.push_back({slot, memory, offset, bytes, written});
    }
    // Both planes of a tensor, in two bindings.
    void use(Step& step, std::uint32_t slot, const View& view, bool written = false) const {
        const auto& memory = memories[view.memory];
        use(step, slot, view.memory, 0, memory.upper, written);
        if (memory.lower != 0U) use(step, slot + 1U, view.memory, memory.upper, memory.lower, written);
    }
    void table(Step& step, std::size_t offset) const { use(step, 10, 0, offset, memories[0].upper - offset); }

    std::size_t new_memory(Memory memory) {
        memories.push_back(std::move(memory));
        return memories.size() - 1U;
    }
    std::size_t raw(std::size_t upper, std::size_t lower = 0) {
        Memory memory;
        memory.upper = round_up(upper, alignment);
        memory.lower = lower;
        return new_memory(std::move(memory));
    }

    [[nodiscard]] Result<void> find(std::span<const FxTensor> tensors);
    void join();
    [[nodiscard]] Result<View> output(std::size_t id, Size size);
    void load(const FxTensor& tensor, std::size_t id);
    [[nodiscard]] Result<void> store(const FxTensor& tensor, std::size_t id);
    void copy(const View& from, Type from_form, Size from_size, const View& to, Type to_form, Size size, int channels, int begin, int cut);
    [[nodiscard]] Result<std::int32_t> row(std::size_t id, std::size_t rows) const;
    [[nodiscard]] Result<void> node(std::size_t n);
    [[nodiscard]] Result<void> gemm8(const fx::Node& node, const Parameters& parameters, std::int32_t set);
    [[nodiscard]] Result<void> gemm(const fx::Node& node, const Parameters& parameters);
    [[nodiscard]] Result<void> integers(const fx::Node& node, const Parameters& parameters);
    void arrange();

    const fx::Program& is_;
    const std::vector<Parameters>& parameters_;
    const std::vector<std::size_t>& curves_;
    const VkPhysicalDeviceLimits& limits_;
    bool quick_;
    std::vector<View> places_;
    std::vector<Size> sizes_;
    std::vector<const FxTensor*> given_;   // the inputs
    std::vector<const FxTensor*> wanted_;  // the outputs
    struct Part final { std::size_t whole{none}; int first{0}; };
    std::vector<Part> part_of_;            // of a concatenation, in whose memory the tensor is made
    std::vector<char> needed_;
    std::vector<std::optional<std::int32_t>> index_;  // values that the host can read already
    std::vector<int> uses_;
    std::size_t header_memory_{none};
};

Result<void> Planner::find(std::span<const FxTensor> tensors) {
    for (const auto& tensor : tensors) {
        const auto found = std::find(is_.tensor_names.begin(), is_.tensor_names.end(), tensor.name);
        if (found == is_.tensor_names.end()) return invalid(is_.name + " has no tensor " + tensor.name);
        const auto id = static_cast<std::size_t>(found - is_.tensor_names.begin());
        if (tensor.channels != is_.tensor_channels[id]) return wrong("it has " + std::to_string(is_.tensor_channels[id]) + " channels", id);
        auto& bound = (tensor.output ? wanted_ : given_)[id];
        if (bound != nullptr) return wrong("it is given twice", id);
        bound = &tensor;
        if (tensor.output) continue;
        sizes_[id] = {tensor.height, tensor.width};
        if (tensor.host && tensor.type == HostType::int32 && tensor.channels * tensor.height * tensor.width == 1) {
            std::int32_t value = 0;
            std::memcpy(&value, tensor.memory->data() + tensor.offset, sizeof value);
            index_[id] = value;
        }
    }
    uses_.assign(is_.tensor_names.size(), 0);
    std::vector<char> reached(is_.tensor_names.size(), 0);
    for (std::size_t id = 0; id < wanted_.size(); ++id) reached[id] = wanted_[id] != nullptr;
    for (std::size_t n = is_.nodes.size(); n-- > 0U;) {
        const auto& node = is_.nodes[n];
        if (reached[node.output] == 0 || given_[node.output] != nullptr) continue;
        needed_[n] = 1;
        for (const auto id : node.inputs) {
            reached[id] = 1;
            ++uses_[id];
        }
    }
    std::vector<char> there(is_.tensor_names.size(), 0);
    for (std::size_t id = 0; id < given_.size(); ++id) there[id] = given_[id] != nullptr;
    for (std::size_t n = 0; n < is_.nodes.size(); ++n) {
        if (needed_[n] == 0) continue;
        for (const auto id : is_.nodes[n].inputs) {
            if (there[id] == 0) return wrong("a node needs it, but nothing gives it", id);
        }
        there[is_.nodes[n].output] = 1;
    }
    for (std::size_t id = 0; id < wanted_.size(); ++id) {
        if (wanted_[id] != nullptr && there[id] == 0) return wrong("nothing gives it", id);
    }
    return {};
}

// The tensors that a concatenation puts together are made in its memory, where that can be.
void Planner::join() {
    std::vector<const fx::Node*> maker(is_.tensor_names.size(), nullptr);
    for (std::size_t n = 0; n < is_.nodes.size(); ++n) {
        if (needed_[n] != 0) maker[is_.nodes[n].output] = &is_.nodes[n];
    }
    for (std::size_t n = is_.nodes.size(); n-- > 0U;) {
        const auto& node = is_.nodes[n];
        if (needed_[n] == 0 || node.op != Op::concat) continue;
        int first = 0;
        for (const auto id : node.inputs) {
            int all = first;
            for (auto whole = node.output; part_of_[whole].whole != none; whole = part_of_[whole].whole) all += part_of_[whole].first;
            const auto* made = maker[id];
            // Slices, crops and pads can be views of other memory.
            if (made != nullptr && made->op != Op::slice && made->op != Op::crop_like && made->op != Op::pad && all % 16 == 0 &&
                part_of_[id].whole == none && is_.type(id) == is_.type(node.output) && (wanted_[id] == nullptr || wanted_[id]->host)) {
                part_of_[id] = {node.output, first};
            }
            first += is_.tensor_channels[id];
        }
    }
}

Result<View> Planner::output(std::size_t id, Size size) {
    if (size.height < 1 || size.width < 1 || size.height > 65535 || size.width > 65535) return wrong("its picture would have no or too large a size", id);
    sizes_[id] = size;
    auto root = id;
    int first = 0;
    while (true) {
        if (wanted_[root] != nullptr && Size{wanted_[root]->height, wanted_[root]->width} != size) return wrong("its buffer has another size", root);
        if (part_of_[root].whole == none) break;
        first += part_of_[root].first;
        root = part_of_[root].whole;
    }
    if (places_[root].memory == none) {
        auto memory = memory_for(is_.type(root), is_.tensor_channels[root], size);
        if (wanted_[root] != nullptr && !wanted_[root]->host) memory.buffer = wanted_[root]->memory;
        places_[root].memory = new_memory(std::move(memory));
        sizes_[root] = size;
    } else if (root != id && sizes_[root] != size) {
        return wrong("the tensors of a concatenation differ in size", root);
    }
    places_[id] = {places_[root].memory, first};
    return places_[id];
}

void Planner::copy(const View& from, Type from_form, Size from_size, const View& to, Type to_form, Size size, int count, int begin, int cut) {
    const MovePush push{channels(from), channels(to), static_cast<std::int32_t>(Move::copy), form_of(from_form), form_of(to_form),
                        count, size.width, size.height, from_size.width, from_size.height, 1, 1, begin, cut, 0};
    auto& step = over(Shader::move, push, size, count, channels_at_once(to_form));
    use(step, 1, from);
    use(step, 5, to, true);
}

void Planner::load(const FxTensor& tensor, std::size_t id) {
    const auto form = is_.type(id);
    const Size size{tensor.height, tensor.width};
    if (!tensor.host) {
        auto memory = memory_for(tensor.form, tensor.channels, size);
        memory.buffer = tensor.memory;
        const View held{new_memory(std::move(memory)), 0};
        places_[id] = held;
        if (tensor.form == form) return;
        places_[id] = {new_memory(memory_for(form, tensor.channels, size)), 0};
        copy(held, tensor.form, size, places_[id], form, size, tensor.channels, 0, 0);
        return;
    }
    Memory outside;
    outside.upper = tensor.memory->size();
    outside.buffer = tensor.memory;
    const auto from = new_memory(std::move(outside));
    places_[id] = {new_memory(memory_for(form, tensor.channels, size)), 0};
    const auto element = tensor.type == HostType::int32 ? 4U : tensor.type == HostType::half ? 2U : 1U;
    const auto begin = tensor.offset / alignment * alignment;
    const auto count = at(tensor.channels) * at(tensor.height) * at(tensor.width);
    const LoadPush push{channels(places_[id]), static_cast<std::int32_t>(tensor.type), form_of(form), tensor.channels, tensor.width,
                        tensor.height, static_cast<std::int32_t>((tensor.offset - begin) / element), std::ldexp(1.0F, is_.fa)};
    auto& step = over(Shader::host_load, push, size, tensor.channels, channels_at_once(form));
    use(step, 1, from, begin, round_up<std::size_t>(tensor.offset - begin + count * element, 4));
    use(step, 5, places_[id], true);
}

Result<void> Planner::store(const FxTensor& tensor, std::size_t id) {
    const Size size{tensor.height, tensor.width};
    if (sizes_[id] != size) return wrong("its buffer has another size", id);
    const auto form = is_.type(id);
    if (!tensor.host) {
        if (memories[places_[id].memory].buffer == tensor.memory) return {};
        auto memory = memory_for(form, tensor.channels, size);
        memory.buffer = tensor.memory;
        const View to{new_memory(std::move(memory)), 0};
        copy(places_[id], form, size, to, form, size, tensor.channels, 0, 0);
        return {};
    }
    Memory outside;
    outside.upper = tensor.memory->size();
    outside.buffer = tensor.memory;
    const auto to = new_memory(std::move(outside));
    const auto element = tensor.type == HostType::int32 ? 4U : tensor.type == HostType::half ? 2U : 1U;
    const auto begin = tensor.offset / alignment * alignment;
    const auto bytes = at(tensor.channels) * at(tensor.height) * at(tensor.width) * element;
    const auto groups = static_cast<std::int64_t>((bytes + 255U) / 256U);
    const auto across = std::min<std::int64_t>(groups, limits_.maxComputeWorkGroupCount[0]);
    const StorePush push{channels(places_[id]), static_cast<std::int32_t>(tensor.type), form_of(form), tensor.channels, tensor.width,
                         tensor.height, static_cast<std::int32_t>((tensor.offset - begin) / element), -is_.fa, 1, static_cast<std::int32_t>(across)};
    auto& step = add(Shader::host_store, push, across, (groups + across - 1) / across);
    use(step, 1, places_[id]);
    use(step, 5, to, begin, round_up<std::size_t>(tensor.offset - begin + bytes, 4), true);
    return {};
}

Result<std::int32_t> Planner::row(std::size_t id, std::size_t rows) const {
    if (!index_[id]) return wrong("the index of parameters must come from the host", id);
    if (*index_[id] < 0 || at(*index_[id]) >= rows) {
        return Error(ErrorCode::malformed_bitstream, "exact numerics: " + is_.name + ": qp outside the parameter table", std::string(subsystem));
    }
    return *index_[id];
}

Result<void> Planner::gemm8(const fx::Node& node, const Parameters& parameters, std::int32_t set) {
    const auto& op = node.gemm8;
    const auto from = is_.type(node.inputs[0]), to = is_.type(node.output);
    const auto size = sizes_[node.inputs[0]];
    const auto residuals = static_cast<std::int32_t>(op.ratio.size() / at(op.out_channels));
    auto made = output(node.output, size);
    if (!made) return made.error();
    const auto x = places_[node.inputs[0]], y = made.value();
    const auto work = static_cast<std::uint64_t>(size.places()) * 4U * static_cast<std::uint64_t>(op.out_channels) * static_cast<std::uint64_t>(op.in_channels);
    const auto none_there = Channels{0, 16};
    const auto residual = [&](Step& step, std::int32_t k, std::uint32_t slot) { if (k < residuals) use(step, slot, places_[node.inputs[at(k) + 1U]]); };
    const auto parts = parameters.quick.size() / at(parameters.sets);
    const bool quick = quick_ && parts > 0U && (memories[x.memory].upper + memories[x.memory].lower) / 16U <= limits_.maxTexelBufferElements;
    if (quick && !op.curve && to != Type::wide) {
        for (std::size_t part = 0; part < parts; ++part) {
            const auto first = static_cast<std::int32_t>(part) * parameters.part, rows = std::min(op.out_channels - first, parameters.part);
            LastPush push{size.places(), static_cast<std::int32_t>(memories[x.memory].upper / 16U), fours(x),
                          to == Type::byte ? fours(y) : channels(y), 0};
            push.y.first += to == Type::byte ? first / 4 : first;
            auto& step = add(to == Type::byte ? Shader::quick_last_bytes : Shader::quick_last_numbers, push, rows / block_rows, (size.places() + 63) / 64);
            step.kind.steps = parameters.steps;
            step.layer = parameters.quick[at(set) * parts + part];
            step.work = 2U * work / at(op.out_channels) * at(rows);
            use(step, texel_slot, x.memory, 0, memories[x.memory].upper + memories[x.memory].lower);
            use(step, 5, y, true);
        }
        return {};
    }
    for (std::size_t part = 0; quick && part < parts; ++part) {
        const auto first = static_cast<std::int32_t>(part) * parameters.part, rows = std::min(op.out_channels - first, parameters.part);
        const int variant = op.curve ? (op.group == 1 ? 0 : op.group == 2 ? 1 : 2) : 3 + residuals;
        const int batch = op.group == 4 ? 16 : 8, entry = 1 + batch / 4;
        // Not even a tenth of the results is ever close to a border.
        const auto capacity = std::max<std::int64_t>(4096, std::int64_t{size.places()} * 4 * (rows / batch) / 4);
        const auto list = raw(at(capacity) * at(entry) * 16U);
        if (header_memory_ == none) header_memory_ = raw(0);
        const auto slot = header_count++;
        QuickPush push{static_cast<std::int32_t>(slot), size.places(), fours(x), fours(y),
                       none_there, none_there, rows / 4, static_cast<std::int32_t>(capacity), 0, bits(op.slope)};
        if (residuals > 0) push.a = fours(places_[node.inputs[1]]);
        if (residuals > 1) push.b = fours(places_[node.inputs[2]]);
        push.y.first += first / op.group / 4;
        push.a.first += first / 4;
        push.b.first += first / 4;
        for (const bool fix : {false, true}) {
            auto& step = add(static_cast<Shader>(variant + (fix ? static_cast<int>(Shader::fix_curve1) : 0)), push,
                             rows / block_rows, (size.places() + 63) / 64);
            step.layer = parameters.quick[part];
            if (!fix) {
                step.kind.steps = parameters.steps;
                use(step, texel_slot, x.memory, 0, memories[x.memory].upper);
                step.work = work / at(op.out_channels) * at(rows);
            } else {
                step.indirect = slot * header_bytes;
            }
            residual(step, 0, 1);
            residual(step, 1, 3);
            use(step, 5, y, true);
            use(step, 7, header_memory_, 0, 0, true);  // its size is not known yet
            use(step, 8, list, 0, memories[list].upper, !fix);
        }
    }
    if (quick) return {};
    const PlainPush push{channels(x), channels(y), residuals > 0 ? channels(places_[node.inputs[1]]) : none_there,
                         residuals > 1 ? channels(places_[node.inputs[2]]) : none_there, form_of(from), form_of(to), size.places(),
                         is_.tensor_channels[node.output], parameters.steps, op.group, residuals, op.curve ? 1 : 0,
                         !op.curve && to != Type::wide ? 1 : 0, static_cast<std::int32_t>(set * parameters.set_rows),
                         static_cast<std::int32_t>((parameters.scales - parameters.rows) / 16U), static_cast<std::int32_t>(set * parameters.set_weights),
                         bits(op.slope), 0};
    auto& step = over(Shader::plain, push, size, is_.tensor_channels[node.output], channels_at_once(to));
    step.work = 4U * work;
    use(step, 1, x);
    residual(step, 0, 3);
    residual(step, 1, 7);
    use(step, 5, y, true);
    table(step, parameters.rows);
    use(step, 11, 0, parameters.weights, parameters.weights_size);
    return {};
}

Result<void> Planner::gemm(const fx::Node& node, const Parameters& parameters) {
    const auto& op = node.gemm;
    const auto size = sizes_[node.inputs[0]];
    const auto x = places_[node.inputs[0]];
    const auto residuals = static_cast<std::int32_t>(node.inputs.size() - 1U);
    auto made = output(node.output, size);
    if (!made) return made.error();
    const auto plane = tiles(size) * 64U * 16U * at(parameters.steps);
    const auto digits = raw(plane, plane);
    const DigitsPush first{channels(x), 4 * parameters.steps, size.places(), op.in_channels, op.input_shift};
    auto& split = over(Shader::digits, first, size, op.in_channels, 4);
    use(split, 1, x);
    use(split, 5, View{digits, 0}, true);
    GemmPush push{channels(made.value()), {0, 16}, {0, 16}, 4 * parameters.steps, size.width, size.places(), is_.tensor_channels[node.output],
                  parameters.steps, op.group, residuals, static_cast<std::int32_t>(parameters.weights_size / 32U), -1, 0, 0, 0};
    if (residuals > 0) push.first = channels(places_[node.inputs[1]]);
    if (residuals > 1) push.second = channels(places_[node.inputs[2]]);
    if (node.delta_table >= 0) {
        const auto& table = is_.delta_tables[at(node.delta_table)];
        push.curve = static_cast<std::int32_t>((curves_[at(node.delta_table)] - parameters.rows) / 4U);
        push.reach = static_cast<std::int32_t>(table.h);
        push.bits = table.shift;
    }
    auto& step = over(Shader::gemm, push, size, op.out_channels, 4);
    step.work = static_cast<std::uint64_t>(size.places()) * 32U * static_cast<std::uint64_t>(op.out_channels) * static_cast<std::uint64_t>(op.in_channels);
    use(step, 1, View{digits, 0});
    if (residuals > 0) use(step, 3, places_[node.inputs[1]]);
    if (residuals > 1) use(step, 7, places_[node.inputs[2]]);
    use(step, 5, made.value(), true);
    table(step, parameters.rows);
    use(step, 11, 0, parameters.weights, parameters.weights_size);
    return {};
}

Result<void> Planner::integers(const fx::Node& node, const Parameters& parameters) {
    const auto size = sizes_[node.inputs[0]];
    auto made = output(node.output, size);
    if (!made) return made.error();
    const auto x = places_[node.inputs[0]];
    IntegersPush push{channels(x), {0, 16}, channels(made.value()), 0, size.width, size.places(), 0, 0, node.shift, 0, 0, node.alpha, node.beta, 0};
    const bool two = node.op == Op::mul || node.op == Op::add;
    std::size_t from = none;
    switch (node.op) {
    case Op::mul: push.op = 0; break;
    case Op::affine: push.op = 1; break;
    case Op::add: push.op = 2; break;
    case Op::sat_table:
        push.op = 3;
        push.lo = parameters.entries / 2;
        push.hi = static_cast<std::int32_t>(node.hi);
        from = parameters.rows;
        break;
    case Op::delta:
        push.op = 4;
        push.lo = static_cast<std::int32_t>(is_.delta_tables[at(node.delta_table)].h);
        push.hi = is_.delta_tables[at(node.delta_table)].shift;
        from = curves_[at(node.delta_table)];
        break;
    default:
        push.op = 5;
        push.lo = static_cast<std::int32_t>(node.lo);
        push.hi = static_cast<std::int32_t>(node.hi);
    }
    if (two) {
        const auto other = node.inputs[1];
        push.other = channels(places_[other]);
        push.one_channel = is_.tensor_channels[other] == 1 ? 1 : 0;
        push.one_position = sizes_[other] == Size{1, 1} ? 1 : 0;
        if (sizes_[other] != size && (node.op == Op::add || push.one_position == 0)) return wrong("it has another size than what it is combined with", other);
    }
    auto& step = over(Shader::integers, push, size, is_.tensor_channels[node.output], 1);
    use(step, 1, x);
    if (two) use(step, 3, places_[node.inputs[1]]);
    use(step, 5, made.value(), true);
    if (from != none) table(step, from);
    return {};
}

Result<void> Planner::node(std::size_t n) {
    const auto& node = is_.nodes[n];
    const auto& parameters = parameters_[n];
    const auto from = is_.type(node.inputs[0]), to = is_.type(node.output);
    const auto size = sizes_[node.inputs[0]];
    const auto x = places_[node.inputs[0]];
    const int count = is_.tensor_channels[node.output], f = node.factor;
    std::int32_t set = 0;
    if (chooses(is_, node)) {
        auto chosen = row(node.inputs.back(), at(parameters.sets));
        if (!chosen) return chosen.error();
        set = chosen.value();
    }
    if (node.op == Op::gemm || node.op == Op::gemm8 || node.op == Op::concat || node.op == Op::pixels) {
        const auto parts = node.inputs.size() - (chooses(is_, node) ? 1U : 0U);
        for (std::size_t k = 1; k < parts; ++k) {
            if (sizes_[node.inputs[k]] != size) return wrong("a node's inputs differ in size", node.output);
        }
    }
    const auto view = [&](int begin) -> Result<void> {  // the same numbers in the same places
        places_[node.output] = {x.memory, x.first + begin};
        return {};
    };
    const auto move = [&](Move op, Size out, int factor, int stride, std::size_t from_table) -> Result<void> {
        auto made = output(node.output, out);
        if (!made) return made.error();
        const MovePush push{channels(x), channels(made.value()), static_cast<std::int32_t>(op), form_of(from), form_of(to), count,
                            out.width, out.height, size.width, size.height, factor, stride, 0, 0, 0};
        auto& step = over(Shader::move, push, out, count, channels_at_once(to));
        use(step, 1, x);
        use(step, 5, made.value(), true);
        if (from_table != none) table(step, from_table);
        return {};
    };
    switch (node.op) {
    case Op::gemm: return gemm(node, parameters);
    case Op::gemm8: return gemm8(node, parameters, set);
    case Op::mul:
    case Op::affine:
    case Op::add:
    case Op::sat_table:
    case Op::delta:
    case Op::clamp: return integers(node, parameters);
    case Op::depthwise3x3: {
        auto made = output(node.output, size);
        if (!made) return made.error();
        auto& step = over(Shader::depthwise3x3, Depthwise3x3Push{channels(x), channels(made.value()), size.width, size.height, 0}, size, count, 1);
        use(step, 1, x);
        use(step, 5, made.value(), true);
        table(step, parameters.rows);
        return {};
    }
    case Op::depthwise8: {
        auto made = output(node.output, size);
        if (!made) return made.error();
        auto& step = over(Shader::depthwise8, Depthwise8Push{channels(x), channels(made.value()), size.width, size.height, count, 0}, size, count, 4);
        use(step, 1, x);
        use(step, 5, made.value(), true);
        table(step, parameters.rows);
        return {};
    }
    case Op::rescale: {
        auto made = output(node.output, size);
        if (!made) return made.error();
        const RescalePush push{channels(x), channels(made.value()), form_of(from), form_of(to), size.places(), count, 2 * set * count, 0};
        auto& step = over(Shader::rescale, push, size, count, channels_at_once(to));
        use(step, 1, x);
        use(step, 5, made.value(), true);
        table(step, parameters.rows);
        return {};
    }
    case Op::param_row: {
        auto chosen = size == Size{1, 1} ? row(node.inputs[0], at(parameters.sets)) : wrong("the index of parameters is one number", node.inputs[0]);
        if (!chosen) return chosen.error();
        auto made = output(node.output, {1, 1});
        if (!made) return made.error();
        const LoadPush push{channels(made.value()), 0, form_of(to), count, 1, 1, chosen.value() * count, 1};
        auto& step = over(Shader::host_load, push, {1, 1}, count, channels_at_once(to));
        use(step, 1, 0, parameters.rows, memories[0].upper - parameters.rows);
        use(step, 5, made.value(), true);
        return {};
    }
    case Op::concat: {
        auto made = output(node.output, size);
        if (!made) return made.error();
        int first = 0;
        for (const auto id : node.inputs) {
            const View there{made.value().memory, made.value().first + first};
            if (part_of_[id].whole != node.output || part_of_[id].first != first) {
                copy(places_[id], is_.type(id), size, there, to, size, is_.tensor_channels[id], 0, is_.type(id) == Type::wide && to == Type::byte ? 4 : 0);
            }
            first += is_.tensor_channels[id];
        }
        return {};
    }
    case Op::slice: {
        sizes_[node.output] = size;
        if ((x.first + node.begin) % 16 == 0) return view(node.begin);
        auto made = output(node.output, size);
        if (!made) return made.error();
        copy(x, from, size, made.value(), to, size, count, node.begin, 0);
        return {};
    }
    case Op::crop_like: {
        const auto other = sizes_[node.inputs[1]];
        if (other.height > size.height || other.width > size.width) return wrong("a crop is larger than its input", node.output);
        sizes_[node.output] = other;
        if (other == size) return view(0);
        auto made = output(node.output, other);
        if (!made) return made.error();
        copy(x, from, size, made.value(), to, other, count, 0, 0);
        return {};
    }
    case Op::pixel_shuffle: return move(Move::shuffle, {size.height * f, size.width * f}, f, 1, none);
    case Op::pixel_unshuffle:
    case Op::from_pixels:
        if (size.height % f != 0 || size.width % f != 0) return wrong("its picture has no whole number of cells", node.inputs[0]);
        return move(node.op == Op::from_pixels ? Move::from_pixels : Move::unshuffle, {size.height / f, size.width / f}, f, 1, none);
    case Op::im2col: {
        const int around = node.kernel == 3 ? 2 : 0;
        if (size.height + around < node.kernel || size.width + around < node.kernel) return wrong("its picture is too small", node.inputs[0]);
        return move(Move::cells, {(size.height + around - node.kernel) / node.stride + 1, (size.width + around - node.kernel) / node.stride + 1},
                    node.kernel, node.stride, to == Type::int32 ? none : parameters.rows);
    }
    case Op::pad: {
        const Size padded{round_up(size.height, f), round_up(size.width, f)};
        sizes_[node.output] = padded;
        if (padded == size) return view(0);
        return move(Move::pad, padded, f, 1, none);
    }
    case Op::pixels: {
        const int factor = node.pixels.factor, planes = parameters.entries;
        const Size out{size.height * factor, size.width * factor};
        const auto* wanted = wanted_[node.output];
        // A picture for the host can go straight there.
        if (wanted != nullptr && wanted->host && wanted->type == HostType::uint8 && uses_[node.output] == 0) {
            if (Size{wanted->height, wanted->width} != out) return wrong("its buffer has another size", node.output);
            sizes_[node.output] = out;
            Memory outside;
            outside.upper = wanted->memory->size();
            outside.buffer = wanted->memory;
            const auto there = new_memory(std::move(outside));
            const auto bytes = at(planes) * at(out.height) * at(out.width), begin = wanted->offset / alignment * alignment;
            for (std::size_t k = 0; k < node.inputs.size(); ++k) {
                const auto groups = static_cast<std::int64_t>((bytes + 255U) / 256U);
                const auto across = std::min<std::int64_t>(groups, limits_.maxComputeWorkGroupCount[0]);
                const auto& picture_of = places_[node.inputs[k]];
                const StorePush push{channels(picture_of), picture, form_of(Type::byte), planes, out.width, out.height,
                                     static_cast<std::int32_t>(wanted->offset - begin + k * bytes), 0, factor, static_cast<std::int32_t>(across)};
                auto& step = add(Shader::host_store, push, across, (groups + across - 1) / across);
                use(step, 1, picture_of);
                use(step, 5, there, begin, wanted->offset - begin + node.inputs.size() * bytes, true);
                table(step, parameters.rows);
            }
            return {};
        }
        auto made = output(node.output, out);
        if (!made) return made.error();
        for (std::size_t k = 0; k < node.inputs.size(); ++k) {
            const View there{made.value().memory, made.value().first + static_cast<int>(k) * planes};
            const MovePush push{channels(places_[node.inputs[k]]), channels(there), static_cast<std::int32_t>(Move::pixels), form_of(from), form_of(to),
                                planes, out.width, out.height, size.width, size.height, factor, 1, 0, 0, 0};
            auto& step = over(Shader::move, push, out, planes, 1);
            use(step, 1, places_[node.inputs[k]]);
            use(step, 5, there, true);
            table(step, parameters.rows);
        }
        return {};
    }
    }
    return refused(is_.name + ": an op that this provider does not know");
}

// Gives every memory of the workspace its place: those that are never used at the same time can share it.
void Planner::arrange() {
    if (header_memory_ != none) {
        memories[header_memory_].upper = round_up(header_count * header_bytes, alignment);
        memories[header_memory_].born = 0;
    }
    for (std::size_t n = 0; n < steps.size(); ++n) {
        for (auto& use : steps[n].uses) {
            auto& memory = memories[use.memory];
            if (use.memory == header_memory_) use.bytes = memory.upper;
            memory.born = std::min(memory.born, n);
            memory.dies = std::max(memory.dies, n);
        }
    }
    std::vector<std::size_t> order;
    for (std::size_t k = 0; k < memories.size(); ++k) {
        if (memories[k].buffer == nullptr && memories[k].born != none) order.push_back(k);
    }
    const auto bytes = [&](std::size_t k) { return round_up(memories[k].upper + memories[k].lower, alignment); };
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return bytes(a) > bytes(b); });
    std::vector<std::size_t> placed;
    for (const auto k : order) {
        std::vector<std::pair<std::size_t, std::size_t>> taken;
        for (const auto other : placed) {
            if (memories[other].born <= memories[k].dies && memories[k].born <= memories[other].dies) {
                taken.emplace_back(memories[other].offset, memories[other].offset + bytes(other));
            }
        }
        std::sort(taken.begin(), taken.end());
        std::size_t offset = 0;
        for (const auto& [begin, end] : taken) {
            if (offset + bytes(k) <= begin) break;
            offset = std::max(offset, end);
        }
        memories[k].offset = offset;
        workspace = std::max(workspace, offset + bytes(k));
        placed.push_back(k);
    }
    if (header_memory_ != none) headers = memories[header_memory_].offset;
}

Result<void> Planner::plan(std::span<const FxTensor> tensors) {
    if (auto found = find(tensors); !found) return found;
    join();
    for (std::size_t id = 0; id < given_.size(); ++id) {
        const bool only_index = index_[id] && std::all_of(is_.nodes.begin(), is_.nodes.end(), [&](const fx::Node& node) {
            const auto used = std::count(node.inputs.begin(), node.inputs.end(), id);
            return used == 0 || node.op == Op::param_row || (used == 1 && chooses(is_, node) && node.inputs.back() == id);
        });
        if (given_[id] != nullptr && (uses_[id] > 0 || wanted_[id] != nullptr) && (!only_index || wanted_[id] != nullptr)) load(*given_[id], id);
    }
    for (std::size_t n = 0; n < is_.nodes.size(); ++n) {
        if (needed_[n] == 0) continue;
        if (auto made = node(n); !made) return made;
    }
    for (std::size_t id = 0; id < wanted_.size(); ++id) {
        // What goes straight to the host never has a place of its own.
        if (wanted_[id] == nullptr || places_[id].memory == none) continue;
        if (auto stored = store(*wanted_[id], id); !stored) return stored;
    }
    for (const auto& step : steps) {
        const auto& most = limits_.maxComputeWorkGroupCount;
        if (step.groups_x > most[0] || step.groups_y > most[1]) {
            return Error(ErrorCode::incompatible_target, is_.name + ": the picture is too large for this device", std::string(subsystem));
        }
        for (const auto& use : step.uses) {
            if (use.slot != texel_slot && use.bytes > limits_.maxStorageBufferRange) {
                return Error(ErrorCode::incompatible_target, is_.name + ": this device cannot bind a buffer of " + std::to_string(use.bytes) + " bytes",
                             std::string(subsystem));
            }
        }
    }
    arrange();
    return {};
}

}  // namespace

std::size_t held_bytes(fx::Type form, int channels, int height, int width) {
    const auto memory = memory_for(form, channels, {height, width});
    return memory.upper + memory.lower;
}

// ---- runs -------------------------------------------------------------------------------------------------------------

namespace {
constexpr std::uint32_t sets_in_pool = 64;
constexpr VkPipelineStageFlags shaders = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
constexpr VkPipelineStageFlags readers = shaders | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
constexpr VkAccessFlags reads = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT |
    VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
constexpr VkAccessFlags writes = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;

void barrier(const Device& device, VkCommandBuffer commands, bool for_host = false) {
    VkMemoryBarrier all{};
    all.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    all.srcAccessMask = writes;
    all.dstAccessMask = for_host ? VkAccessFlags{VK_ACCESS_HOST_READ_BIT} : reads;
    device.vk.CmdPipelineBarrier(commands, shaders | VK_PIPELINE_STAGE_TRANSFER_BIT, for_host ? VkPipelineStageFlags{VK_PIPELINE_STAGE_HOST_BIT} : readers, 0, 1, &all, 0, nullptr, 0, nullptr);
}
}  // namespace

Result<std::unique_ptr<Run>> Run::create(std::shared_ptr<Device> device) {
    std::unique_ptr<Run> run(new Run(std::move(device)));
    const auto& on = *run->device_;
    VkCommandPoolCreateInfo pool{};
    pool.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool.queueFamilyIndex = on.queue_family();
    if (const auto status = on.vk.CreateCommandPool(on.handle, &pool, nullptr, &run->pool_); status != VK_SUCCESS) return on.error("vkCreateCommandPool", status);
    VkFenceCreateInfo fence{};
    fence.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fence.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    if (const auto status = on.vk.CreateFence(on.handle, &fence, nullptr, &run->fence_); status != VK_SUCCESS) return on.error("vkCreateFence", status);
    auto report = run->device_->allocate(alignment, true);
    if (!report) return report.error();
    run->report_ = std::move(report.value());
    return run;
}

Run::~Run() {
    const auto& on = *device_;
    if (fence_ != VK_NULL_HANDLE) {
        static_cast<void>(wait());
        on.vk.DestroyFence(on.handle, fence_, nullptr);
    }
    for (const auto pool : descriptor_pools_) on.vk.DestroyDescriptorPool(on.handle, pool, nullptr);
    if (pool_ != VK_NULL_HANDLE) on.vk.DestroyCommandPool(on.handle, pool_, nullptr);
}

bool Run::done() const { return device_->vk.GetFenceStatus(device_->handle, fence_) != VK_NOT_READY; }

Result<void> Run::wait() const {
    constexpr std::uint64_t half_a_minute = 30'000'000'000;
    const auto status = device_->vk.WaitForFences(device_->handle, 1, &fence_, VK_TRUE, half_a_minute);
    return status == VK_SUCCESS ? Result<void>{} : device_->error("vkWaitForFences", status);
}

Result<std::uint32_t> Run::report() const {
    if (auto seen = report_->invalidate(); !seen) return seen.error();
    std::uint32_t word = 0;
    std::memcpy(&word, report_->data(), sizeof word);
    return word;
}

Result<void> Run::begin() {
    if (auto waited = wait(); !waited) return waited;
    kept_.clear();
    sent_ = 0;
    recording_ = false;
    descriptor_count_ = 0;
    for (const auto pool : descriptor_pools_) static_cast<void>(device_->vk.ResetDescriptorPool(device_->handle, pool, 0));
    std::memset(report_->data(), 0, report_->size());
    return report_->flush();
}

Result<VkCommandBuffer> Run::commands() {
    const auto& on = *device_;
    if (recording_) return commands_[sent_];
    if (sent_ == commands_.size()) {
        VkCommandBufferAllocateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        info.commandPool = pool_;
        info.commandBufferCount = 1;
        VkCommandBuffer made{};
        if (const auto status = on.vk.AllocateCommandBuffers(on.handle, &info, &made); status != VK_SUCCESS) return on.error("vkAllocateCommandBuffers", status);
        commands_.push_back(made);
    }
    VkCommandBufferBeginInfo info{};
    info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (const auto status = on.vk.BeginCommandBuffer(commands_[sent_], &info); status != VK_SUCCESS) return on.error("vkBeginCommandBuffer", status);
    recording_ = true;
    return commands_[sent_];
}

Result<void> Run::send(bool last) {
    auto recorded = commands();
    if (!recorded) return recorded.error();
    const auto& on = *device_;
    if (last) barrier(on, recorded.value(), true);
    if (const auto status = on.vk.EndCommandBuffer(recorded.value()); status != VK_SUCCESS) return on.error("vkEndCommandBuffer", status);
    recording_ = false;
    ++sent_;
    if (last) {
        if (const auto status = on.vk.ResetFences(on.handle, 1, &fence_); status != VK_SUCCESS) return on.error("vkResetFences", status);
    }
    return device_->submit(recorded.value(), last ? fence_ : VK_NULL_HANDLE);
}

Result<VkDescriptorSet> Run::descriptors() {
    const auto& on = *device_;
    const auto pool_index = descriptor_count_ / sets_in_pool;
    if (pool_index == descriptor_pools_.size()) {
        const std::array sizes{VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, sets_in_pool * (tensor_slots - 1U)},
                               VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, sets_in_pool}};
        VkDescriptorPoolCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        info.maxSets = sets_in_pool;
        info.poolSizeCount = static_cast<std::uint32_t>(sizes.size());
        info.pPoolSizes = sizes.data();
        VkDescriptorPool made{};
        if (const auto status = on.vk.CreateDescriptorPool(on.handle, &info, nullptr, &made); status != VK_SUCCESS) return on.error("vkCreateDescriptorPool", status);
        descriptor_pools_.push_back(made);
    }
    const auto layout = on.tensor_layout();
    VkDescriptorSetAllocateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    info.descriptorPool = descriptor_pools_[pool_index];
    info.descriptorSetCount = 1;
    info.pSetLayouts = &layout;
    VkDescriptorSet made{};
    if (const auto status = on.vk.AllocateDescriptorSets(on.handle, &info, &made); status != VK_SUCCESS) return on.error("vkAllocateDescriptorSets", status);
    ++descriptor_count_;
    return made;
}

// ---- the executor -------------------------------------------------------------------------------------------------------

FxExecutor::FxExecutor(std::shared_ptr<Device> device) : device_(std::move(device)) {}
FxExecutor::~FxExecutor() = default;

const FxExecutor::Loaded& FxExecutor::loaded(std::size_t program) const {
    const std::shared_lock lock(mutex_);
    return *programs_[program];
}

fx::Type FxExecutor::form(std::size_t program, std::string_view tensor) const {
    const auto& is = loaded(program).is;
    const auto found = std::find(is.tensor_names.begin(), is.tensor_names.end(), tensor);
    return found == is.tensor_names.end() ? Type::int32 : is.type(static_cast<std::size_t>(found - is.tensor_names.begin()));
}

Result<std::size_t> FxExecutor::load(fx::Program program, void (*change)(std::span<std::byte>)) {
    auto made = std::make_unique<Loaded>();
    made->device = device_;
    Constants constants;
    std::vector<Quick> quick;
    std::vector<Kind> wanted{{Shader::host_load}, {Shader::host_store}, {Shader::move}};
    for (std::size_t n = 0; n < program.nodes.size(); ++n) {
        auto& node = program.nodes[n];
        if (!consistent(program, node)) return refused(program.name + ": the node of " + program.tensor_names[node.output] + " is inconsistent");
        Parameters parameters;
        switch (node.op) {
        case Op::gemm: {
            if (node.gemm.in_channels > 32768) return refused(program.name + ": the sums of " + program.tensor_names[node.output] + " need more than 32 bits");
            parameters = load_gemm(node.gemm, constants);
            wanted.insert(wanted.end(), {{Shader::digits}, {Shader::gemm}});
            node.gemm.weights = {};
            node.gemm.bias = {};
            node.gemm.shift = {};
            break;
        }
        case Op::gemm8: {
            auto& op = node.gemm8;
            parameters = load_gemm8(op, constants);
            const auto window = window_bytes / (at(parameters.steps) * 4U * block_rows);
            const auto to = program.type(node.output);
            const auto rows = at(op.out_channels), part = std::min(window * weight_windows * block_rows, at(most_rows));
            const bool last = !op.curve && to != Type::wide;
            const bool normal = last ? program.type(node.inputs[0]) == Type::wide
                                     : parameters.sets == 1 && (!op.curve || op.slope < -0x1p-20F) && moderate_sums(op);
            if (device_->quick() && normal && op.out_channels % block_rows == 0 && 4 * parameters.steps <= most_inputs) {
                parameters.per = static_cast<std::int32_t>(window);
                parameters.part = static_cast<std::int32_t>(part);
                for (std::size_t first = 0; first < at(parameters.sets) * rows; first += std::min(part, rows - first % rows)) {
                    const auto set = first / rows, row = first % rows;
                    quick.push_back(prepare_quick(op, to, set, row, std::min(part, rows - row), parameters.steps, constants));
                    quick.back().node = n;
                    quick.back().weights = parameters.weights + (set * at(parameters.set_weights) + row * at(parameters.steps) / 4U) * 16U;
                    quick.back().rows = parameters.rows + first * 16U;
                    quick.back().shared = parameters.scales + row / block_rows * 16U;
                }
                const int variant = op.curve ? (op.group == 1 ? 0 : op.group == 2 ? 1 : 2) : 3 + static_cast<int>(op.ratio.size() / rows);
                if (last) wanted.push_back({to == Type::byte ? Shader::quick_last_bytes : Shader::quick_last_numbers, parameters.steps});
                else wanted.insert(wanted.end(), {{static_cast<Shader>(variant), parameters.steps}, {static_cast<Shader>(variant + static_cast<int>(Shader::fix_curve1))}});
            }
            wanted.push_back({Shader::plain});  // also what checks and repairs the others
            op.weights = {};
            break;
        }
        case Op::depthwise3x3:
            parameters = load_depthwise3x3(node.depthwise, constants);
            wanted.push_back({Shader::depthwise3x3});
            node.depthwise = {};
            break;
        case Op::depthwise8:
            parameters = load_depthwise8(node.depthwise8, constants);
            wanted.push_back({Shader::depthwise8});
            node.depthwise8 = {};
            break;
        case Op::rescale: {
            std::vector<std::uint32_t> table;
            for (std::size_t k = 0; k < node.rescale.factor.size(); ++k) {
                table.insert(table.end(), {bits(node.rescale.factor[k]), bits(node.rescale.constant[k])});
            }
            parameters.rows = constants.keep(table);
            parameters.sets = static_cast<std::int64_t>(node.rescale.factor.size()) / program.tensor_channels[node.output];
            wanted.push_back({Shader::rescale});
            break;
        }
        case Op::param_row:
            parameters.rows = constants.keep(std::vector<std::int32_t>(node.rows.begin(), node.rows.end()));
            parameters.sets = static_cast<std::int64_t>(node.rows.size()) / program.tensor_channels[node.output];
            break;
        case Op::sat_table:
            parameters.rows = constants.keep(node.table);
            parameters.entries = static_cast<std::int32_t>(node.table.size());
            wanted.push_back({Shader::integers});
            break;
        case Op::pixels:
            parameters.rows = constants.keep(node.pixels.starts);
            parameters.entries = static_cast<std::int32_t>(node.pixels.starts.size());
            break;
        case Op::im2col:
            if (!node.outside.empty()) parameters.rows = constants.keep(node.outside);
            break;
        case Op::mul:
        case Op::affine:
        case Op::add:
        case Op::delta:
        case Op::clamp: wanted.push_back({Shader::integers}); break;
        default: break;
        }
        made->parameters.push_back(parameters);
    }
    for (const auto& table : program.delta_tables) made->curves.push_back(constants.keep(std::vector<std::int32_t>(table.dc.begin(), table.dc.end())));
    constants.reserve(window_bytes);  // what the uniform buffers have room for can end behind the last layer's
    if (auto compiled = device_->prepare(wanted); !compiled) return compiled.error();

    // Into the device's own memory.
    if (change != nullptr) change(constants.bytes);
    auto staging = device_->allocate(constants.bytes.size(), true);
    if (!staging) return staging.error();
    std::memcpy(staging.value()->data(), constants.bytes.data(), constants.bytes.size());
    if (auto flushed = staging.value()->flush(); !flushed) return flushed.error();
    auto memory = device_->allocate(constants.bytes.size(), false);
    if (!memory) return memory.error();
    made->constants = memory.value();
    auto run = Run::create(device_);
    if (!run) return run.error();
    if (auto begun = run.value()->begin(); !begun) return begun.error();
    auto commands = run.value()->commands();
    if (!commands) return commands.error();
    const VkBufferCopy all{0, 0, constants.bytes.size()};
    const auto& vk = device_->vk;
    vk.CmdCopyBuffer(commands.value(), staging.value()->handle(), made->constants->handle(), 1, &all);
    barrier(*device_, commands.value());
    if (auto sent = run.value()->send(true); !sent) return sent.error();
    if (auto waited = run.value()->wait(); !waited) return waited.error();

    if (!quick.empty()) {
        const auto layers = static_cast<std::uint32_t>(quick.size());
        const std::array sizes{VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, layers * (weight_windows + 4U)},
                               VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, layers},
                               VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, layers * 2U}};
        VkDescriptorPoolCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        info.maxSets = layers;
        info.poolSizeCount = static_cast<std::uint32_t>(sizes.size());
        info.pPoolSizes = sizes.data();
        if (const auto status = vk.CreateDescriptorPool(device_->handle, &info, nullptr, &made->pool); status != VK_SUCCESS) return device_->error("vkCreateDescriptorPool", status);
    }
    for (const auto& layer : quick) {
        auto& parameters = made->parameters[layer.node];
        const auto layout = device_->layer_layout();
        VkDescriptorSetAllocateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        info.descriptorPool = made->pool;
        info.descriptorSetCount = 1;
        info.pSetLayouts = &layout;
        if (const auto status = vk.AllocateDescriptorSets(device_->handle, &info, &parameters.quick.emplace_back()); status != VK_SUCCESS) return device_->error("vkAllocateDescriptorSets", status);
        const auto buffer = made->constants->handle();
        std::vector<VkDescriptorBufferInfo> windows;
        const auto stride = at(parameters.per) * at(parameters.steps) * 4U * block_rows;
        for (std::size_t k = 0; k < weight_windows; ++k) {
            const bool there = k * stride < layer.blocks * at(parameters.steps) * 4U * block_rows;
            windows.push_back({buffer, layer.weights + (there ? k * stride : 0U), window_bytes});
        }
        const std::array<VkDescriptorBufferInfo, 6> parts{{{buffer, layer.pairs, 32768}, {buffer, layer.starts, 16384}, {buffer, layer.scales, 4096},
                                                           {buffer, layer.ratios, 32768}, {buffer, layer.rows, constants.bytes.size() - layer.rows},
                                                           {buffer, layer.shared, constants.bytes.size() - layer.shared}}};
        auto checks = made->constants->texels(layer.checks, layer.blocks * (at(parameters.steps) / 4U + 1U) * 16U);
        if (!checks) return checks.error();
        std::vector<VkWriteDescriptorSet> writes_all;
        const auto write = [&](std::uint32_t slot, VkDescriptorType type, std::uint32_t count, const VkDescriptorBufferInfo* buffers, const VkBufferView* view) {
            VkWriteDescriptorSet one{};
            one.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            one.dstSet = parameters.quick.back();
            one.dstBinding = slot;
            one.descriptorCount = count;
            one.descriptorType = type;
            one.pBufferInfo = buffers;
            one.pTexelBufferView = view;
            writes_all.push_back(one);
        };
        write(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, weight_windows, windows.data(), nullptr);
        for (std::uint32_t k = 0; k < 4U; ++k) write(k + 1U, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, &parts[k], nullptr);
        write(5, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1, nullptr, &checks.value());
        for (std::uint32_t k = 4; k < 6U; ++k) write(k + 2U, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, &parts[k], nullptr);
        vk.UpdateDescriptorSets(device_->handle, static_cast<std::uint32_t>(writes_all.size()), writes_all.data(), 0, nullptr);
    }
    made->is = std::move(program);
    const std::unique_lock lock(mutex_);
    programs_.push_back(std::move(made));
    return programs_.size() - 1U;
}

Result<void> FxExecutor::start(std::size_t program, std::span<const FxTensor> tensors, bool quick, Run& run) {
    auto started = record(program, tensors, quick, run);
    // Its first commands may be running already, and use what the caller is about to free.
    if (!started) device_->wait_idle();
    return started;
}

Result<void> FxExecutor::record(std::size_t program, std::span<const FxTensor> tensors, bool quick, Run& run) {
    const auto& it = loaded(program);
    Planner planner(it.is, it.parameters, it.curves, it.constants, device_->limits(), quick);
    if (auto planned = planner.plan(tensors); !planned) return planned;
    if (workspace_ == nullptr || workspace_->size() < planner.workspace) {
        workspace_.reset();  // the runs that use it keep it
        auto larger = device_->allocate(planner.workspace, false);
        if (!larger) return larger.error();
        workspace_ = std::move(larger.value());
    }
    if (auto begun = run.begin(); !begun) return begun;
    run.kept_.push_back(workspace_);
    run.kept_.push_back(it.constants);
    for (const auto& tensor : tensors) run.kept_.push_back(tensor.memory);

    const auto& vk = device_->vk;
    struct Range final { VkBuffer buffer; std::size_t begin, end; };
    std::vector<Range> read, written;  // since the last barrier
    const auto meets = [](const std::vector<Range>& ranges, const Range& range) {
        return std::any_of(ranges.begin(), ranges.end(), [&](const Range& r) { return r.buffer == range.buffer && r.begin < range.end && range.begin < r.end; });
    };
    std::uint64_t work = 0;
    for (std::size_t n = 0; n < planner.steps.size(); ++n) {
        const auto& step = planner.steps[n];
        if (work > 0U && work + step.work > work_at_once) {
            if (auto sent = run.send(false); !sent) return sent;
            work = 0;
        }
        work += step.work;
        auto recorded = run.commands();
        if (!recorded) return recorded.error();
        const auto commands = recorded.value();
        if (n == 0U) {
            barrier(*device_, commands);  // after all earlier runs
            if (planner.header_count > 0U) {
                std::vector<std::uint32_t> headers;
                for (std::size_t k = 0; k < planner.header_count; ++k) headers.insert(headers.end(), {0U, 1U, 1U, 0U});
                vk.CmdUpdateBuffer(commands, workspace_->handle(), planner.headers, headers.size() * 4U, headers.data());
                barrier(*device_, commands);
            }
        }
        std::array<VkDescriptorBufferInfo, tensor_slots> buffers{};
        buffers.fill({run.report_->handle(), 0, alignment});  // what a shader does not use needs something too
        VkBufferView view{};
        bool conflict = false;
        std::vector<Range> new_read, new_written;
        for (const auto& use : step.uses) {
            const auto& memory = planner.memories[use.memory];
            auto& buffer = memory.buffer != nullptr ? *memory.buffer : *workspace_;
            const auto offset = memory.offset + use.offset;
            if (use.slot == texel_slot) {
                auto texels = buffer.texels(offset, use.bytes);
                if (!texels) return texels.error();
                view = texels.value();
            } else {
                buffers[use.slot] = {buffer.handle(), offset, use.bytes};
            }
            if (use.memory == 0U) continue;  // the constants
            const Range range{buffer.handle(), offset, offset + use.bytes};
            conflict = conflict || meets(written, range) || (use.written && meets(read, range));
            (use.written ? new_written : new_read).push_back(range);
        }
        if (conflict) {
            barrier(*device_, commands);
            read.clear();
            written.clear();
        }
        read.insert(read.end(), new_read.begin(), new_read.end());
        written.insert(written.end(), new_written.begin(), new_written.end());

        auto set = run.descriptors();
        if (!set) return set.error();
        std::array<VkWriteDescriptorSet, tensor_slots> bindings{};
        std::uint32_t count = 0;
        for (std::uint32_t slot = 0; slot < tensor_slots; ++slot) {
            if (slot == texel_slot && view == VK_NULL_HANDLE) continue;
            auto& one = bindings[count++];
            one.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            one.dstSet = set.value();
            one.dstBinding = slot;
            one.descriptorCount = 1;
            one.descriptorType = slot == texel_slot ? VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            one.pBufferInfo = slot == texel_slot ? nullptr : &buffers[slot];
            one.pTexelBufferView = slot == texel_slot ? &view : nullptr;
        }
        vk.UpdateDescriptorSets(device_->handle, count, bindings.data(), 0, nullptr);
        const auto& pipeline = device_->pipeline(step.kind);
        const std::array sets{set.value(), step.layer};
        vk.CmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.handle);
        vk.CmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.layout, 0, step.layer != VK_NULL_HANDLE ? 2U : 1U, sets.data(), 0, nullptr);
        vk.CmdPushConstants(commands, pipeline.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, step.push_size, step.push.data());
        if (step.indirect) vk.CmdDispatchIndirect(commands, workspace_->handle(), planner.headers + *step.indirect);
        else vk.CmdDispatch(commands, static_cast<std::uint32_t>(step.groups_x), static_cast<std::uint32_t>(step.groups_y), 1);
    }
    return run.send(true);
}

}  // namespace nvcr::vulkan
