#include "self_test.hpp"

#include <cmath>
#include <cstring>
#include <random>

namespace nvcr::vulkan {
namespace {

using fx::Op;
using fx::Type;

struct Maker final {
    fx::Program program;
    std::mt19937 random{20261228};

    std::int32_t between(std::int32_t lo, std::int32_t hi) {
        return lo + static_cast<std::int32_t>(random() % static_cast<std::uint32_t>(hi - lo + 1));
    }
    std::size_t tensor(Type type, int channels) {
        program.tensor_names.push_back("t" + std::to_string(program.tensor_names.size()));
        program.tensor_channels.push_back(channels);
        program.tensor_types.push_back(type);
        return program.tensor_names.size() - 1U;
    }
    std::size_t input(Type type, int channels) {
        program.inputs.push_back(tensor(type, channels));
        return program.inputs.back();
    }
    std::size_t add(fx::Node node, std::vector<std::size_t> inputs, Type type, int channels) {
        node.inputs = std::move(inputs);
        node.output = tensor(type, channels);
        program.outputs.push_back(node.output);
        program.nodes.push_back(std::move(node));
        return program.outputs.back();
    }
    // Sums of `in` random products with random bytes are within a few times 50^2 sqrt(in), which the factors make about 1.
    std::size_t gemm8(std::size_t x, int in, int out, Type to, bool curve, int group, std::vector<std::size_t> residuals) {
        fx::Node node;
        node.op = Op::gemm8;
        auto& op = node.gemm8;
        op.in_channels = in;
        op.out_channels = out * group;
        op.curve = curve;
        op.group = group;
        for (int k = 0; k < op.out_channels * in; ++k) op.weights.push_back(static_cast<std::int8_t>(between(-128, 127)));
        const bool all_bits = !curve && to != Type::wide;
        const float reach = (all_bits && program.type(x) == Type::wide ? 16.0F : 1.0F) * 5500.0F * std::sqrt(static_cast<float>(in));
        const float result = to == Type::int32 ? 100000.0F : curve ? 4.0F : 0.3F;
        for (int k = 0; k < op.out_channels; ++k) {
            op.factor.push_back(result / reach * (1.0F + static_cast<float>(between(0, 1000)) / 1000.0F));
            const float middle = to == Type::int32 || curve ? 0.0F : 0.5F;
            op.constant.push_back(all_bits ? middle : -12582912.0F * op.factor.back() + middle);
        }
        for (std::size_t r = 0; r < residuals.size(); ++r) {
            for (int k = 0; k < op.out_channels; ++k) op.ratio.push_back(static_cast<float>(between(-1000, 1000)) * 1e-8F);
        }
        if (curve) {
            op.slope = -0.4F;
            for (int k = 0; k < (op.out_channels + 15) / 16; ++k) {
                op.scale.push_back(0.1F / static_cast<float>(group));
                op.offset.push_back(static_cast<float>(between(0, 100)) / 1000.0F);
            }
        }
        std::vector<std::size_t> inputs{x};
        inputs.insert(inputs.end(), residuals.begin(), residuals.end());
        return add(std::move(node), std::move(inputs), to, out);
    }
    std::size_t rescale(std::size_t x, float factor, float constant, Type to) {
        fx::Node node;
        node.op = Op::rescale;
        const auto channels = program.tensor_channels[x];
        for (int k = 0; k < channels; ++k) {
            node.rescale.factor.push_back(factor * (1.0F + static_cast<float>(k) / 97.0F));
            node.rescale.constant.push_back(constant);
        }
        return add(std::move(node), {x}, to, channels);
    }
};

fx::Program make(Maker& m) {
    m.program.name = "the self-test";
    const auto bytes = m.input(Type::byte, 64), wide = m.input(Type::wide, 32), numbers = m.input(Type::int32, 32);
    // nvcr.fx.v2
    m.gemm8(bytes, 64, 32, Type::byte, true, 1, {});
    m.gemm8(bytes, 64, 32, Type::byte, true, 2, {});
    m.gemm8(bytes, 64, 32, Type::byte, true, 4, {});
    m.gemm8(wide, 32, 32, Type::wide, false, 1, {});
    const auto added = m.gemm8(bytes, 64, 32, Type::wide, false, 1, {wide});
    m.gemm8(bytes, 64, 32, Type::wide, false, 1, {wide, added});
    m.gemm8(wide, 32, 7, Type::byte, false, 1, {});
    m.gemm8(bytes, 64, 7, Type::int32, false, 1, {});
    m.gemm8(wide, 32, 32, Type::byte, false, 1, {});
    m.gemm8(wide, 32, 32, Type::int32, false, 1, {});
    fx::Node filter;
    filter.op = Op::depthwise8;
    for (int k = 0; k < 9 * 64; ++k) filter.depthwise8.weights.push_back(static_cast<std::int8_t>(m.between(-128, 127)));
    for (int k = 0; k < 64; ++k) {
        filter.depthwise8.factor.push_back(static_cast<float>(m.between(500, 1500)) * 1e-8F);
        filter.depthwise8.constant.push_back(0.5F - 12582912.0F * filter.depthwise8.factor.back());
        filter.depthwise8.outside.push_back(static_cast<std::int8_t>(m.between(-128, 127)));
    }
    m.add(filter, {bytes}, Type::byte, 64);
    m.rescale(wide, 2e-5F, 0.4F, Type::byte);
    m.rescale(bytes, 700.3F, 0.5F, Type::int32);
    m.rescale(numbers, 1e-9F, 0.5F, Type::wide);
    // nvcr.fx.v1
    fx::DeltaTable table;
    table.h = 1 << 15;
    table.shift = 6;
    for (int k = 0; k <= 1 << 10; ++k) table.dc.push_back(static_cast<std::int16_t>(m.between(-3000, 3000)));
    m.program.delta_tables.push_back(table);
    for (const int group : {1, 4}) {
        fx::Node node;
        node.op = Op::gemm;
        node.delta_table = group == 4 ? 0 : -1;
        auto& op = node.gemm;
        op.in_channels = 32;
        op.out_channels = 32 * group;
        op.group = group;
        op.input_shift = 14;
        for (int k = 0; k < 32 * op.out_channels; ++k) op.weights.push_back(m.between(-32639, 32639));
        for (int k = 0; k < op.out_channels; ++k) {
            op.bias.push_back(std::int64_t{m.between(-(1 << 30), 1 << 30)} * 1000);
            op.shift.push_back(m.between(12, 16));
        }
        m.add(std::move(node), {numbers, numbers}, Type::int32, 32);
    }
    fx::Node spatial;
    spatial.op = Op::depthwise3x3;
    for (int k = 0; k < 9 * 32; ++k) spatial.depthwise.weights.push_back(m.between(-(1 << 20), 1 << 20));
    for (int k = 0; k < 32; ++k) {
        spatial.depthwise.bias.push_back(std::int64_t{m.between(-(1 << 30), 1 << 30)} * 1000);
        spatial.depthwise.shift.push_back(24);
    }
    m.add(std::move(spatial), {numbers}, Type::int32, 32);
    fx::Node product;
    product.op = Op::mul;
    product.shift = 30;
    m.add(product, {numbers, numbers}, Type::int32, 32);
    for (const auto op : {Op::delta, Op::affine}) {
        fx::Node node;
        node.op = op;
        node.delta_table = 0;
        node.alpha = -(1 << 23) - 5;
        node.beta = std::int64_t{-3} << 40;
        node.shift = 26;
        m.add(node, {numbers}, Type::int32, 32);
    }
    for (const auto op : {Op::im2col, Op::pixel_shuffle}) {
        fx::Node node;
        node.op = op;
        node.factor = 2;
        for (int k = 0; k < 64 && op == Op::im2col; ++k) node.outside.push_back(m.between(-128, 127));
        m.add(node, {bytes}, Type::byte, op == Op::im2col ? 576 : 16);
    }
    return m.program;
}

}  // namespace

Result<void> self_test(const std::shared_ptr<Device>& device, FxExecutor& executor, bool quick) {
    constexpr int height = 9, width = 30;  // more than 64 places, and rows that end within one
    Maker maker;
    const auto program = make(maker);
    std::vector<fx::Tensor> inputs;
    std::vector<FxTensor> tensors;
    const auto exchange = [&](std::size_t id, int h, int w, bool output) -> Result<void> {
        const int channels = program.tensor_channels[id];
        auto memory = device->allocate(static_cast<std::size_t>(channels * h * w) * 4U, true);
        if (!memory) return memory.error();
        FxTensor tensor;
        tensor.name = program.tensor_names[id];
        tensor.channels = channels;
        tensor.height = h;
        tensor.width = w;
        tensor.output = output;
        tensor.memory = std::move(memory.value());
        tensor.host = true;
        tensors.push_back(std::move(tensor));
        return {};
    };
    for (const auto id : program.inputs) {
        fx::Tensor x{program.tensor_channels[id], height, width, {}};
        const auto most = program.type(id) == Type::int32 ? 1 << 29 : program.type(id) == Type::wide ? 2032 : 127;
        for (int k = 0; k < x.channels * height * width; ++k) x.values.push_back(maker.between(-most, most));
        if (auto made = exchange(id, height, width, false); !made) return made;
        std::memcpy(tensors.back().memory->data(), x.values.data(), x.values.size() * 4U);
        if (auto flushed = tensors.back().memory->flush(); !flushed) return flushed;
        inputs.push_back(std::move(x));
    }
    const auto expected = fx::run(program, inputs);
    if (!expected) return expected.error();
    for (std::size_t k = 0; k < program.outputs.size(); ++k) {
        const auto& y = expected.value()[k];
        if (auto made = exchange(program.outputs[k], y.height, y.width, true); !made) return made;
    }
    auto loaded = executor.load(program);
    if (!loaded) return loaded.error();
    auto run = Run::create(device);
    if (!run) return run.error();
    if (auto started = executor.start(loaded.value(), tensors, quick, *run.value()); !started) return started;
    if (auto waited = run.value()->wait(); !waited) return waited;
    const auto report = run.value()->report();
    if (!report) return report.error();
    std::string wrong = report.value() == 0U ? "" : "report " + std::to_string(report.value());
    for (std::size_t k = 0; k < program.outputs.size(); ++k) {
        const auto& y = tensors[program.inputs.size() + k];
        const auto& values = expected.value()[k].values;
        if (auto seen = y.memory->invalidate(); !seen) return seen;
        if (std::memcmp(y.memory->data(), values.data(), values.size() * 4U) != 0) wrong += (wrong.empty() ? "" : ", ") + std::string("result ") + std::to_string(k);
    }
    if (wrong.empty()) return {};
    return Error(ErrorCode::incompatible_target, device->name() + " computes wrong numbers in the self-test (" + wrong + ")", "vulkan");
}

}  // namespace nvcr::vulkan
