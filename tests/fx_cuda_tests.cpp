// nvcr.fx.v1 and nvcr.fx.v2 on CUDA: the GPU programs must compute exactly the CPU reference's integers and fail on exactly the same
// inputs, however a program is split, and never write outside their tensors.
//
// usage: nvcr_fx_cuda_tests [PROGRAM_DIR [WIDTHxHEIGHT...]]
//   PROGRAM_DIR: a codec's fx programs; every stage then runs on seeded inputs at the given picture sizes.

#include "deterministic/fx_program.hpp"
#include "fx_inputs.hpp"
#include "provider/cuda/fx_executor.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace {

namespace det = nvcr::deterministic::fx;
using nvcr::cuda::FxExecutor;
using nvcr::cuda::FxTensor;

int failures = 0;

void expect(bool condition, const std::string& message) {
    if (condition) return;
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
}

void must(cudaError_t status) {
    if (status == cudaSuccess) return;
    std::cerr << "CUDA: " << cudaGetErrorString(status) << '\n';
    std::exit(1);
}

// A tensor on the device between two guards that nobody may touch.
class DeviceTensor final {
public:
    DeviceTensor(const std::string& name, int channels, nvcr::cuda::Extent extent, bool interleaved,
                 FxTensor::Type type = FxTensor::Type::int32)
        : name_(name), count_(type == FxTensor::Type::int32 ? static_cast<std::size_t>(channels * extent.height * extent.width)
                                                            : FxTensor::packed_bytes(type, channels, extent) / 4U) {
        must(cudaMalloc(&memory_, bytes()));
        must(cudaMemset(memory_, pattern, bytes()));
        view = {name_, channels, extent, static_cast<std::int32_t*>(memory_) + guard, interleaved, type};
    }
    DeviceTensor(const DeviceTensor&) = delete;
    DeviceTensor& operator=(const DeviceTensor&) = delete;
    ~DeviceTensor() { static_cast<void>(cudaFree(memory_)); }

    void write(const std::vector<std::int32_t>& planar) {
        std::vector<std::int32_t> values(count_);
        each([&](std::size_t there, std::size_t here) { values[there] = planar[here]; });
        must(cudaMemcpy(view.data, values.data(), count_ * 4U, cudaMemcpyHostToDevice));
    }
    std::vector<std::int32_t> read() {
        std::vector<std::int32_t> all(count_ + 2U * guard);
        must(cudaMemcpy(all.data(), memory_, bytes(), cudaMemcpyDeviceToHost));
        std::int32_t untouched = 0;
        std::memset(&untouched, pattern, sizeof(untouched));
        const auto clean = [&](auto from) { return std::all_of(from, from + guard, [&](auto v) { return v == untouched; }); };
        expect(clean(all.begin()) && clean(all.end() - guard), name_ + ": nothing is written outside the tensor");
        std::vector<std::int32_t> planar(count_);
        each([&](std::size_t there, std::size_t here) { planar[here] = all[guard + there]; });
        return planar;
    }

    FxTensor view;

private:
    static constexpr std::ptrdiff_t guard = 1024;
    static constexpr int pattern = 0x5A;
    [[nodiscard]] std::size_t bytes() const { return (count_ + 2U * guard) * 4U; }
    template <class F>
    void each(F&& f) const {
        const auto channels = static_cast<std::size_t>(view.channels);
        const auto plane = count_ / channels;
        for (std::size_t i = 0; i < count_; ++i) f(view.interleaved ? i % plane * channels + i / plane : i, i);
    }
    std::string name_;
    std::size_t count_;
    void* memory_{nullptr};
};

struct Gpu final {
    std::unique_ptr<FxExecutor> executor;
    std::uint32_t* failed{nullptr};

    Gpu() {
        auto made = FxExecutor::create(nullptr);
        if (!made) {
            std::cerr << made.error().describe() << '\n';
            std::exit(1);
        }
        executor = std::move(made.value());
        must(cudaMallocHost(&failed, sizeof(*failed)));
    }

    // Whether the stage kept to the profile's range.
    bool succeeded() {
        expect(static_cast<bool>(executor->report_failure(failed)) && static_cast<bool>(executor->clear_failure()), "failure word");
        must(cudaDeviceSynchronize());
        return *failed == 0U;
    }
};

using Names = std::vector<std::size_t>;

// Runs [inputs -> outputs], stopping at the tensor `middle` if there is one, or once for every output.
std::optional<std::vector<det::Tensor>> run(Gpu& gpu, std::size_t id, const det::Program& program,
                                            const std::vector<det::Tensor>& inputs, const std::vector<det::Tensor>& shapes,
                                            bool interleaved, std::optional<std::pair<std::size_t, det::Tensor>> middle,
                                            bool one_by_one, bool packed) {
    std::vector<std::unique_ptr<DeviceTensor>> tensors;
    const auto make = [&](std::size_t tensor, const det::Tensor& shape, FxTensor::Type type = FxTensor::Type::int32) {
        tensors.push_back(std::make_unique<DeviceTensor>(program.tensor_names[tensor], shape.channels,
            nvcr::cuda::Extent{shape.height, shape.width},
            interleaved && type == FxTensor::Type::int32 && FxTensor::can_interleave(shape.channels), type));
        return tensors.back()->view;
    };
    std::vector<FxTensor> in, out;
    for (std::size_t slot = 0; slot < inputs.size(); ++slot) {
        in.push_back(make(program.inputs[slot], inputs[slot]));
        tensors.back()->write(inputs[slot].values);
    }
    const auto first_output = tensors.size();
    for (std::size_t slot = 0; slot < shapes.size(); ++slot) out.push_back(make(program.outputs[slot], shapes[slot]));
    const auto step = [&](const std::vector<FxTensor>& from, const std::vector<FxTensor>& to) {
        auto ran = gpu.executor->run(id, from, to);
        expect(static_cast<bool>(ran), program.name + ": runs" + (ran ? "" : " (" + ran.error().describe() + ")"));
    };
    if (middle) {
        const auto type = gpu.executor->type(id, program.tensor_names[middle->first]);
        const auto stop = make(middle->first, middle->second, packed ? type : FxTensor::Type::int32);
        step(in, {stop});
        in.push_back(stop);
    }
    if (one_by_one) {
        for (const auto& output : out) step(in, {output});
    } else {
        step(in, out);
    }
    if (!gpu.succeeded()) return std::nullopt;
    std::vector<det::Tensor> results;
    for (std::size_t slot = 0; slot < shapes.size(); ++slot) {
        auto result = shapes[slot];
        result.values = tensors[first_output + slot]->read();
        results.push_back(std::move(result));
    }
    if (packed) static_cast<void>(tensors.back()->read());  // for its guards
    return results;
}

// The GPU against the reference: as the codecs lay tensors out, interleaved, and in two parts.
void compare(Gpu& gpu, const det::Program& program, const std::vector<det::Tensor>& inputs, const std::string& what,
             det::Kernels kernels = det::Kernels::reference) {
    auto id = gpu.executor->load(program);
    expect(static_cast<bool>(id), what + ": loads" + (id ? "" : " (" + id.error().describe() + ")"));
    if (!id) return;
    const auto reference = det::run(program, inputs, kernels);
    // A failing stage still needs output sizes: those of the same program without its failure.
    std::vector<det::Tensor> shapes;
    if (reference) shapes = reference.value();
    else shapes.assign(program.outputs.size(), {program.tensor_channels[program.outputs[0]], inputs[0].height, inputs[0].width, {}});

    struct Way final {
        const char* name;
        bool interleaved;
        std::optional<std::pair<std::size_t, det::Tensor>> middle;
        bool one_by_one{false};
        bool packed{false};  // the tensor in the middle, as the kernels pack it
    };
    std::vector<Way> ways{{"planar", false, {}}, {"interleaved", true, {}}};
    if (program.outputs.size() > 1U) ways.push_back({"output by output", true, {}, true});
    if (reference && program.nodes.size() > 2U) {
        // The product in the middle of the program, with the size of an output it shares, if any.
        auto half = program;
        const auto stop = std::find_if(program.nodes.begin() + static_cast<std::ptrdiff_t>(program.nodes.size() / 2U),
                                       program.nodes.end(), [&](const auto& node) {
            return (node.op == det::Op::gemm || program.type(node.output) != det::Type::int32) &&
                std::find(program.outputs.begin(), program.outputs.end(), node.output) == program.outputs.end();
        });
        if (stop != program.nodes.end()) {
            half.outputs = {stop->output};
            auto value = det::run(half, inputs, kernels);
            if (value) ways.push_back({"in two parts", true, std::pair{stop->output, std::move(value.value()[0])}});
            if (value && program.type(stop->output) != det::Type::int32 && FxTensor::can_interleave(program.tensor_channels[stop->output])) {
                ways.push_back({"in two parts, packed", true, ways.back().middle, false, true});
            }
        }
    }
    for (const auto& way : ways) {
        const auto got = run(gpu, id.value(), program, inputs, shapes, way.interleaved, way.middle, way.one_by_one, way.packed);
        expect(got.has_value() == reference.has_value(), what + ", " + way.name + ": agrees with the reference on failure (" +
                                                             (reference ? "should succeed)" : "should fail)"));
        if (!got || !reference) continue;
        for (std::size_t slot = 0; slot < got->size(); ++slot) {
            expect((*got)[slot].values == reference.value()[slot].values,
                   what + ", " + way.name + ": " + program.tensor_names[program.outputs[slot]] + " is bit-identical");
        }
    }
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
    // The last layer of a network, whose numbers now and then leave the range. `row` chooses one of its sets of factors.
    std::size_t last8(std::size_t x, int out, det::Type type = det::Type::byte, int sets = 1, std::size_t row = 0, bool own_weights = false) {
        const int in = program.tensor_channels[x];
        auto& node = add(det::Op::gemm8, sets == 1 ? std::vector{x} : std::vector{x, row}, out, type);
        node.gemm8.in_channels = in;
        node.gemm8.out_channels = out;
        std::uniform_int_distribution<int> weight(-127, 127);
        for (int k = 0; k < (own_weights ? sets : 1) * out * in; ++k) node.gemm8.weights.push_back(static_cast<std::int8_t>(weight(rng_)));
        const double usual = 73.0 * (program.type(x) == det::Type::wide ? 1170.0 : 73.0) * std::sqrt(in);  // of a sum
        const double reach = type == det::Type::byte ? 1 : 1 << 30;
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
void input_shifts(Gpu& gpu, std::mt19937& rng) {
    for (const int shift : {0, 14, 15, 16, 23, 30}) {
        Builder b(rng);
        const auto y = b.gemm({b.input(48, 7, 9, std::int64_t{1} << 30)}, 64, 1, false);
        b.program.outputs = {b.gemm({b.depthwise(b.gemm({y}, 64, 1, false))}, 64, 1, false), y};
        for (auto& node : b.program.nodes) node.gemm.input_shift = shift;
        compare(gpu, b.program, b.inputs, "input shift " + std::to_string(shift));
    }
}

// Sums that could leave 32 bits are refused when the program is loaded, never computed wrongly.
void refusals(Gpu& gpu, std::mt19937& rng) {
    Builder b(rng);
    b.program.outputs = {b.gemm({b.input(1152, 4, 4, 1 << 20)}, 64, 1, false)};
    for (auto& w : b.program.nodes.back().gemm.weights) w = 32639;
    expect(!gpu.executor->load(b.program), "a product that needs more than 32 bits is refused");
    for (auto& w : b.program.nodes.back().gemm.weights) w = 1000;
    b.program.nodes.back().gemm.weights.pop_back();
    expect(!gpu.executor->load(b.program), "a product with a missing weight is refused");
}

// The two limits, from both sides: |r| < 2^29 - 1 for a row, |y| <= 2^30 for a stored value.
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

// Integers that the caller keeps as bytes, in and out, and one that does not fit.
void bytes(Gpu& gpu) {
    det::Program program;
    program.name = "bytes";
    program.tensor_names = {"x", "y"};
    program.tensor_channels = {33, 33};
    program.inputs = {0};
    program.outputs = {1};
    det::Node node;
    node.op = det::Op::affine;
    node.inputs = {0};
    node.output = 1;
    node.alpha = 1;
    node.beta = 1;
    program.nodes.push_back(node);
    auto id = gpu.executor->load(program);
    expect(static_cast<bool>(id), "the program of bytes loads");
    if (!id) return;
    constexpr int height = 5, width = 7, count = 33 * height * width;
    std::vector<unsigned char> values(count);
    for (std::size_t i = 0; i < values.size(); ++i) values[i] = static_cast<unsigned char>(i * 37U);
    void *in = nullptr, *out = nullptr;
    must(cudaMalloc(&in, count));
    must(cudaMalloc(&out, count));
    for (const bool with_sign : {false, true}) {
        const auto type = with_sign ? FxTensor::Type::int8 : FxTensor::Type::uint8;
        for (const bool fits : {true, false}) {
            for (auto& v : values) v = !fits ? v : with_sign && v == 127 ? 126 : !with_sign && v == 255 ? 254 : v;
            values[0] = fits ? 1 : with_sign ? 127 : 255;  // plus one
            must(cudaMemcpy(in, values.data(), count, cudaMemcpyHostToDevice));
            const FxTensor x{"x", 33, {height, width}, in, false, type}, y{"y", 33, {height, width}, out, false, type};
            expect(static_cast<bool>(gpu.executor->run(id.value(), std::array{x}, std::array{y})), "bytes run");
            expect(gpu.succeeded() == fits, "a result that does not fit into a byte fails");
            std::vector<unsigned char> got(count);
            must(cudaMemcpy(got.data(), out, count, cudaMemcpyDeviceToHost));
            for (std::size_t i = 0; fits && i < got.size(); ++i) {
                expect(got[i] == static_cast<unsigned char>(values[i] + 1U), "bytes keep their values");
            }
        }
    }
    must(cudaFree(in));
    must(cudaFree(out));
}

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

        auto id = gpu.executor->load(b.program);
        const auto reference = det::run(b.program, b.inputs);
        expect(id && reference, what + ": loads and runs");
        if (!id || !reference) continue;
        std::vector<std::unique_ptr<DeviceTensor>> tensors;
        std::vector<FxTensor> inputs;
        for (std::size_t k = 0; k < 3U; ++k) {
            tensors.push_back(std::make_unique<DeviceTensor>("x", b.inputs[k].channels, nvcr::cuda::Extent{height, width}, true));
            tensors.back()->write(b.inputs[k].values);
            inputs.push_back(tensors.back()->view);
            inputs.back().name = b.program.tensor_names[b.program.inputs[k]];
        }
        const auto& expected = reference.value()[0].values;
        std::vector<unsigned char> got(expected.size() + 64U, 7);
        void* out = nullptr;
        must(cudaMalloc(&out, got.size()));
        must(cudaMemcpy(out, got.data(), got.size(), cudaMemcpyHostToDevice));
        const FxTensor y{b.program.tensor_names[b.program.outputs[0]], static_cast<int>(3U * starts.size()),
                         {height * factor, width * factor}, out, false, FxTensor::Type::uint8};
        expect(static_cast<bool>(gpu.executor->run(id.value(), inputs, std::array{y})) && gpu.succeeded(), what + ": run as bytes");
        must(cudaMemcpy(got.data(), out, got.size(), cudaMemcpyDeviceToHost));
        must(cudaFree(out));
        expect(std::equal(expected.begin(), expected.end(), got.begin(), [](std::int32_t want, unsigned char v) { return want == v; }),
               what + ": the bytes are bit-identical");
        expect(std::all_of(got.end() - 64, got.end(), [](unsigned char v) { return v == 7; }), what + ": nothing is written behind them");
    }
}

// Bytes from pictures of two sizes, put together with bytes from numbers. The caller has the pictures as numbers or bytes.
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

        auto id = gpu.executor->load(b.program);
        const auto reference = det::run(b.program, b.inputs);
        expect(id && reference, what + ": loads and runs");
        if (!id || !reference) continue;
        std::array<void*, 2> memory{};
        std::vector<FxTensor> inputs;
        for (std::size_t k = 0; k < 2U; ++k) {
            const auto& x = b.inputs[k];
            const std::vector<unsigned char> values(x.values.begin(), x.values.end());
            must(cudaMalloc(&memory[k], values.size()));
            must(cudaMemcpy(memory[k], values.data(), values.size(), cudaMemcpyHostToDevice));
            inputs.push_back({b.program.tensor_names[b.program.inputs[k]], x.channels, {x.height, x.width}, memory[k], false, FxTensor::Type::uint8});
        }
        DeviceTensor given(b.program.tensor_names[b.program.inputs[2]], 64, {height, width}, true);
        given.write(b.inputs[2].values);
        inputs.push_back(given.view);
        DeviceTensor out(b.program.tensor_names[b.program.outputs[0]], 64, {height, width}, true);
        expect(static_cast<bool>(gpu.executor->run(id.value(), inputs, std::array{out.view})) && gpu.succeeded(), what + ": run from bytes");
        expect(out.read() == reference.value()[0].values, what + ": from bytes, bit-identical");
        for (auto* pointer : memory) must(cudaFree(pointer));
    }
    Builder b(rng);
    const auto x = b.picture(1, 8, 8);
    b.program.outputs = {b.pixels({b.from_pixels(x, 8)}, 8, {0})};
    b.inputs[0].values[9] = 256;
    compare(gpu, b.program, b.inputs, "a pixel that is not a byte");
    b.inputs[0].values[9] = -1;
    compare(gpu, b.program, b.inputs, "a negative pixel");
}

// Numbers that the caller has as binary16, in and out.
void halves(Gpu& gpu) {
    det::Program program;
    program.name = "halves";
    program.fa = 3;
    program.tensor_names = {"x", "y"};
    program.tensor_channels = {33, 33};
    program.inputs = {0};
    program.outputs = {1};
    det::Node node;
    node.op = det::Op::affine;
    node.inputs = {0};
    node.output = 1;
    node.alpha = 3;
    program.nodes.push_back(node);
    auto id = gpu.executor->load(program);
    expect(static_cast<bool>(id), "the program of halves loads");
    if (!id) return;
    constexpr int height = 3, width = 5, count = 33 * height * width;
    // m / 16 for m from 32 to 63 is a half with the exponent 1 and the five bits of m - 32 on top of its fraction.
    std::vector<std::uint16_t> values(count), got(count);
    for (std::size_t i = 0; i < values.size(); ++i) values[i] = static_cast<std::uint16_t>(0x4000 + i % 32 * 32 + i % 2 * 0x8000);
    void *in = nullptr, *out = nullptr;
    must(cudaMalloc(&in, 2 * count));
    must(cudaMalloc(&out, 2 * count));
    must(cudaMemcpy(in, values.data(), 2 * count, cudaMemcpyHostToDevice));
    const FxTensor x{"x", 33, {height, width}, in, false, FxTensor::Type::half}, y{"y", 33, {height, width}, out, false, FxTensor::Type::half};
    expect(static_cast<bool>(gpu.executor->run(id.value(), std::array{x}, std::array{y})) && gpu.succeeded(), "halves run");
    must(cudaMemcpy(got.data(), out, 2 * count, cudaMemcpyDeviceToHost));
    for (std::size_t i = 0; i < got.size(); ++i) {
        // Eighths, of which halves go to the even number, times 3.
        const double sixteenths = (static_cast<double>(i % 32) + 32) * (i % 2 == 0 ? 1 : -1), expected = std::nearbyint(sixteenths / 2) * 3 / 8;
        const int exponent = (got[i] >> 10) & 31;
        const double value = std::ldexp((got[i] & 1023) + 1024, exponent - 25) * (got[i] >> 15 != 0 ? -1 : 1);
        expect(value == expected, "halves keep their values");
    }
    must(cudaFree(in));
    must(cudaFree(out));
}

// The operations of nvcr.fx.v2.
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
                if (to == Type::int32) b.program.outputs.push_back(b.gemm({y}, 64, 1, true));
                compare(gpu, b.program, b.inputs, "sets of a last layer from " + std::to_string(in) + " to " + std::to_string(out));
            }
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
    pictures(gpu, rng);
    from_pictures(gpu, rng);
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

}  // namespace

int main(int argc, char** argv) {
    int major = 0;
    must(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0));
    if (!FxExecutor::runs_on(major)) {
        std::cout << "this GPU cannot run the nvcr.fx.v1 kernels; skipping\n";
        return 0;
    }
    std::vector<std::pair<int, int>> sizes;
    for (int a = 2; a < argc; ++a) {
        int width = 0, height = 0;
        if (std::sscanf(argv[a], "%dx%d", &width, &height) != 2) return 2;
        sizes.emplace_back(width, height);
    }
    if (sizes.empty()) sizes = {{240, 240}, {176, 144}};
    Gpu gpu;
    if (argc > 1) {
        stages(gpu, argv[1], sizes);
    } else {
        std::mt19937 rng(20261224);
        products(gpu, rng);
        input_shifts(gpu, rng);
        refusals(gpu, rng);
        limits(gpu, rng);
        bytes(gpu);
        halves(gpu);
        everything_else(gpu, rng);
        blocks(gpu, rng);
        on_bytes(gpu, rng);
    }
    if (failures == 0) std::cout << "exact CUDA tests passed\n";
    return failures == 0 ? 0 : 1;
}
