// nvcr.fx.v1 on CUDA: the GPU programs must compute exactly the CPU reference's integers and fail on exactly the same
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
    DeviceTensor(const std::string& name, int channels, nvcr::cuda::Extent extent, bool interleaved)
        : name_(name), count_(static_cast<std::size_t>(channels * extent.height * extent.width)) {
        must(cudaMalloc(&memory_, bytes()));
        must(cudaMemset(memory_, pattern, bytes()));
        view = {name_, channels, extent, static_cast<std::int32_t*>(memory_) + guard, interleaved, FxTensor::Type::int32};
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
                                            bool one_by_one) {
    std::vector<std::unique_ptr<DeviceTensor>> tensors;
    const auto make = [&](std::size_t tensor, const det::Tensor& shape) {
        tensors.push_back(std::make_unique<DeviceTensor>(program.tensor_names[tensor], shape.channels,
            nvcr::cuda::Extent{shape.height, shape.width}, interleaved && FxTensor::can_interleave(shape.channels)));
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
        const auto stop = make(middle->first, middle->second);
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
    };
    std::vector<Way> ways{{"planar", false, {}}, {"interleaved", true, {}}};
    if (program.outputs.size() > 1U) ways.push_back({"output by output", true, {}, true});
    if (reference && program.nodes.size() > 2U) {
        // The product in the middle of the program, with the size of an output it shares, if any.
        auto half = program;
        const auto stop = std::find_if(program.nodes.begin() + static_cast<std::ptrdiff_t>(program.nodes.size() / 2U),
                                       program.nodes.end(), [&](const auto& node) {
            return node.op == det::Op::gemm && std::find(program.outputs.begin(), program.outputs.end(), node.output) == program.outputs.end();
        });
        if (stop != program.nodes.end()) {
            half.outputs = {stop->output};
            auto value = det::run(half, inputs, kernels);
            if (value) ways.push_back({"in two parts", true, std::pair{stop->output, std::move(value.value()[0])}});
        }
    }
    for (const auto& way : ways) {
        const auto got = run(gpu, id.value(), program, inputs, shapes, way.interleaved, way.middle, way.one_by_one);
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

    std::size_t tensor(int channels) {
        program.tensor_names.push_back("t" + std::to_string(program.tensor_names.size()));
        program.tensor_channels.push_back(channels);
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
    det::Node& add(det::Op op, std::vector<std::size_t> from, int channels) {
        det::Node node;
        node.op = op;
        node.inputs = std::move(from);
        node.output = tensor(channels);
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
        compare(gpu, b.program, b.inputs, "product " + std::to_string(c.in) + " to " + std::to_string(c.out));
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
        everything_else(gpu, rng);
        blocks(gpu, rng);
    }
    if (failures == 0) std::cout << "nvcr.fx.v1 CUDA tests passed\n";
    return failures == 0 ? 0 : 1;
}
