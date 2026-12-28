// nvcr.fx.v1 and nvcr.fx.v2 on CUDA: the GPU programs must compute exactly the CPU reference's integers and fail on exactly the same
// inputs, however a program is split, and never write outside their tensors.
//
// usage: nvcr_fx_cuda_tests [PROGRAM_DIR [WIDTHxHEIGHT...]]
//   PROGRAM_DIR: a codec's fx programs; every stage then runs on seeded inputs at the given picture sizes.

#include "deterministic/fx_program.hpp"
#include "fx_cases.hpp"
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
using nvcr::test::fx::Builder;
using nvcr::test::fx::expect;
using nvcr::test::fx::failures;
using nvcr::cuda::FxExecutor;
using nvcr::cuda::FxTensor;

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

// A picture as the bytes it is.
void as_bytes(Gpu& gpu, const det::Program& program, const std::vector<det::Tensor>& values, const std::string& what) {
    auto id = gpu.executor->load(program);
    const auto reference = det::run(program, values);
    expect(id && reference, what + ": loads and runs");
    if (!id || !reference) return;
    const int height = values[0].height, width = values[0].width;
    std::vector<std::unique_ptr<DeviceTensor>> tensors;
    std::vector<FxTensor> inputs;
    for (std::size_t k = 0; k < 3U; ++k) {
        tensors.push_back(std::make_unique<DeviceTensor>("x", values[k].channels, nvcr::cuda::Extent{height, width}, true));
        tensors.back()->write(values[k].values);
        inputs.push_back(tensors.back()->view);
        inputs.back().name = program.tensor_names[program.inputs[k]];
    }
    const auto& picture = reference.value()[0];
    const auto& expected = picture.values;
    std::vector<unsigned char> got(expected.size() + 64U, 7);
    void* out = nullptr;
    must(cudaMalloc(&out, got.size()));
    must(cudaMemcpy(out, got.data(), got.size(), cudaMemcpyHostToDevice));
    const FxTensor y{program.tensor_names[program.outputs[0]], picture.channels,
                     {picture.height, picture.width}, out, false, FxTensor::Type::uint8};
    expect(static_cast<bool>(gpu.executor->run(id.value(), inputs, std::array{y})) && gpu.succeeded(), what + ": run as bytes");
    must(cudaMemcpy(got.data(), out, got.size(), cudaMemcpyDeviceToHost));
    must(cudaFree(out));
    expect(std::equal(expected.begin(), expected.end(), got.begin(), [](std::int32_t want, unsigned char v) { return want == v; }),
           what + ": the bytes are bit-identical");
    expect(std::all_of(got.end() - 64, got.end(), [](unsigned char v) { return v == 7; }), what + ": nothing is written behind them");
}

// Bytes from pictures that the caller has as bytes.
void from_bytes(Gpu& gpu, const det::Program& program, const std::vector<det::Tensor>& values, const std::string& what) {
    auto id = gpu.executor->load(program);
    const auto reference = det::run(program, values);
    expect(id && reference, what + ": loads and runs");
    if (!id || !reference) return;
    const int height = values[2].height, width = values[2].width;
    std::array<void*, 2> memory{};
    std::vector<FxTensor> inputs;
    for (std::size_t k = 0; k < 2U; ++k) {
        const auto& x = values[k];
        const std::vector<unsigned char> small(x.values.begin(), x.values.end());
        must(cudaMalloc(&memory[k], small.size()));
        must(cudaMemcpy(memory[k], small.data(), small.size(), cudaMemcpyHostToDevice));
        inputs.push_back({program.tensor_names[program.inputs[k]], x.channels, {x.height, x.width}, memory[k], false, FxTensor::Type::uint8});
    }
    DeviceTensor given(program.tensor_names[program.inputs[2]], 64, {height, width}, true);
    given.write(values[2].values);
    inputs.push_back(given.view);
    DeviceTensor out(program.tensor_names[program.outputs[0]], 64, {height, width}, true);
    expect(static_cast<bool>(gpu.executor->run(id.value(), inputs, std::array{out.view})) && gpu.succeeded(), what + ": run from bytes");
    expect(out.read() == reference.value()[0].values, what + ": from bytes, bit-identical");
    for (auto* pointer : memory) must(cudaFree(pointer));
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

}  // namespace

int main(int argc, char** argv) {
    namespace cases = nvcr::test::fx;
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
        cases::stages(gpu, argv[1], sizes);
    } else {
        std::mt19937 rng(20261224);
        cases::products(gpu, rng);
        cases::input_shifts(gpu, rng);
        refusals(gpu, rng);
        cases::limits(gpu, rng);
        bytes(gpu);
        halves(gpu);
        cases::everything_else(gpu, rng);
        cases::blocks(gpu, rng);
        cases::on_bytes(gpu, rng);
        cases::pictures(gpu, rng);
        cases::from_pictures(gpu, rng);
    }
    if (failures == 0) std::cout << "exact CUDA tests passed\n";
    return failures == 0 ? 0 : 1;
}
