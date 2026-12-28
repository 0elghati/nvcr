// nvcr.fx.v1 and nvcr.fx.v2 on Vulkan: both kinds of shaders must compute exactly the CPU reference's integers and fail on
// exactly the same inputs, however a program is split, and never write outside their tensors. A result that the quick
// shaders got wrong must be noticed and repaired.
//
// usage: nvcr_fx_vulkan_tests [--device N] [--plain|--quick] [PROGRAM_DIR [WIDTHxHEIGHT...]]
//   PROGRAM_DIR: a codec's fx programs; every stage then runs on seeded inputs at the given picture sizes.

#include "fx_cases.hpp"
#include "provider/vulkan/fx_executor.hpp"
#include "provider/vulkan/self_test.hpp"
#include "provider/vulkan/session.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace {

namespace det = nvcr::deterministic::fx;
namespace cases = nvcr::test::fx;
namespace vulkan = nvcr::vulkan;
using cases::expect;
using vulkan::FxTensor;
using vulkan::HostType;

template <class T>
T must(nvcr::Result<T> result, const std::string& what) {
    if (result) return std::move(result.value());
    std::cerr << what << ": " << result.error().describe() << '\n';
    std::exit(1);
}

struct Gpu final {
    std::shared_ptr<vulkan::Device> device;
    std::unique_ptr<vulkan::FxExecutor> executor;
    std::unique_ptr<vulkan::Run> run;
    std::vector<bool> ways;  // quick shaders or not
    int unsure{0};           // runs whose list was full
};

std::size_t size_of(HostType type) { return type == HostType::int32 ? 4U : type == HostType::half ? 2U : 1U; }

// A tensor in the host's memory between two guards that nobody may touch.
class HostTensor final {
public:
    HostTensor(Gpu& gpu, std::string name, const det::Tensor& shape, bool output, HostType type) : count_(static_cast<std::size_t>(shape.channels) * shape.plane()) {
        view.name = std::move(name);
        view.channels = shape.channels;
        view.height = shape.height;
        view.width = shape.width;
        view.output = output;
        view.host = true;
        view.type = type;
        view.offset = guard;
        view.memory = must(gpu.device->allocate(count_ * size_of(type) + 2U * guard, true), "memory");
        std::memset(view.memory->data(), pattern, view.memory->size());
    }
    void write(const std::vector<std::int32_t>& values) {
        auto* to = view.memory->data() + guard;
        for (std::size_t i = 0; i < count_; ++i) {
            if (view.type == HostType::int32) std::memcpy(to + 4U * i, &values[i], 4);
            else to[i] = static_cast<std::byte>(values[i]);
        }
        expect(static_cast<bool>(view.memory->flush()), "flush");
    }
    std::vector<std::int32_t> read() {
        expect(static_cast<bool>(view.memory->invalidate()), "invalidate");
        const auto* all = view.memory->data();
        const auto clean = [&](const std::byte* from, const std::byte* to) { return std::all_of(from, to, [](std::byte b) { return b == std::byte{pattern}; }); };
        expect(clean(all, all + guard) && clean(all + guard + count_ * size_of(view.type), all + view.memory->size()),
               view.name + ": nothing is written outside the tensor");
        std::vector<std::int32_t> values(count_);
        for (std::size_t i = 0; i < count_; ++i) {
            if (view.type == HostType::int32) std::memcpy(&values[i], all + guard + 4U * i, 4);
            else if (view.type == HostType::int8) values[i] = std::to_integer<std::int8_t>(all[guard + i]);
            else values[i] = std::to_integer<std::uint8_t>(all[guard + i]);
        }
        return values;
    }
    FxTensor view;

private:
    static constexpr std::size_t guard = 516;
    static constexpr int pattern = 0x5A;
    std::size_t count_;
};

// Runs one part of a program. False: a value left the profile's range.
std::optional<bool> run(Gpu& gpu, std::size_t id, const std::vector<FxTensor>& tensors, bool quick, const std::string& what) {
    for (const bool way : quick ? std::vector<bool>{true, false} : std::vector<bool>{false}) {
        const auto started = gpu.executor->start(id, tensors, way, *gpu.run);
        if (!started && started.error().code() == nvcr::ErrorCode::malformed_bitstream) return false;
        expect(static_cast<bool>(started), what + ": runs" + (started ? "" : " (" + started.error().describe() + ")"));
        if (!started) return std::nullopt;
        const auto waited = gpu.run->wait();
        expect(static_cast<bool>(waited), what + ": ends");
        const auto report = must(gpu.run->report(), "report");
        expect((report & vulkan::check_failed) == 0U, what + ": passes its checks");
        if ((report & vulkan::list_full) != 0U && way) {
            ++gpu.unsure;
            continue;
        }
        return (report & vulkan::out_of_range) == 0U;
    }
    return std::nullopt;
}

HostType small(const std::vector<std::int32_t>& values) {
    const auto [least, most] = std::minmax_element(values.begin(), values.end());
    return *least >= 0 && *most <= 255 ? HostType::uint8 : *least >= -128 && *most <= 127 ? HostType::int8 : HostType::int32;
}

// The GPU against the reference: whole numbers and bytes in the host's memory, output by output, and in two parts with a
// tensor in the device's memory between them.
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

    std::optional<std::pair<std::size_t, det::Tensor>> middle;
    if (reference && program.nodes.size() > 2U) {
        auto half = program;
        const auto stop = std::find_if(program.nodes.begin() + static_cast<std::ptrdiff_t>(program.nodes.size() / 2U), program.nodes.end(), [&](const auto& node) {
            return std::find(program.outputs.begin(), program.outputs.end(), node.output) == program.outputs.end();
        });
        if (stop != program.nodes.end()) {
            half.outputs = {stop->output};
            auto value = det::run(half, inputs, kernels);
            if (value) middle = {stop->output, std::move(value.value()[0])};
        }
    }
    struct Way final {
        const char* name;
        bool bytes, one_by_one, in_two;
    };
    std::vector<Way> ways{{"whole", false, false, false}, {"as bytes", true, false, false}};
    if (program.outputs.size() > 1U) ways.push_back({"output by output", false, true, false});
    if (middle) ways.push_back({"in two parts", false, false, true});
    for (const bool quick : gpu.ways) {
        for (const auto& way : ways) {
            const auto name = what + ", " + way.name + (quick ? ", quick" : ", plain");
            std::vector<std::unique_ptr<HostTensor>> out;
            std::vector<FxTensor> given;
            for (std::size_t slot = 0; slot < inputs.size(); ++slot) {
                const bool index = inputs[slot].values.size() == 1U;
                HostTensor x(gpu, program.tensor_names[program.inputs[slot]], inputs[slot], false, way.bytes && !index ? small(inputs[slot].values) : HostType::int32);
                x.write(inputs[slot].values);
                given.push_back(x.view);
            }
            for (std::size_t slot = 0; slot < shapes.size(); ++slot) {
                out.push_back(std::make_unique<HostTensor>(gpu, program.tensor_names[program.outputs[slot]], shapes[slot], true,
                                                           way.bytes && reference ? small(shapes[slot].values) : HostType::int32));
            }
            bool succeeded = true;
            const auto step = [&](std::vector<FxTensor> tensors) {
                const auto ran = run(gpu, id.value(), tensors, quick, name);
                succeeded = ran && *ran && succeeded;
            };
            if (way.in_two) {
                const auto& shape = middle->second;
                FxTensor stop;
                stop.name = program.tensor_names[middle->first];
                stop.channels = shape.channels;
                stop.height = shape.height;
                stop.width = shape.width;
                stop.output = true;
                stop.form = gpu.executor->form(id.value(), stop.name);
                stop.memory = must(gpu.device->allocate(vulkan::held_bytes(stop.form, stop.channels, stop.height, stop.width), false), "memory");
                auto first = given;
                first.push_back(stop);
                step(std::move(first));
                stop.output = false;
                given.push_back(stop);
            }
            auto all = given;
            for (const auto& y : out) {
                all.push_back(y->view);
                if (!way.one_by_one) continue;
                step(all);
                all = given;
            }
            if (!way.one_by_one) step(std::move(all));
            expect(succeeded == static_cast<bool>(reference), name + ": agrees with the reference on failure (" + (reference ? "should succeed)" : "should fail)"));
            for (std::size_t slot = 0; slot < out.size(); ++slot) {
                const auto got = out[slot]->read();
                if (succeeded && reference) expect(got == shapes[slot].values, name + ": " + out[slot]->view.name + " is bit-identical");
            }
        }
    }
}

// `compare` does these too, wherever all values are bytes.
void as_bytes(Gpu&, const det::Program&, const std::vector<det::Tensor>&, const std::string&) {}
void from_bytes(Gpu&, const det::Program&, const std::vector<det::Tensor>&, const std::string&) {}

// A bit of the weights that changes on its way to the device: the quick shaders must notice that sums are wrong.
void check_damage(Gpu& gpu, const cases::Builder& b, void (*change)(std::span<std::byte>)) {
    HostTensor in(gpu, b.program.tensor_names[b.program.inputs[0]], b.inputs[0], false, HostType::int32);
    in.write(b.inputs[0].values);
    HostTensor out(gpu, b.program.tensor_names[b.program.outputs[0]], {64, 9, 13, {}}, true, HostType::int32);
    const std::vector<FxTensor> tensors{in.view, out.view};
    for (const bool damaged : {false, true}) {
        const auto id = must(gpu.executor->load(b.program, damaged ? change : nullptr), "weights");
        const auto started = gpu.executor->start(id, tensors, true, *gpu.run);
        expect(started && gpu.run->wait(), "damaged weights run");
        const auto report = must(gpu.run->report(), "report");
        expect(((report & vulkan::check_failed) != 0U) == damaged, damaged ? "a wrong sum is noticed" : "right sums pass the check");
    }
}

void damage(Gpu& gpu, std::mt19937& rng) {
    constexpr auto change = +[](std::span<std::byte> constants) { constants[1000] ^= std::byte{4}; };
    for (const auto& [group, curved] : {std::pair{4, true}, {2, true}, {1, true}, {1, false}}) {
        cases::Builder b(rng);
        const auto x = b.input(64, 9, 13, 127);
        b.program.tensor_types[x] = det::Type::byte;
        b.program.outputs = {b.gemm8({x}, 64 * group, group, curved)};
        check_damage(gpu, b, change);
    }
    for (const auto to : {det::Type::byte, det::Type::int32}) {
        cases::Builder b(rng);
        const auto x = b.input(64, 9, 13, 2000);
        b.program.tensor_types[x] = det::Type::wide;
        b.program.outputs = {b.last8(x, 64, to)};
        check_damage(gpu, b, change);
    }
}

// A session computes again what its checks call wrong, and everything after it, before anybody sees a number.
void repairs(std::int32_t index, const std::filesystem::path& directory) {
    namespace api = nvcr::provider::experimental;
    const std::string component = "p_prior";  // both codecs have it, with quick layers
    const auto program = must(det::load_program(directory, component), component);
    std::mt19937 rng(11);
    const auto inputs = nvcr::test::fx::stage_inputs(program, 176, 144, rng);
    const auto expected = must(det::run(program, inputs, det::Kernels::tiled), component);
    // It runs in two parts, with a tensor in the device's memory between them.
    const auto stop = std::find_if(program.nodes.begin() + static_cast<std::ptrdiff_t>(program.nodes.size() / 2U), program.nodes.end(), [&](const auto& node) {
        return node.op == det::Op::gemm8 && std::find(program.outputs.begin(), program.outputs.end(), node.output) == program.outputs.end();
    });
    if (stop == program.nodes.end()) return expect(false, component + " can be split");
    auto half = program;
    half.outputs = {stop->output};
    const auto middle = must(det::run(half, inputs, det::Kernels::tiled), component)[0];

    auto session = must(vulkan::Session::create(index), "a session");
    session->open_bundle(directory, {{component + ".fxprog.json", ""}});
    api::ExecutableStageDescriptor descriptor;
    descriptor.stage_id = descriptor.artifact.component_id = component;
    const auto stage = must(session->load_stage(std::move(descriptor)), component);
    std::vector<api::BufferHandle> kept;
    const auto view = [&](std::size_t tensor, const det::Tensor& shape, api::TensorAccess access, api::MemoryDomain domain) {
        const auto bytes = static_cast<std::size_t>(shape.channels) * shape.plane() * 4U;
        kept.push_back(must(session->allocate(bytes, domain), "memory"));
        return api::TensorView{program.tensor_names[tensor], api::TensorDataType::int32, {1, shape.channels, shape.height, shape.width}, access, {kept.back(), 0, bytes}};
    };
    std::vector<api::TensorView> given;
    for (std::size_t k = 0; k < inputs.size(); ++k) {
        given.push_back(view(program.inputs[k], inputs[k], api::TensorAccess::read, api::MemoryDomain::host));
        std::memcpy(kept.back()->host_bytes().data(), inputs[k].values.data(), inputs[k].values.size() * 4U);
    }
    // After three failed checks the session stays with the other shaders, which have nothing to repair.
    int failed = 0, repeated = 0;
    for (const auto report : {0U, vulkan::list_full, vulkan::check_failed, 0U, vulkan::check_failed, vulkan::check_failed, vulkan::check_failed, 0U}) {
        const bool quick = session->device().quick() && failed < 3;
        const auto what = "a report of " + std::to_string(report) + " after " + std::to_string(failed) + " failed checks";
        auto first = given, second = given;
        first.push_back(view(stop->output, middle, api::TensorAccess::write, api::MemoryDomain::provider_device));
        second.push_back(first.back());
        second.back().access = api::TensorAccess::read;
        std::vector<api::BufferHandle> out;
        for (std::size_t k = 0; k < expected.size(); ++k) {
            second.push_back(view(program.outputs[k], expected[k], api::TensorAccess::write, api::MemoryDomain::host));
            out.push_back(kept.back());
        }
        session->pretend(report);
        const auto one = must(session->submit(stage, first, {}), what);
        const auto two = must(session->submit(stage, second, std::array{api::ExecutionDependency{one}}), what);
        expect(static_cast<bool>(two->wait()) && static_cast<bool>(one->wait()), what + ": ends well");
        for (std::size_t k = 0; k < out.size(); ++k) {
            expect(std::memcmp(out[k]->host_bytes().data(), expected[k].values.data(), expected[k].values.size() * 4U) == 0, what + ": bit-identical");
        }
        if (quick && report != 0U) ++repeated;
        if (quick && report == vulkan::check_failed) ++failed;
        expect(session->repeated() == repeated, what + ": " + std::to_string(session->repeated()) + " repeats, not " + std::to_string(repeated));
    }
    // A number that left the profile's range is the stream's fault. Nothing repeats that.
    auto all = given;
    for (std::size_t k = 0; k < expected.size(); ++k) all.push_back(view(program.outputs[k], expected[k], api::TensorAccess::write, api::MemoryDomain::host));
    session->pretend(vulkan::out_of_range);
    const auto refused = must(session->submit(stage, all, {}), component)->wait();
    expect(!refused && refused.error().code() == nvcr::ErrorCode::malformed_bitstream, "a number out of range is an error");
    expect(static_cast<bool>(must(session->submit(stage, all, {}), component)->wait()), "and the session goes on after it");
    std::cout << component << ": " << session->repeated() << " repairs\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::pair<int, int>> sizes;
    std::string directory;
    std::int32_t index = 0;
    bool plain = true, quick = true;
    for (int a = 1; a < argc; ++a) {
        const std::string argument = argv[a];
        int width = 0, height = 0;
        if (argument == "--device" && a + 1 < argc) index = std::atoi(argv[++a]);
        else if (argument == "--plain") quick = false;
        else if (argument == "--quick") plain = false;
        else if (std::sscanf(argv[a], "%dx%d", &width, &height) == 2) sizes.emplace_back(width, height);
        else directory = argument;
    }
    if (sizes.empty()) sizes = {{240, 240}, {176, 144}};
    Gpu gpu;
    auto device = vulkan::Device::open(index);
    if (!device) {
        // Only a computer without a fitting GPU skips; a GPU that fails is a failure.
        const auto code = device.error().code();
        const bool skip = code == nvcr::ErrorCode::dependency_unavailable || code == nvcr::ErrorCode::incompatible_target;
        std::cout << device.error().describe() << (skip ? "; skipping\n" : "\n");
        return skip ? 77 : 1;
    }
    gpu.device = std::move(device.value());
    gpu.executor = std::make_unique<vulkan::FxExecutor>(gpu.device);
    gpu.run = must(vulkan::Run::create(gpu.device), "a run");
    if (plain) gpu.ways.push_back(false);
    if (quick && gpu.device->quick()) gpu.ways.push_back(true);
    std::cout << gpu.device->name() << (gpu.device->quick() ? "" : ", without the quick shaders") << std::endl;
    for (const bool way : gpu.ways) {
        const auto passed = vulkan::self_test(gpu.device, *gpu.executor, way);
        expect(static_cast<bool>(passed), passed ? "" : std::string(passed.error().message()));
    }
    if (!directory.empty()) {
        cases::stages(gpu, directory, sizes);
        if (plain && quick) repairs(index, directory);
    } else {
        std::mt19937 rng(20261228);
        const auto part = [&](const char* name, auto&& run_it) {
            const int before = cases::failures;
            run_it();
            std::cout << name << (cases::failures == before ? ": exact" : ": WRONG") << std::endl;
        };
        if (quick && gpu.device->quick()) part("damaged weights", [&] { damage(gpu, rng); });
        part("limits", [&] { cases::limits(gpu, rng); });
        part("everything else", [&] { cases::everything_else(gpu, rng); });
        part("products", [&] { cases::products(gpu, rng); });
        part("input shifts", [&] { cases::input_shifts(gpu, rng); });
        part("bytes", [&] { cases::on_bytes(gpu, rng); });
        part("pictures", [&] { cases::pictures(gpu, rng); });
        part("from pictures", [&] { cases::from_pictures(gpu, rng); });
        part("blocks", [&] { cases::blocks(gpu, rng); });
    }
    if (gpu.unsure > 0) std::cout << gpu.unsure << " runs had more unsure results than there is room for\n";
    if (cases::failures == 0) std::cout << "exact Vulkan tests passed\n";
    return cases::failures == 0 ? 0 : 1;
}
