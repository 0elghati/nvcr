#include "fp16_executor.hpp"

#include "fp16_ops.hpp"
#include "memory.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <list>
#include <numeric>
#include <string>
#include <vector>

namespace nvcr::cuda {
namespace {

constexpr std::string_view subsystem = "cuda.fp16";
constexpr std::size_t in_caller_memory = ~std::size_t{0};
constexpr int column_multiple = 16;  // the kernels assume strides and sizes that are multiples of this
constexpr std::size_t kept_plans = 64;
// A block runs in strips of rows, so its temporary tensors stay in the GPU's cache.
// shortcut: sized for the 36 MB cache of an RTX 4070; measure before tuning it for other GPUs.
constexpr std::size_t whole_bytes = 12'000'000;
constexpr std::size_t strip_bytes = 8'500'000;

Error failure(std::string message) {
    return Error(ErrorCode::backend_error, "FP16 programs: " + std::move(message), std::string(subsystem));
}

Error unusable(std::string message) {
    return Error(ErrorCode::invalid_argument, "FP16 programs: " + std::move(message), std::string(subsystem));
}

Result<void> check(cudaError_t status, const char* what) {
    if (status == cudaSuccess) return {};
    return failure(std::string(what) + ": " + cudaGetErrorString(status));
}

Result<void> check(CUresult status, const std::string& what) {
    if (status == CUDA_SUCCESS) return {};
    const char* text = nullptr;
    cuGetErrorString(status, &text);
    return failure(what + ": " + (text != nullptr ? text : "unknown CUDA error"));
}

// Packs name the PTX version of the compiler that made them. Their kernels need only the first one for Ampere, so a
// driver that is too old for the named version, such as JetPack 6's, gets them with that one.
CUresult load_kernel(CUmodule& module, const char* code) {
    const auto status = cuModuleLoadData(&module, code);
    if (status != CUDA_ERROR_UNSUPPORTED_PTX_VERSION) return status;
    std::string text(code);
    constexpr std::string_view field = "\n.version ";
    const auto begin = text.find(field);
    if (begin == std::string::npos) return status;
    const auto number = begin + field.size();
    text.replace(number, text.find('\n', number) - number, "7.0");
    return cuModuleLoadData(&module, text.c_str());
}

int round_up(int value, int multiple) { return (value + multiple - 1) / multiple * multiple; }
int columns(const Extent& extent) { return extent.height * extent.width; }
int stride_of(const Extent& extent) { return round_up(columns(extent), column_multiple); }
std::size_t tensor_bytes(int channels, int stride) {
    return static_cast<std::size_t>(channels) * static_cast<std::size_t>(stride) * sizeof(std::uint16_t);
}

// One tensor of a running program.
struct Place final {
    char* data{nullptr};
    int stride{0};
    [[nodiscard]] char* at(int column) const { return data + static_cast<std::ptrdiff_t>(column) * 2; }
};

struct Strips final {
    int rows{0};
    int halo{0};    // rows read beyond a strip: two where one would misalign the data
    int stride{0};  // of the temporary tensors
};

Strips strips_for(int channels, const Extent& extent) {
    const auto bytes = tensor_bytes(channels, columns(extent));
    const bool aligned = extent.width % 16 == 0 || (extent.width % 8 == 0 && extent.height % 2 == 0);
    if (bytes <= whole_bytes || !aligned) return {extent.height, 0, stride_of(extent)};
    const auto count = static_cast<int>((bytes + strip_bytes - 1U) / strip_bytes);
    const int rows = round_up((extent.height + count - 1) / count, 2);
    const int halo = extent.width % 16 == 0 ? 1 : 2;
    return {rows, halo, round_up((rows + 2 * halo) * extent.width, column_multiple)};
}

// How to run part of a program for one set of sizes.
struct Plan final {
    const Fp16Program* program{nullptr};
    std::vector<GivenExtent> given;
    std::vector<std::size_t> wanted;
    std::vector<std::size_t> halves;  // integers that the caller keeps as halves

    std::vector<std::size_t> steps;
    std::vector<Extent> extents;
    std::vector<std::size_t> owner;    // the tensor whose memory holds this one: itself or a concat
    std::vector<int> first_channel;    // its place in there
    std::vector<std::size_t> offsets;  // in the workspace, or in_caller_memory
    std::vector<std::size_t> scratch;  // one per step: a block's temporary tensors
    std::vector<const Fp16Step*> next;  // per tensor: the step that is done together with the one that makes it
    std::size_t workspace_bytes{0};
};

Result<Plan> make_plan(
    const Fp16Program& program, std::vector<GivenExtent> given, std::vector<std::size_t> wanted,
    std::vector<std::size_t> halves) {
    Plan plan;
    plan.program = &program;
    std::vector<std::size_t> given_ids;
    for (const auto& item : given) given_ids.push_back(item.first);
    auto steps = needed_steps(program, given_ids, wanted);
    if (!steps) return steps.error();
    auto extents = infer_extents(program, steps.value(), given);
    if (!extents) return extents.error();
    plan.steps = std::move(steps.value());
    plan.extents = std::move(extents.value());

    const auto tensors = program.channels.size();
    std::vector<bool> external(tensors, false);
    for (const auto id : given_ids) external[id] = true;
    for (const auto id : wanted) {
        if (external[id]) return unusable(program.tensor_names[id] + " is both an input and an output");
        external[id] = true;
    }
    for (const auto index : plan.steps) {
        const auto id = program.steps[index].output;
        if (program.types[id] != Fp16Type::half && !external[id]) {
            return unusable(program.name + " needs memory of the caller for " + program.tensor_names[id]);
        }
    }
    std::vector<int> uses(tensors, 0);
    std::vector<bool> factors(tensors, false);  // one value per channel, read as they are
    for (const auto index : plan.steps) {
        const auto& step = program.steps[index];
        for (const auto id : step.inputs) ++uses[id];
        if (step.scaled || step.op == Fp16Step::Op::scale) factors[step.inputs.back()] = true;
    }
    plan.owner.resize(tensors);
    std::iota(plan.owner.begin(), plan.owner.end(), std::size_t{0});
    plan.next.assign(tensors, nullptr);
    for (const auto index : plan.steps) {
        const auto& step = program.steps[index];
        const auto kept = [&](std::size_t id) { return std::find(halves.begin(), halves.end(), id) != halves.end(); };
        const bool reads = std::any_of(step.inputs.begin(), step.inputs.end(), kept);
        if ((reads && step.op != Fp16Step::Op::real) || (kept(step.output) && step.op != Fp16Step::Op::fixed)) {
            return unusable(program.name + " needs integers, not halves");
        }
        // Rounded in place.
        if (kept(step.output) && !external[step.inputs[0]] && uses[step.inputs[0]] == 1 && step.first == 0 &&
            step.groups == std::array<int, 4>{} && columns(plan.extents[step.output]) % column_multiple == 0 &&
            program.channels[step.inputs[0]] == program.channels[step.output]) {
            plan.owner[step.inputs[0]] = step.output;
            plan.next[step.inputs[0]] = &step;
        }
        // There is nothing to convert: the numbers are used where they are.
        if (reads && !external[step.output] && columns(plan.extents[step.output]) % column_multiple == 0) {
            plan.owner[step.output] = step.inputs[0];
        }
    }
    // A picture that is only unshuffled does not need memory.
    for (const auto index : plan.steps) {
        const auto& step = program.steps[index];
        if (step.op != Fp16Step::Op::unshuffle || external[step.inputs[0]] || uses[step.inputs[0]] != 1) continue;
        const auto made = std::find_if(program.steps.begin(), program.steps.end(), [&](const Fp16Step& other) {
            return other.op == Fp16Step::Op::picture && other.output == step.inputs[0];
        });
        const auto extent = plan.extents[step.inputs[0]];
        if (made != program.steps.end() && extent.height % step.factor == 0 && extent.width % step.factor == 0) {
            plan.next[made->output] = &step;
        }
    }
    // A tensor that only feeds a concat is computed in place there.
    plan.first_channel.assign(tensors, 0);
    for (auto index = plan.steps.rbegin(); index != plan.steps.rend(); ++index) {
        const auto& step = program.steps[*index];
        if (step.op != Fp16Step::Op::concat) continue;
        int channel = plan.first_channel[step.output];
        for (const auto id : step.inputs) {
            if (!external[id] && plan.owner[id] == id && uses[id] == 1 && plan.extents[id] == plan.extents[step.output]) {
                plan.owner[id] = plan.owner[step.output];
                plan.first_channel[id] = channel;
            }
            channel += program.channels[id];
        }
    }

    std::vector<Buffer> lives(tensors, Buffer{0, plan.steps.size(), 0, nullptr});
    const auto alive = [&](std::size_t id, std::size_t position) {
        auto& life = lives[plan.owner[id]];
        life.first = std::min(life.first, position);
        life.last = std::max(life.last, position);
    };
    plan.offsets.assign(tensors, in_caller_memory);
    plan.scratch.assign(plan.steps.size(), 0);
    std::vector<Buffer> buffers;
    for (std::size_t position = 0; position < plan.steps.size(); ++position) {
        const auto& step = program.steps[plan.steps[position]];
        if (step.op == Fp16Step::Op::unshuffle && plan.next[step.inputs[0]] != nullptr) continue;
        const bool unshuffled = step.op == Fp16Step::Op::picture && plan.next[step.output] != nullptr;
        for (const auto id : step.inputs) alive(id, position);
        alive(unshuffled ? plan.next[step.output]->output : step.output, position);
        if (step.op == Fp16Step::Op::block) {
            const auto strips = strips_for(program.channels[step.output], plan.extents[step.output]);
            buffers.push_back({tensor_bytes(std::max(2 * step.inner, step.hidden), strips.stride), position, position,
                               &plan.scratch[position]});
        }
    }
    for (std::size_t id = 0; id < tensors; ++id) {
        auto& life = lives[id];
        if (plan.owner[id] != id || life.first > life.last) continue;
        if (external[id]) {
            if (program.types[id] != Fp16Type::half) continue;
            // Only sizes the kernels cannot take go through a padded copy.
            if (factors[id] || columns(plan.extents[id]) % column_multiple == 0) continue;
            if (std::find(wanted.begin(), wanted.end(), id) != wanted.end()) life.last = plan.steps.size() - 1U;
            else life.first = 0;
        }
        life.bytes = tensor_bytes(program.channels[id], stride_of(plan.extents[id]));
        life.offset = &plan.offsets[id];
        buffers.push_back(life);
    }
    plan.workspace_bytes = place(buffers);
    plan.given = std::move(given);
    plan.wanted = std::move(wanted);
    plan.halves = std::move(halves);
    return plan;
}

}  // namespace

struct Fp16Executor::Impl final {
    struct Kernel final {
        CUfunction function{nullptr};
        const Fp16Kernel* info{nullptr};
    };

    Fp16Pack pack;
    cudaStream_t stream{nullptr};
    int device{0};
    char* weights{nullptr};
    char* workspace{nullptr};
    std::size_t workspace_bytes{0};
    std::vector<CUmodule> modules;
    std::vector<Kernel> kernels;
    std::list<Plan> plans;  // most recently used first

    ~Impl() {
        if (workspace != nullptr || weights != nullptr) {
            static_cast<void>(cudaStreamSynchronize(stream));
            static_cast<void>(cudaFree(workspace));
            static_cast<void>(cudaFree(weights));
        }
        for (auto* module : modules) static_cast<void>(cuModuleUnload(module));
    }

    Result<void> load() {
        if (auto status = check(cudaGetDevice(&device), "cudaGetDevice"); !status) return status;
        // Also makes the device's context current for the driver calls below.
        if (auto status = check(cudaSetDevice(device), "cudaSetDevice"); !status) return status;
        void* pointer = nullptr;
        if (auto status = check(device_malloc(&pointer, pack.data.size()), "cannot allocate the weights"); !status) {
            return status;
        }
        weights = static_cast<char*>(pointer);
        if (auto status = check(cudaMemcpyAsync(weights, pack.data.data(), pack.data.size(),
                                                cudaMemcpyHostToDevice, stream), "cannot upload the weights");
            !status) {
            return status;
        }
        for (const auto& info : pack.kernels) {
            CUmodule module{};
            if (auto status = check(load_kernel(module, reinterpret_cast<const char*>(pack.data.data()) + info.code),
                                    "cannot load " + info.entry); !status) {
                return status;
            }
            modules.push_back(module);
            Kernel kernel{nullptr, &info};
            if (auto status = check(cuModuleGetFunction(&kernel.function, module, info.entry.c_str()), info.entry);
                !status) {
                return status;
            }
            if (auto status = check(cuFuncSetAttribute(kernel.function, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                                       info.shared_bytes), info.entry); !status) {
                return status;
            }
            kernels.push_back(kernel);
        }
        if (auto status = check(cudaStreamSynchronize(stream), "cannot upload the weights"); !status) return status;
        pack.data = {};  // everything is on the device now
        pack.file.reset();
        return {};
    }

    template <std::size_t Count>
    Result<void> launch(const Kernel& kernel, std::array<int, 3> grid, std::array<void*, Count> args) {
        // Triton kernels end with two scratch pointers that these never use.
        void* unused = nullptr;
        std::array<void*, Count + 2U> all;
        std::copy(args.begin(), args.end(), all.begin());
        all[Count] = &unused;
        all[Count + 1U] = &unused;
        return check(cuLaunchKernel(kernel.function, static_cast<unsigned>(grid[0]), static_cast<unsigned>(grid[1]),
                                    static_cast<unsigned>(grid[2]), static_cast<unsigned>(kernel.info->warps) * 32U, 1, 1,
                                    static_cast<unsigned>(kernel.info->shared_bytes), stream, all.data(), nullptr),
                     kernel.info->entry);
    }

    // out = (activation(w x + b) + residual + second) scale, as far as the layer's kernel does those.
    // The input channels from `split` on come from `next` instead.
    Result<void> convolve(const Fp16Layer& layer, int rows, int inner, int count, Place x, Place out,
                          Place residual = {}, Place second = {}, void* factors = nullptr, Place next = {},
                          int split = 0) {
        const auto& kernel = kernels[static_cast<std::size_t>(layer.kernel)];
        void* w = weights + layer.weights;
        void* b = weights + layer.bias;
        std::int64_t jump = 0;
        if (next.data == nullptr) split = inner;
        else jump = (next.data - x.data) / 2 - static_cast<std::int64_t>(split) * x.stride;
        const std::array<int, 3> grid{(rows + kernel.info->block_rows - 1) / kernel.info->block_rows,
                                      (count + kernel.info->block_columns - 1) / kernel.info->block_columns, 1};
        return launch<16>(kernel, grid, {&w, &x.data, &b, &residual.data, &second.data, &factors, &out.data, &rows,
                                         &inner, &count, &x.stride, &residual.stride, &second.stride, &out.stride,
                                         &split, &jump});
    }

    // DepthConvBlock: 1x1 + activation, depthwise, 1x1 + input; then 1x1 + activation, summed in groups,
    // 1x1 + its input. The strips are independent of each other.
    // `done` gets every strip of the result while the cache still has it.
    template <class Done>
    Result<void> block(const Fp16Step& step, int channels, Extent extent, Place x, Place out, char* scratch,
                       void* factors, Done&& done) {
        const auto strips = strips_for(channels, extent);
        const int width = extent.width;
        const Place expanded{scratch, strips.stride};
        const Place filtered{scratch + tensor_bytes(step.inner, strips.stride), strips.stride};
        const Place hidden{scratch, strips.stride};  // takes the place of both
        for (int top = 0; top < extent.height; top += strips.rows) {
            const int rows = std::min(strips.rows, extent.height - top);
            const int above = top > 0 ? strips.halo : 0;
            const int below = top + rows < extent.height ? strips.halo : 0;
            const int count = round_up(rows * width, column_multiple);
            const Place in{x.at(top * width), x.stride};
            const Place to{out.at(top * width), out.stride};
            if (auto status = convolve(step.layers[0], step.inner, channels,
                                       round_up((above + rows + below) * width, column_multiple),
                                       {x.at((top - above) * width), x.stride}, expanded); !status) {
                return status;
            }
            if (auto status = check(ops::depthwise(
                    {expanded.at(above * width), step.inner, rows, width, expanded.stride}, weights + step.layers[1].weights,
                    weights + step.layers[1].bias, {filtered.data, step.inner, rows, width, filtered.stride}, above, below,
                    stream), "depthwise"); !status) {
                return status;
            }
            if (auto status = convolve(step.layers[2], channels, step.inner, count, filtered, to, in); !status) {
                return status;
            }
            if (auto status = convolve(step.layers[3], step.hidden, channels, count, to, hidden); !status) {
                return status;
            }
            if (auto status = convolve(step.layers[4], channels, step.hidden, count, hidden, to, to, in, factors);
                !status) {
                return status;
            }
            if (auto status = done(ops::View{to.data, channels, rows, width, to.stride}); !status) return status;
        }
        return {};
    }

    Result<const Plan*> plan_for(
        const Fp16Program& program, std::vector<GivenExtent> given, std::vector<std::size_t> wanted,
        std::vector<std::size_t> halves = {}) {
        for (auto plan = plans.begin(); plan != plans.end(); ++plan) {
            if (plan->program == &program && plan->given == given && plan->wanted == wanted && plan->halves == halves) {
                plans.splice(plans.begin(), plans, plan);
                return &plans.front();
            }
        }
        auto made = make_plan(program, std::move(given), std::move(wanted), std::move(halves));
        if (!made) return made.error();
        take_from_file_cache(0);  // CUDA itself allocates when kernels run for the first time
        if (made.value().workspace_bytes > workspace_bytes) {
            if (auto status = check(cudaStreamSynchronize(stream), "cudaStreamSynchronize"); !status) return status.error();
            static_cast<void>(cudaFree(workspace));
            workspace = nullptr;
            workspace_bytes = 0;
            void* pointer = nullptr;
            if (auto status = check(device_malloc(&pointer, made.value().workspace_bytes), "cannot allocate the workspace");
                !status) {
                return status.error();
            }
            workspace = static_cast<char*>(pointer);
            workspace_bytes = made.value().workspace_bytes;
        }
        if (plans.size() >= kept_plans) plans.pop_back();
        plans.push_front(std::move(made.value()));
        return &plans.front();
    }

    Result<std::vector<Extent>> extents(const Fp16Program& program, std::span<const Fp16Tensor> inputs,
                                        std::span<const std::string_view> names) {
        std::vector<GivenExtent> given;
        std::vector<std::size_t> wanted;
        for (const auto& tensor : inputs) given.emplace_back(program.find(tensor.name), tensor.extent);
        for (const auto name : names) wanted.push_back(program.find(name));
        const auto known = [&](std::size_t id) { return id < program.channels.size(); };
        if (!std::all_of(given.begin(), given.end(), [&](const auto& item) { return known(item.first); }) ||
            !std::all_of(wanted.begin(), wanted.end(), known)) {
            return unusable(program.name + " has no tensor of that name");
        }
        auto plan = plan_for(program, std::move(given), std::move(wanted));
        if (!plan) return plan.error();
        std::vector<Extent> sizes;
        for (const auto id : plan.value()->wanted) sizes.push_back(plan.value()->extents[id]);
        return sizes;
    }

    Result<void> run(const Fp16Program& program, std::span<const Fp16Tensor> inputs,
                     std::span<const Fp16Tensor> outputs) {
        CUcontext context{};
        if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || context == nullptr) {
            if (auto status = check(cudaSetDevice(device), "cudaSetDevice"); !status) return status;
        }
        const auto tensors = program.channels.size();
        std::vector<const Fp16Tensor*> callers(tensors, nullptr);
        std::vector<GivenExtent> given;
        std::vector<std::size_t> wanted;
        std::vector<std::size_t> halves;
        for (const auto group : {inputs, outputs}) {
            for (const auto& tensor : group) {
                const auto id = program.find(tensor.name);
                if (id == tensors || tensor.data == nullptr || tensor.channels != program.channels[id] ||
                    ((tensor.interleaved || tensor.halves) && program.types[id] != Fp16Type::int32)) {
                    return unusable(program.name + ": missing or misshapen tensor " + std::string(tensor.name));
                }
                callers[id] = &tensor;
                if (tensor.halves) halves.push_back(id);
                if (group.data() == inputs.data()) given.emplace_back(id, tensor.extent);
                else wanted.push_back(id);
            }
        }
        auto found = plan_for(program, std::move(given), std::move(wanted), std::move(halves));
        if (!found) return found.error();
        const auto& plan = *found.value();
        for (const auto id : plan.wanted) {
            if (plan.extents[id] != callers[id]->extent) {
                return unusable(program.name + ": wrong size for " + program.tensor_names[id]);
            }
        }

        const auto locate = [&](std::size_t id) -> Place {
            const auto owner = plan.owner[id];
            const int stride = stride_of(plan.extents[owner]);
            auto* base = plan.offsets[owner] == in_caller_memory ? static_cast<char*>(callers[owner]->data)
                                                                 : workspace + plan.offsets[owner];
            return {base + tensor_bytes(plan.first_channel[id], stride), stride};
        };
        const auto view = [&](std::size_t id) -> ops::View {
            const auto spot = locate(id);
            return {spot.data, program.channels[id], plan.extents[id].height, plan.extents[id].width, spot.stride};
        };
        const auto dense = [&](std::size_t id) -> ops::View {
            const auto extent = plan.extents[id];
            return {callers[id]->data, program.channels[id], extent.height, extent.width, columns(extent)};
        };
        const auto integers = [&](std::size_t id) -> fx::Values {
            auto* data = static_cast<std::int32_t*>(callers[id]->data);
            if (callers[id]->interleaved) return {data, program.channels[id], 1};
            return {data, 1, columns(plan.extents[id])};
        };
        const auto choice = [&](const Fp16Step& step) -> ops::Choice {
            const auto input = [&](std::size_t index) {
                return index < step.inputs.size() ? integers(step.inputs[index]) : fx::Values{};
            };
            ops::Choice by{input(1), input(2), input(3), input(4), step.shift, step.groups, step.skipped, step.lowest};
            if (program.channels[step.inputs[1]] == 1) by.steps.channel_step = 0;  // all channels have the same steps,
            if (plan.extents[step.inputs[1]] == Extent{1, 1}) by.steps.position_step = 0;  // all positions
            return by;
        };
        const auto selection = [](const Fp16Step& step) -> ops::Selection {
            if (step.op == Fp16Step::Op::fixed) return {step.first, step.groups, step.shift, step.least, step.most};
            constexpr int limit = std::numeric_limits<int>::max();
            return {step.first, step.groups, step.shift, -limit, limit};
        };
        const auto round_in_place = [&](const Fp16Step& step, const ops::View& part) {
            return check(ops::rounded(part, selection(step), part, stream), "fixed");
        };
        const auto through_copy = [&](std::size_t id) {
            return callers[id] != nullptr && plan.owner[id] == id && plan.offsets[id] != in_caller_memory;
        };

        for (const auto& item : plan.given) {
            if (!through_copy(item.first)) continue;
            if (auto status = check(ops::copy_cropped(dense(item.first), view(item.first), stream), "copy"); !status) {
                return status;
            }
        }
        for (std::size_t position = 0; position < plan.steps.size(); ++position) {
            const auto& step = program.steps[plan.steps[position]];
            const auto input = step.inputs[0];
            const bool scaled = step.scaled || step.op == Fp16Step::Op::scale;
            void* factors = scaled ? callers[step.inputs.back()]->data : nullptr;
            Result<void> status;
            switch (step.op) {
            case Fp16Step::Op::conv: {
                const bool paired = step.inputs.size() == (scaled ? 3U : 2U);
                const int split = program.channels[input];
                status = convolve(step.layers[0], program.channels[step.output],
                                  split + (paired ? program.channels[step.inputs[1]] : 0),
                                  stride_of(plan.extents[input]), locate(input), locate(step.output), {}, {}, factors,
                                  paired ? locate(step.inputs[1]) : Place{}, split);
                break;
            }
            case Fp16Step::Op::block:
                status = block(step, program.channels[step.output], plan.extents[input], locate(input),
                               locate(step.output), workspace + plan.scratch[position], factors,
                               [&](const ops::View& strip) -> Result<void> {
                                   const auto* fixed = plan.next[step.output];
                                   return fixed != nullptr ? round_in_place(*fixed, strip) : Result<void>{};
                               });
                break;
            case Fp16Step::Op::unfold:
                status = check(ops::unfold(view(input), view(step.output), step.kernel, step.stride, step.padding, stream),
                               "unfold");
                break;
            case Fp16Step::Op::shuffle:
                status = check(ops::shuffle(view(input), view(step.output), step.factor, step.clamped, stream), "shuffle");
                break;
            case Fp16Step::Op::unshuffle:
                if (plan.next[input] != nullptr) break;
                status = check(ops::unshuffle(view(input), view(step.output), step.factor, stream), "unshuffle");
                break;
            case Fp16Step::Op::scale:
                status = check(ops::scale(view(input), factors, view(step.output), stream), "scale");
                break;
            case Fp16Step::Op::picture:
                if (const auto* unshuffle = plan.next[step.output]; unshuffle != nullptr) {
                    status = check(ops::unshuffle_picture(static_cast<const std::uint8_t*>(callers[input]->data),
                                                          static_cast<const std::uint8_t*>(callers[step.inputs[1]]->data),
                                                          step.centered, view(unshuffle->output), unshuffle->factor, stream),
                                   "picture");
                    break;
                }
                status = check(ops::picture(static_cast<const std::uint8_t*>(callers[input]->data),
                                            static_cast<const std::uint8_t*>(callers[step.inputs[1]]->data),
                                            step.centered, view(step.output), stream), "picture");
                break;
            case Fp16Step::Op::real:
                if (plan.owner[step.output] == input) break;
                status = check(callers[input]->halves ? ops::copy_cropped(dense(input), view(step.output), stream)
                                                      : ops::real(integers(input), step.shift, view(step.output), stream), "real");
                break;
            case Fp16Step::Op::bytes:
                status = check(program.types[input] == Fp16Type::int32
                                   ? ops::bytes(integers(input), program.channels[input], step.shift,
                                                {step.first, step.factor, step.centered}, dense(step.output), stream)
                                   : ops::bytes(view(input), {step.first, step.factor, step.centered},
                                                dense(step.output), stream), "bytes");
                break;
            case Fp16Step::Op::pad:
                status = check(ops::pad(view(input), view(step.output), stream), "pad");
                break;
            case Fp16Step::Op::round:
                status = check(ops::round(view(input), step.shift, integers(step.output), stream), "round");
                break;
            case Fp16Step::Op::choose:
                status = check(ops::choose(view(input), choice(step), program.channels[step.output], integers(step.output),
                                           stream), "choose");
                break;
            case Fp16Step::Op::update:
                status = check(ops::update(view(input), choice(step), integers(step.output), stream), "update");
                break;
            case Fp16Step::Op::rows:
                status = check(ops::rows(integers(input), integers(step.inputs[1]), dense(step.output), stream), "rows");
                break;
            case Fp16Step::Op::fixed:
                if (plan.next[input] != nullptr) {
                    const auto made = std::find_if(program.steps.begin(), program.steps.end(),
                                                   [&](const Fp16Step& other) { return other.output == input; });
                    if (made->op != Fp16Step::Op::block) status = round_in_place(step, dense(step.output));
                    break;
                }
                status = check(callers[step.output]->halves
                                   ? ops::rounded(view(input), selection(step), dense(step.output), stream)
                                   : ops::fixed(view(input), selection(step), program.channels[step.output],
                                                integers(step.output), stream), "fixed");
                break;
            case Fp16Step::Op::index:
                status = check(ops::index(view(input), selection(step),
                                          {reinterpret_cast<const std::int32_t*>(weights + step.edges), step.edge_count,
                                           step.threshold, step.skipped},
                                          program.channels[step.output], integers(step.output), stream), "index");
                break;
            case Fp16Step::Op::restore: {
                const auto part = [&](std::size_t index) {
                    return index < step.inputs.size() ? integers(step.inputs[index]) : fx::Values{};
                };
                const ops::Latent from{part(0), part(1), part(2), part(3), program.channels[input], step.shift, step.groups};
                const auto extent = plan.extents[step.output];
                status = check(program.types[step.output] == Fp16Type::int32
                                   ? ops::restore(from, program.channels[step.output], extent.height, extent.width,
                                                  integers(step.output), stream)
                                   : ops::restore(from, view(step.output), stream), "restore");
                break;
            }
            case Fp16Step::Op::crop:
                status = check(ops::copy_cropped(view(input), view(step.output), stream), "crop");
                break;
            case Fp16Step::Op::concat: {
                auto out = view(step.output);
                for (const auto id : step.inputs) {
                    out.channels = program.channels[id];
                    if (status && plan.owner[id] != plan.owner[step.output]) {
                        status = check(ops::copy_cropped(view(id), out, stream), "concat");
                    }
                    out.data = static_cast<const char*>(out.data) + tensor_bytes(out.channels, out.stride);
                }
                break;
            }
            }
            if (!status) return status;
        }
        for (const auto id : plan.wanted) {
            if (!through_copy(id)) continue;
            // The caller's tensor has no padding: its stride is not a multiple of 16, so copy channel by channel.
            if (auto status = check(cudaMemcpy2DAsync(
                    callers[id]->data, tensor_bytes(1, columns(plan.extents[id])), locate(id).data,
                    tensor_bytes(1, locate(id).stride), tensor_bytes(1, columns(plan.extents[id])),
                    static_cast<std::size_t>(program.channels[id]), cudaMemcpyDeviceToDevice, stream), "copy"); !status) {
                return status;
            }
        }
        return {};
    }
};

Fp16Executor::Fp16Executor(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Fp16Executor::~Fp16Executor() = default;

Result<std::unique_ptr<Fp16Executor>> Fp16Executor::create(
    Fp16Pack pack, CUstream_st* stream) {
    auto impl = std::make_unique<Impl>();
    impl->pack = std::move(pack);
    impl->stream = stream;
    auto loaded = impl->load();
    if (!loaded) return loaded.error();
    return std::unique_ptr<Fp16Executor>(new Fp16Executor(std::move(impl)));
}

std::span<const Fp16Program> Fp16Executor::programs() const noexcept { return impl_->pack.programs; }

Result<std::vector<Extent>> Fp16Executor::extents(
    const Fp16Program& program, std::span<const Fp16Tensor> inputs, std::span<const std::string_view> wanted) {
    return impl_->extents(program, inputs, wanted);
}

Result<void> Fp16Executor::run(
    const Fp16Program& program, std::span<const Fp16Tensor> inputs, std::span<const Fp16Tensor> outputs) {
    return impl_->run(program, inputs, outputs);
}

}  // namespace nvcr::cuda
