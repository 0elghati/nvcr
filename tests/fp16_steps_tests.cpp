// The GPU steps of FP16 programs that are not matrix products, against plain loops, and what the
// executor does with parts of a program and with sizes its kernels cannot take.

#include "provider/cuda/fp16_executor.hpp"
#include "provider/cuda/fp16_ops.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <string>
#include <tuple>
#include <vector>

namespace {

using namespace nvcr::cuda;

void require(bool condition, const std::string& what) {
    if (condition) return;
    std::cerr << "FAILED: " << what << '\n';
    std::exit(1);
}

// [channels, height, width] on the host, and on the device with `stride` columns per channel.
struct Picture final {
    int channels, height, width;
    std::vector<float> values;
    Picture(int c, int h, int w) : channels(c), height(h), width(w), values(static_cast<std::size_t>(c) * h * w) {}
    float& at(int c, int y, int x) { return values[(static_cast<std::size_t>(c) * height + y) * width + x]; }
    // Zero outside the picture.
    float get(int c, int y, int x) { return y < 0 || y >= height || x < 0 || x >= width ? 0.0F : at(c, y, x); }
};

Picture random(int channels, int height, int width) {
    Picture p(channels, height, width);
    unsigned state = 12345U + static_cast<unsigned>(channels * height * width);
    for (auto& value : p.values) {
        state = state * 1664525U + 1013904223U;
        value = __half2float(__float2half(static_cast<float>(state >> 16U) / 32768.0F - 1.0F));
    }
    return p;
}

int padded(int columns) { return (columns + 15) / 16 * 16; }

void* upload(const Picture& p, int stride) {
    std::vector<__half> data(static_cast<std::size_t>(p.channels) * stride, __float2half(0.0F));
    const int columns = p.height * p.width;
    for (int c = 0; c < p.channels; ++c) {
        for (int n = 0; n < columns; ++n) {
            data[static_cast<std::size_t>(c) * stride + n] = __float2half(p.values[static_cast<std::size_t>(c) * columns + n]);
        }
    }
    void* pointer = nullptr;
    require(cudaMalloc(&pointer, data.size() * 2U) == cudaSuccess, "cudaMalloc");
    require(cudaMemcpy(pointer, data.data(), data.size() * 2U, cudaMemcpyHostToDevice) == cudaSuccess, "upload");
    // cudaMemcpy can return earlier, and the streams of the tests do not wait for it.
    require(cudaStreamSynchronize(nullptr) == cudaSuccess, "upload");
    return pointer;
}

void compare(const void* device, int stride, Picture& expected, float tolerance, const std::string& what) {
    std::vector<__half> data(static_cast<std::size_t>(expected.channels) * stride);
    require(cudaMemcpy(data.data(), device, data.size() * 2U, cudaMemcpyDeviceToHost) == cudaSuccess, "download");
    for (int c = 0; c < expected.channels; ++c) {
        for (int y = 0; y < expected.height; ++y) {
            for (int x = 0; x < expected.width; ++x) {
                const float value = __half2float(data[static_cast<std::size_t>(c) * stride + y * expected.width + x]);
                require(std::fabs(value - expected.at(c, y, x)) <= tolerance,
                        what + " at " + std::to_string(c) + "," + std::to_string(y) + "," + std::to_string(x));
            }
        }
    }
}

Picture fill(int channels, int height, int width, const std::function<float(int, int, int)>& value) {
    Picture p(channels, height, width);
    for (int c = 0; c < channels; ++c) {
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) p.at(c, y, x) = value(c, y, x);
        }
    }
    return p;
}

void steps(int height, int width) {
    const auto size = " " + std::to_string(height) + "x" + std::to_string(width);
    const auto check = [&](Picture& in, Picture expected, float tolerance, const std::string& what, const auto& run) {
        const int from = padded(in.height * in.width), to = padded(expected.height * expected.width);
        void* source = upload(in, from);
        Picture empty(expected.channels, expected.height, expected.width);
        void* target = upload(empty, to);
        const ops::View a{source, in.channels, in.height, in.width, from};
        const ops::View b{target, expected.channels, expected.height, expected.width, to};
        require(run(a, b) == cudaSuccess && cudaStreamSynchronize(nullptr) == cudaSuccess, what + size);
        compare(target, to, expected, tolerance, what + size);
        cudaFree(source);
        cudaFree(target);
    };
    auto in = random(5, height, width);
    check(in, fill(5, height - 1, width - 2, [&](int c, int y, int x) { return in.at(c, y, x); }), 0.0F, "crop",
          [](auto a, auto b) { return ops::copy_cropped(a, b, nullptr); });
    auto factors = random(5, 1, 1);
    void* q = upload(factors, 1);
    check(in, fill(5, height, width, [&](int c, int y, int x) { return in.at(c, y, x) * factors.at(c, 0, 0); }), 1e-3F,
          "scale", [&](auto a, auto b) { return ops::scale(a, q, b, nullptr); });
    for (const int r : {2, 8}) {
        auto cells = random(3 * r * r, height, width);
        auto shuffled = [&](int c, int y, int x) { return cells.at((c * r + y % r) * r + x % r, y / r, x / r); };
        check(cells, fill(3, height * r, width * r, shuffled), 0.0F, "shuffle",
              [&](auto a, auto b) { return ops::shuffle(a, b, r, false, nullptr); });
        check(cells, fill(3, height * r, width * r, [&](int c, int y, int x) { return std::clamp(shuffled(c, y, x), 0.0F, 1.0F); }),
              0.0F, "clamped shuffle", [&](auto a, auto b) { return ops::shuffle(a, b, r, true, nullptr); });
        auto picture = random(3, height * r, width * r);
        check(picture, fill(3 * r * r, height, width, [&](int c, int y, int x) {
                  return picture.at(c / (r * r), y * r + c % (r * r) / r, x * r + c % r);
              }), 0.0F, "unshuffle", [&](auto a, auto b) { return ops::unshuffle(a, b, r, nullptr); });
    }
    struct Window { int kernel, step, padding; };
    for (const auto w : {Window{3, 1, 1}, Window{3, 2, 1}, Window{2, 2, 0}}) {
        const int h = (height + 2 * w.padding - w.kernel) / w.step + 1, v = (width + 2 * w.padding - w.kernel) / w.step + 1;
        const int cells = w.kernel * w.kernel;
        check(in, fill(5 * cells, h, v, [&](int c, int y, int x) {
                  return in.get(c / cells, y * w.step - w.padding + c % cells / w.kernel, x * w.step - w.padding + c % w.kernel);
              }), 0.0F, "unfold", [&](auto a, auto b) { return ops::unfold(a, b, w.kernel, w.step, w.padding, nullptr); });
    }
    // Rows 2 to height - 2 of the picture, once with neighbours around them and once without.
    auto weights = random(5, 1, 9), bias = random(5, 1, 1);
    void* w = upload(weights, 9);
    void* b = upload(bias, 1);
    for (const int halo : {0, 1, 2}) {
        const int rows = height - 4;
        check(in, fill(5, rows, width, [&](int c, int y, int x) {
                  float sum = bias.at(c, 0, 0);
                  for (int t = 0; t < 9; ++t) {
                      const int row = y + t / 3 - 1;
                      if (row >= -halo && row < rows + halo) sum += in.get(c, row + 2, x + t % 3 - 1) * weights.at(c, 0, t);
                  }
                  return sum;
              }), 5e-3F, "depthwise", [&](auto from, auto to) {
                  from.data = static_cast<const __half*>(from.data) + 2 * width;
                  return ops::depthwise(from, w, b, to, halo, halo, nullptr);
              });
    }
    for (void* pointer : {q, w, b}) cudaFree(pointer);
}

// x -> unshuffle 2 -> scale by q = scaled; concat(scaled, y) = joined -> shuffle 2 = out
void programs(int height, int width) {
    const auto size = " " + std::to_string(height) + "x" + std::to_string(width);
    Fp16Pack pack;
    Fp16Program program;
    program.name = "test";
    program.tensor_names = {"x", "q", "y", "cells", "scaled", "joined", "out"};
    program.channels = {2, 8, 4, 8, 8, 12, 3};
    program.types.assign(program.channels.size(), Fp16Type::half);
    program.inputs = {0, 1, 2};
    program.outputs = {4, 6};
    const auto step = [&](Fp16Step::Op op, std::vector<std::size_t> inputs, std::size_t output) {
        Fp16Step next;
        next.op = op;
        next.inputs = std::move(inputs);
        next.output = output;
        next.factor = 2;
        program.steps.push_back(std::move(next));
    };
    step(Fp16Step::Op::unshuffle, {0}, 3);
    step(Fp16Step::Op::scale, {3, 1}, 4);
    step(Fp16Step::Op::concat, {4, 2}, 5);
    step(Fp16Step::Op::shuffle, {5}, 6);
    pack.programs.push_back(program);
    const std::vector<std::byte> weights(64);
    pack.data = weights;
    cudaStream_t stream{};
    require(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess, "stream");
    auto created = Fp16Executor::create(std::move(pack), stream);
    require(static_cast<bool>(created), created ? "" : created.error().describe());
    auto& executor = *created.value();
    const auto& loaded = executor.programs()[0];

    auto x = random(2, height * 2, width * 2), q = random(8, 1, 1), y = random(4, height + 1, width);  // y is cropped
    auto scaled = fill(8, height, width, [&](int c, int r, int k) {
        return __half2float(__float2half(x.at(c / 4, r * 2 + c % 4 / 2, k * 2 + c % 2) * q.at(c, 0, 0)));
    });
    auto out = fill(3, height * 2, width * 2, [&](int c, int r, int k) {
        const int channel = c * 4 + r % 2 * 2 + k % 2;
        return channel < 8 ? scaled.at(channel, r / 2, k / 2) : y.at(channel - 8, r / 2, k / 2);
    });
    const auto dense = [](const std::string_view name, const Picture& p, void* data) {
        return Fp16Tensor{name, p.channels, {p.height, p.width}, data};
    };
    const auto device = [&](const Picture& p) { return upload(p, p.height * p.width); };
    void *dx = device(x), *dq = device(q), *dy = device(y), *ds = device(Picture(8, height, width));
    void *first = device(Picture(3, height * 2, width * 2)), *second = device(Picture(3, height * 2, width * 2));
    const auto tx = dense("x", x, dx), tq = dense("q", q, dq), ty = dense("y", y, dy), ts = dense("scaled", scaled, ds);
    const auto run = [&](std::vector<Fp16Tensor> inputs, std::vector<Fp16Tensor> outputs) {
        auto status = executor.run(loaded, inputs, outputs);
        require(static_cast<bool>(status), (status ? "" : status.error().describe()) + size);
    };
    run({tx, tq, ty}, {dense("out", out, first)});
    run({tx, tq}, {ts});  // stops early, without y
    run({ts, ty}, {dense("out", out, second)});
    require(cudaStreamSynchronize(stream) == cudaSuccess, "programs" + size);
    compare(first, out.height * out.width, out, 1e-3F, "whole program" + size);
    compare(ds, height * width, scaled, 1e-3F, "first part" + size);
    compare(second, out.height * out.width, out, 1e-3F, "second part" + size);

    require(!executor.run(loaded, std::vector{tx}, std::vector{ts}), "accepted a missing input");
    require(!executor.run(loaded, std::vector{tx, tq, ty}, std::vector{dense("out", scaled, first)}), "accepted a wrong size");
    require(!executor.run(loaded, std::vector{tx, tq}, std::vector{dense("scale", scaled, ds)}), "accepted an unknown tensor");
    for (void* pointer : {dx, dq, dy, ds, first, second}) cudaFree(pointer);
    created.value().reset();
    cudaStreamDestroy(stream);
}

// Integers that the caller keeps as halves: the same numbers, bit for bit, whether a program makes, reads or passes them on.
void halves(int height, int width) {
    const auto size = " " + std::to_string(height) + "x" + std::to_string(width);
    Fp16Program program;
    program.name = "test";
    program.tensor_names = {"y", "copy", "fixed", "numbers", "out"};  // the copy is rounded in place
    program.channels = {4, 4, 4, 4, 4};
    program.types = {Fp16Type::half, Fp16Type::half, Fp16Type::int32, Fp16Type::half, Fp16Type::half};
    program.inputs = {0, 2};
    program.outputs = {2, 4};
    for (std::size_t n = 0; n < 4; ++n) {
        Fp16Step step;
        step.op = std::array{Fp16Step::Op::pad, Fp16Step::Op::fixed, Fp16Step::Op::real, Fp16Step::Op::pad}[n];
        step.inputs = {n};
        step.output = n + 1;
        step.shift = 14;
        step.least = -(1 << 13);  // some values are beyond it
        step.most = 1 << 30;
        program.steps.push_back(step);
    }
    Fp16Pack pack;
    pack.programs.push_back(program);
    const std::vector<std::byte> weights(64);
    pack.data = weights;
    cudaStream_t stream{};
    require(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess, "stream");
    auto created = Fp16Executor::create(std::move(pack), stream);
    require(static_cast<bool>(created), created ? "" : created.error().describe());
    const auto& loaded = created.value()->programs()[0];

    auto y = random(4, height, width);
    for (std::size_t n = 0; n < y.values.size(); n += 2) y.values[n] *= 0.01F;  // finer than the integers
    const auto count = y.values.size();
    const Extent extent{height, width};
    std::vector<void*> memory{upload(y, height * width)};
    const auto tensor = [&](std::string_view name, bool kept = false) {
        void* data = nullptr;
        require(cudaMalloc(&data, count * 4U) == cudaSuccess, "cudaMalloc");
        memory.push_back(data);
        return Fp16Tensor{name, 4, extent, data, false, kept};
    };
    const Fp16Tensor input{"y", 4, extent, memory[0]};
    const auto integers = tensor("fixed"), kept = tensor("fixed", true);
    const std::array out{tensor("out"), tensor("out"), tensor("out")};
    const auto run = [&](std::vector<Fp16Tensor> inputs, std::vector<Fp16Tensor> outputs) {
        auto status = created.value()->run(loaded, inputs, outputs);
        require(static_cast<bool>(status), (status ? "" : status.error().describe()) + size);
    };
    run({input}, {integers, out[0]});
    run({input}, {kept, out[1]});
    run({kept}, {out[2]});
    require(cudaStreamSynchronize(stream) == cudaSuccess, "halves" + size);
    const auto read = [&](const Fp16Tensor& from) {
        std::vector<std::uint16_t> bits(count);
        require(cudaMemcpy(bits.data(), from.data, count * 2U, cudaMemcpyDeviceToHost) == cudaSuccess, "download");
        return bits;
    };
    const auto expected = read(out[0]);
    require(read(kept) == expected, "kept halves" + size);
    require(read(out[1]) == expected, "made and read halves" + size);
    require(read(out[2]) == expected, "read halves" + size);

    auto wrong = input;
    wrong.halves = true;
    require(!created.value()->run(loaded, std::vector{wrong}, std::vector{out[0]}), "kept halves as halves");
    for (void* pointer : memory) cudaFree(pointer);
    created.value().reset();
    cudaStreamDestroy(stream);
}

// The steps at the edges of a program: pictures in 8 bits, integers that count 2^-14 in both memory orders, symbols.
void edges(int height, int width, bool interleaved) {
    const auto size = " " + std::to_string(height) + "x" + std::to_string(width) + (interleaved ? ", interleaved" : "");
    constexpr int shift = 14;
    constexpr float unit = 1.0F / (1 << shift);
    const int plane = height * width;
    unsigned state = 7;
    const auto integers = [&](int channels, int columns, int low, int high) {
        std::vector<int> values(static_cast<std::size_t>(channels * columns));
        for (auto& value : values) {
            state = state * 1664525U + 1013904223U;
            value = low + static_cast<int>((state >> 8U) % static_cast<unsigned>(high - low + 1));
        }
        return values;
    };
    // Planes, or all channels of a position together, on the device as T.
    const auto put = [&]<class T>(const std::vector<int>& planar, int channels, T, bool together) {
        std::vector<T> data(planar.size());
        const int columns = static_cast<int>(planar.size()) / channels;
        for (int c = 0; c < channels; ++c) {
            for (int n = 0; n < columns; ++n) {
                data[static_cast<std::size_t>(together ? n * channels + c : c * columns + n)] =
                    static_cast<T>(planar[static_cast<std::size_t>(c * columns + n)]);
            }
        }
        void* pointer = nullptr;
        require(cudaMalloc(&pointer, data.size() * sizeof(T)) == cudaSuccess, "cudaMalloc");
        require(cudaMemcpy(pointer, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess, "upload");
        require(cudaStreamSynchronize(nullptr) == cudaSuccess, "upload");
        return pointer;
    };
    const auto same = [&]<class T>(const void* device, const std::vector<int>& planar, int channels, T, bool together,
                                   const std::string& what) {
        std::vector<T> data(planar.size());
        require(cudaMemcpy(data.data(), device, data.size() * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess, "download");
        const int columns = static_cast<int>(planar.size()) / channels;
        for (int c = 0; c < channels; ++c) {
            for (int n = 0; n < columns; ++n) {
                require(static_cast<int>(data[static_cast<std::size_t>(together ? n * channels + c : c * columns + n)]) ==
                            planar[static_cast<std::size_t>(c * columns + n)],
                        what + size + " at " + std::to_string(c) + "," + std::to_string(n));
            }
        }
    };

    Fp16Pack pack;
    Fp16Program program;
    program.name = "edges";
    using enum Fp16Type;
    const auto tensor = [&](const char* name, int channels, Fp16Type type) {
        program.tensor_names.emplace_back(name);
        program.channels.push_back(channels);
        program.types.push_back(type);
        return program.channels.size() - 1U;
    };
    const auto luma = tensor("luma", 1, uint8), chroma = tensor("chroma", 2, uint8), fixed = tensor("fixed", 64, int32),
               steps = tensor("steps", 64, int32), means = tensor("means", 32, int32), indexes = tensor("indexes", 32, int32);
    // Two pictures around 0, an exact picture, one step size per position or for all, and a choice for all channels.
    const auto lumas = tensor("lumas", 2, uint8), chromas = tensor("chromas", 4, uint8), drawn = tensor("drawn", 3, int32),
               even = tensor("even", 1, int32), single = tensor("single", 1, int32), means_64 = tensor("means_64", 64, int32),
               indexes_64 = tensor("indexes_64", 64, int32);
    const auto like = tensor("like", 1, int32);
    program.inputs = {luma, chroma, fixed, steps, means, indexes, lumas, chromas, drawn, even, single, means_64, indexes_64, like};
    const auto frame = tensor("frame", 3, half), y = tensor("y", 64, half), wide = tensor("wide", 64, half),
               whole = tensor("whole", 64, int32), symbols = tensor("symbols", 32, int32), rows = tensor("rows", 32, int16),
               shown = tensor("shown", 1, uint8), colors = tensor("colors", 2, uint8);
    const auto frames = tensor("frames", 6, half), shown_2 = tensor("shown_2", 2, uint8), colors_2 = tensor("colors_2", 4, uint8),
               exact = tensor("exact", 1, uint8), nearest = tensor("nearest", 2, uint8), plain = tensor("plain", 2, uint8),
               evenly = tensor("evenly", 32, int32), singly = tensor("singly", 32, int32), before = tensor("before", 64, int32),
               after = tensor("after", 64, int32);
    // The other way round: integers from halves, entropy indexes from scales, latents from their symbols, a crop.
    const auto taken = tensor("taken", 32, int32), scales = tensor("scales", 16, int32), started = tensor("started", 128, int32),
               grown = tensor("grown", 128, half), scaled = tensor("scaled", 64, half), corner = tensor("corner", 64, half);
    program.outputs = {frame, y, wide, whole, symbols, rows, shown, colors,
                       frames, shown_2, colors_2, exact, nearest, plain, evenly, singly, before, after,
                       taken, scales, started, grown, scaled, corner};
    const std::array<int, 4> groups{1, 0, 0, 1};
    const auto step = [&](Fp16Step::Op op, std::vector<std::size_t> inputs, std::size_t output, int factor, int first, int by) {
        Fp16Step next;
        next.op = op;
        next.inputs = std::move(inputs);
        next.output = output;
        next.factor = factor;
        next.first = first;
        next.shift = by;
        next.groups = groups;
        program.steps.push_back(std::move(next));
    };
    step(Fp16Step::Op::picture, {luma, chroma}, frame, 1, 0, 0);
    step(Fp16Step::Op::real, {fixed}, y, 1, 0, shift);
    step(Fp16Step::Op::pad, {y}, wide, 4, 0, 0);
    step(Fp16Step::Op::round, {wide}, whole, 1, 0, 3);
    step(Fp16Step::Op::choose, {y, steps, means}, symbols, 1, 0, shift);
    step(Fp16Step::Op::rows, {symbols, indexes}, rows, 1, 0, 0);
    step(Fp16Step::Op::bytes, {frame}, shown, 1, 0, 0);
    step(Fp16Step::Op::bytes, {frame}, colors, 2, 1, 0);
    constexpr int skipped = 5, lowest = 3;
    const std::array<std::array<int, 4>, 2> quarters{{{0, 1, 2, 3}, {3, 2, 1, 0}}};
    step(Fp16Step::Op::picture, {lumas, chromas}, frames, 1, 0, 0);
    program.steps.back().centered = true;
    for (const auto& [in, out, factor, centered] : std::vector<std::tuple<std::size_t, std::size_t, int, bool>>{
             {frames, shown_2, 1, true}, {frames, colors_2, 2, true},
             {drawn, exact, 1, true}, {drawn, nearest, 2, true}, {drawn, plain, 2, false}}) {
        step(Fp16Step::Op::bytes, {in}, out, factor, factor - 1, in == drawn ? shift : 0);
        program.steps.back().centered = centered;
    }
    step(Fp16Step::Op::choose, {y, even, means, indexes}, evenly, 1, 0, shift);
    program.steps.back().skipped = skipped;
    program.steps.back().lowest = lowest;
    step(Fp16Step::Op::choose, {y, single, means}, singly, 1, 0, shift);
    step(Fp16Step::Op::update, {y, steps, means_64, indexes_64}, before, 1, 0, shift);
    program.steps.back().groups = quarters[0];
    program.steps.back().skipped = skipped;
    step(Fp16Step::Op::update, {y, steps, means_64, indexes_64, before}, after, 1, 0, shift);
    program.steps.back().groups = quarters[1];
    program.steps.back().skipped = skipped;
    program.steps.back().lowest = lowest;
    constexpr int least = -(3 << shift) + 1, most = 50 << shift, threshold = -(100 << shift);
    const std::array<int, 4> thirds{2, 1, 0, 1};
    const std::array<std::int32_t, 3> bounds{-(20 << shift), 1, 90 << shift};
    step(Fp16Step::Op::fixed, {y}, taken, 1, 0, shift);
    program.steps.back().least = least;
    program.steps.back().most = most;
    step(Fp16Step::Op::index, {y}, scales, 1, 16, shift);
    program.steps.back().groups = thirds;
    program.steps.back().edges = 0;
    program.steps.back().edge_count = static_cast<int>(bounds.size());
    program.steps.back().threshold = threshold;
    program.steps.back().skipped = skipped;
    step(Fp16Step::Op::restore, {indexes, means}, started, 1, 0, shift);
    program.steps.back().groups = quarters[0];
    step(Fp16Step::Op::restore, {indexes, means, started}, grown, 1, 0, shift);
    program.steps.back().groups = quarters[1];
    step(Fp16Step::Op::restore, {indexes_64, means_64, fixed, steps}, scaled, 1, 0, shift);
    program.steps.back().groups = quarters[1];
    step(Fp16Step::Op::crop, {y, like}, corner, 1, 0, 0);
    pack.programs.push_back(program);
    std::vector<std::byte> weights(64);
    std::memcpy(weights.data(), bounds.data(), sizeof(bounds));
    pack.data = weights;
    cudaStream_t stream{};
    require(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess, "stream");
    auto created = Fp16Executor::create(std::move(pack), stream);
    require(static_cast<bool>(created), created ? "" : created.error().describe());

    // Symbols beyond a byte, steps below one half and whole numbers beyond a byte all occur.
    const auto v_luma = integers(1, plane, 0, 255), v_chroma = integers(2, plane / 4, 0, 255);
    const auto v_fixed = integers(64, plane, -200 << shift, 200 << shift), v_steps = integers(64, plane, 1 << 10, 3 << shift);
    const auto v_means = integers(32, plane, -9 << shift, 9 << shift), v_indexes = integers(32, plane, 0, 127);
    const auto v_lumas = integers(2, plane, 0, 255), v_chromas = integers(4, plane / 4, 0, 255);
    const auto v_drawn = integers(3, plane, -(2 << shift) / 3, (4 << shift) / 3), v_even = integers(1, plane, 1 << 10, 3 << shift);
    const auto v_means_64 = integers(64, plane, -9 << shift, 9 << shift), v_indexes_64 = integers(64, plane, 0, 9);
    const int tall = (height + 3) / 4 * 4, broad = (width + 3) / 4 * 4;
    const auto as_half = [](float value) { return __half2float(__float2half(value)); };
    auto e_frame = fill(3, height, width, [&](int c, int r, int k) {
        return as_half(static_cast<float>(c == 0 ? v_luma[static_cast<std::size_t>(r * width + k)]
                                                 : v_chroma[static_cast<std::size_t>((c - 1) * plane / 4 + r / 2 * (width / 2) + k / 2)]) / 255.0F);
    });
    auto e_y = fill(64, height, width, [&](int c, int r, int k) {
        return as_half(static_cast<float>(v_fixed[static_cast<std::size_t>(c * plane + r * width + k)]) * unit);
    });
    auto e_wide = fill(64, tall, broad, [&](int c, int r, int k) { return e_y.at(c, std::min(r, height - 1), std::min(k, width - 1)); });
    const auto at = [&](const std::vector<int>& planes, int c, int n) { return planes[static_cast<std::size_t>(c * plane + n)]; };
    auto e_frames = fill(6, height, width, [&](int c, int r, int k) {
        const int color = c / 3 * 2 + c % 3 - 1;
        const int value = c % 3 == 0 ? at(v_lumas, c / 3, r * width + k)
                                     : v_chromas[static_cast<std::size_t>(color * plane / 4 + r / 2 * (width / 2) + k / 2)];
        return as_half(static_cast<float>(value) / 255.0F - 0.5F);
    });
    const auto e_symbol = [&](int from, int n, int step_size, int mean) {
        const float value = std::nearbyint(e_y.at(from, n / width, n % width) / std::max(static_cast<float>(step_size) * unit, 0.5F) -
                                           static_cast<float>(mean) * unit);
        return static_cast<int>(std::clamp(value, -128.0F, 127.0F));
    };
    std::vector<int> e_evenly, e_singly, e_exact, e_nearest, e_plain;
    for (int c = 0; c < 32; ++c) {
        for (int n = 0; n < plane; ++n) {
            const int from = groups[static_cast<std::size_t>(2 * (n / width % 2) + n % width % 2)] * 32 + c;
            e_evenly.push_back(at(v_indexes, c, n) == skipped || at(v_indexes, c, n) < lowest ? 0 : e_symbol(from, n, at(v_even, 0, n), at(v_means, c, n)));
            e_singly.push_back(e_symbol(from, n, 1 << shift, at(v_means, c, n)));
        }
    }
    std::vector<std::vector<int>> e_updates;
    for (const auto& quarter : quarters) {
        std::vector<int> next;
        for (int c = 0; c < 64; ++c) {
            for (int n = 0; n < plane; ++n) {
                const bool active = quarter[static_cast<std::size_t>(2 * (n / width % 2) + n % width % 2)] == c / 16;
                next.push_back(!active ? (e_updates.empty() ? 0 : at(e_updates[0], c, n))
                               : at(v_indexes_64, c, n) == skipped || (!e_updates.empty() && at(v_indexes_64, c, n) < lowest)
                                   ? 0 : e_symbol(c, n, at(v_steps, c, n), at(v_means_64, c, n)));
            }
        }
        e_updates.push_back(std::move(next));
    }
    // An exact picture from -1/2 to 1/2, or from 0 to 1, with values beyond both.
    const auto drawn_at = [&](int c, int n, int low) { return std::clamp(at(v_drawn, c, n) + low, 0, 1 << shift); };
    for (int n = 0; n < plane; ++n) e_exact.push_back((drawn_at(0, n, 1 << (shift - 1)) * 255 + (1 << (shift - 1))) >> shift);
    for (int c = 1; c < 3; ++c) {
        for (int r = 0; r < height; r += 2) {
            for (int k = 0; k < width; k += 2) {
                int around = 0, above = 0;
                for (const int n : {r * width + k, r * width + k + 1, (r + 1) * width + k, (r + 1) * width + k + 1}) {
                    around += drawn_at(c, n, 1 << (shift - 1));
                    above += drawn_at(c, n, 0);
                }
                e_nearest.push_back((around * 255 + (2 << shift)) >> (shift + 2));
                e_plain.push_back((above * 255 + (2 << shift)) >> (shift + 2));
            }
        }
    }
    std::vector<int> e_whole, e_symbols, e_rows, e_shown, e_colors;
    for (const float value : e_wide.values) e_whole.push_back(static_cast<int>(std::clamp(std::round(value), -128.0F, 127.0F)) * 8);
    for (int c = 0; c < 32; ++c) {
        for (int n = 0; n < plane; ++n) {
            const int from = groups[static_cast<std::size_t>(2 * (n / width % 2) + n % width % 2)] * 32 + c;
            const float by = std::max(static_cast<float>(v_steps[static_cast<std::size_t>(from * plane + n)]) * unit, 0.5F);
            const float value = std::nearbyint(e_y.at(from, n / width, n % width) / by -
                                               static_cast<float>(v_means[static_cast<std::size_t>(c * plane + n)]) * unit);
            e_symbols.push_back(static_cast<int>(std::clamp(value, -128.0F, 127.0F)));
            e_rows.push_back(static_cast<std::int16_t>((e_symbols.back() & 255) << 8 | v_indexes[static_cast<std::size_t>(c * plane + n)]));
        }
    }
    for (int n = 0; n < plane; ++n) e_shown.push_back(static_cast<int>(e_frame.at(0, n / width, n % width) * 255.0F + 0.5F));
    for (int c = 1; c < 3; ++c) {
        for (int r = 0; r < height; r += 2) {
            for (int k = 0; k < width; k += 2) {
                const float sum = e_frame.at(c, r, k) + e_frame.at(c, r, k + 1) + e_frame.at(c, r + 1, k) + e_frame.at(c, r + 1, k + 1);
                e_colors.push_back(static_cast<int>(sum * 0.25F * 255.0F + 0.5F));
            }
        }
    }

    std::vector<int> e_taken, e_scales, e_started;
    for (int c = 0; c < 32; ++c) {
        for (int n = 0; n < plane; ++n) {
            const int from = groups[static_cast<std::size_t>(2 * (n / width % 2) + n % width % 2)] * 32 + c;
            e_taken.push_back(std::clamp(static_cast<int>(std::nearbyint(e_y.at(from, n / width, n % width) * (1 << shift))), least, most));
        }
    }
    for (int c = 0; c < 16; ++c) {
        for (int n = 0; n < plane; ++n) {
            const int from = 16 + thirds[static_cast<std::size_t>(2 * (n / width % 2) + n % width % 2)] * 16 + c;
            const int value = static_cast<int>(std::nearbyint(e_y.at(from, n / width, n % width) * (1 << shift)));
            e_scales.push_back(value <= threshold ? skipped : static_cast<int>(std::count_if(
                bounds.begin(), bounds.end(), [&](std::int32_t bound) { return bound <= value; })));
        }
    }
    const auto is_active = [&](int step_index, int channels, int c, int n) {
        return quarters[static_cast<std::size_t>(step_index)][static_cast<std::size_t>(2 * (n / width % 2) + n % width % 2)] == c / (channels / 4);
    };
    const auto part = [&](int c, int n) { return at(v_indexes, c % 32, n) * (1 << shift) + at(v_means, c % 32, n); };
    for (int c = 0; c < 128; ++c) {
        for (int n = 0; n < plane; ++n) e_started.push_back(is_active(0, 128, c, n) ? part(c, n) : 0);
    }
    auto e_grown = fill(128, height, width, [&](int c, int r, int k) {
        const int n = r * width + k;
        return as_half(static_cast<float>(is_active(1, 128, c, n) ? part(c, n) : at(e_started, c, n)) * unit);
    });
    auto e_scaled = fill(64, height, width, [&](int c, int r, int k) {
        const int n = r * width + k;
        const int value = is_active(1, 64, c, n) ? at(v_indexes_64, c, n) * (1 << shift) + at(v_means_64, c, n) : at(v_fixed, c, n);
        return as_half(static_cast<float>(value) * unit * (static_cast<float>(at(v_steps, c, n)) * unit));
    });
    const Extent cut{height - 1, width - 3};
    auto e_corner = fill(64, cut.height, cut.width, [&](int c, int r, int k) { return e_y.at(c, r, k); });

    const Extent full{height, width}, small{height / 2, width / 2}, big{tall, broad};
    const std::vector<Fp16Tensor> inputs{
        {"luma", 1, full, put(v_luma, 1, std::uint8_t{}, false), false}, {"chroma", 2, small, put(v_chroma, 2, std::uint8_t{}, false), false},
        {"fixed", 64, full, put(v_fixed, 64, int{}, interleaved), interleaved}, {"steps", 64, full, put(v_steps, 64, int{}, interleaved), interleaved},
        {"means", 32, full, put(v_means, 32, int{}, interleaved), interleaved}, {"indexes", 32, full, put(v_indexes, 32, int{}, interleaved), interleaved},
        {"lumas", 2, full, put(v_lumas, 2, std::uint8_t{}, false), false}, {"chromas", 4, small, put(v_chromas, 4, std::uint8_t{}, false), false},
        {"drawn", 3, full, put(v_drawn, 3, int{}, interleaved), interleaved}, {"even", 1, full, put(v_even, 1, int{}, interleaved), interleaved},
        {"single", 1, {1, 1}, put({1 << shift}, 1, int{}, interleaved), interleaved},
        {"means_64", 64, full, put(v_means_64, 64, int{}, interleaved), interleaved},
        {"indexes_64", 64, full, put(v_indexes_64, 64, int{}, interleaved), interleaved},
        {"like", 1, cut, put(std::vector<int>(static_cast<std::size_t>(cut.height * cut.width)), 1, int{}, interleaved), interleaved}};
    const auto room = [&](int channels, Extent extent, std::size_t bytes) {
        void* pointer = nullptr;
        require(cudaMalloc(&pointer, static_cast<std::size_t>(channels * extent.height * extent.width) * bytes) == cudaSuccess, "cudaMalloc");
        return pointer;
    };
    const std::vector<Fp16Tensor> outputs{
        {"frame", 3, full, room(3, full, 2), false}, {"y", 64, full, room(64, full, 2), false}, {"wide", 64, big, room(64, big, 2), false},
        {"whole", 64, big, room(64, big, 4), interleaved}, {"symbols", 32, full, room(32, full, 4), interleaved},
        {"rows", 32, full, room(32, full, 2), false}, {"shown", 1, full, room(1, full, 1), false}, {"colors", 2, small, room(2, small, 1), false},
        {"frames", 6, full, room(6, full, 2), false}, {"shown_2", 2, full, room(2, full, 1), false}, {"colors_2", 4, small, room(4, small, 1), false},
        {"exact", 1, full, room(1, full, 1), false}, {"nearest", 2, small, room(2, small, 1), false}, {"plain", 2, small, room(2, small, 1), false},
        {"evenly", 32, full, room(32, full, 4), interleaved}, {"singly", 32, full, room(32, full, 4), interleaved},
        {"before", 64, full, room(64, full, 4), interleaved}, {"after", 64, full, room(64, full, 4), interleaved},
        {"taken", 32, full, room(32, full, 4), interleaved}, {"scales", 16, full, room(16, full, 4), interleaved},
        {"started", 128, full, room(128, full, 4), interleaved}, {"grown", 128, full, room(128, full, 2), false},
        {"scaled", 64, full, room(64, full, 2), false}, {"corner", 64, cut, room(64, cut, 2), false}};
    auto status = created.value()->run(created.value()->programs()[0], inputs, outputs);
    require(static_cast<bool>(status), (status ? "" : status.error().describe()) + size);
    require(cudaStreamSynchronize(stream) == cudaSuccess, "edges" + size);
    compare(outputs[0].data, plane, e_frame, 0.0F, "picture" + size);
    compare(outputs[1].data, plane, e_y, 0.0F, "real" + size);
    compare(outputs[2].data, tall * broad, e_wide, 0.0F, "pad" + size);
    same(outputs[3].data, e_whole, 64, int{}, interleaved, "round");
    same(outputs[4].data, e_symbols, 32, int{}, interleaved, "choose");
    same(outputs[5].data, e_rows, 32, std::int16_t{}, false, "rows");
    same(outputs[6].data, e_shown, 1, std::uint8_t{}, false, "bytes of the luma");
    same(outputs[7].data, e_colors, 2, std::uint8_t{}, false, "bytes of the chroma");
    compare(outputs[8].data, plane, e_frames, 0.0F, "two pictures" + size);
    same(outputs[9].data, v_lumas, 2, std::uint8_t{}, false, "bytes of two lumas");  // there and back
    same(outputs[10].data, v_chromas, 4, std::uint8_t{}, false, "bytes of two chromas");
    same(outputs[11].data, e_exact, 1, std::uint8_t{}, false, "exact bytes of the luma");
    same(outputs[12].data, e_nearest, 2, std::uint8_t{}, false, "exact bytes of the chroma");
    same(outputs[13].data, e_plain, 2, std::uint8_t{}, false, "exact bytes of the chroma from 0 to 1");
    same(outputs[14].data, e_evenly, 32, int{}, interleaved, "choose with a step per position");
    same(outputs[15].data, e_singly, 32, int{}, interleaved, "choose with one step");
    same(outputs[16].data, e_updates[0], 64, int{}, interleaved, "update");
    same(outputs[17].data, e_updates[1], 64, int{}, interleaved, "second update");
    same(outputs[18].data, e_taken, 32, int{}, interleaved, "fixed");
    same(outputs[19].data, e_scales, 16, int{}, interleaved, "index");
    same(outputs[20].data, e_started, 128, int{}, interleaved, "restore");
    compare(outputs[21].data, plane, e_grown, 0.0F, "restore of a part" + size);
    compare(outputs[22].data, plane, e_scaled, 0.0F, "restore with steps" + size);
    compare(outputs[23].data, cut.height * cut.width, e_corner, 0.0F, "crop" + size);
    require(!created.value()->run(created.value()->programs()[0], inputs, std::vector{outputs[21]}),
            "accepted integers inside a program without memory for them");

    // The host's bytes, with and without a sign.
    std::vector<int> bytes;
    for (const int value : e_symbols) bytes.push_back(value & 255);
    auto* packed = static_cast<std::uint8_t*>(room(32, full, 1));
    auto* unpacked = static_cast<std::int32_t*>(room(32, full, 4));
    const fx::Values from{static_cast<std::int32_t*>(outputs[4].data), interleaved ? 32 : 1, interleaved ? 1 : plane};
    const fx::Values into{unpacked, 1, plane};
    require(ops::narrow(from, 32, height, width, packed, stream) == cudaSuccess && cudaStreamSynchronize(stream) == cudaSuccess, "narrow");
    same(packed, bytes, 32, std::uint8_t{}, false, "narrow");
    for (const bool with_sign : {true, false}) {
        require(ops::widen(packed, with_sign, 32, height, width, into, stream) == cudaSuccess &&
                    cudaStreamSynchronize(stream) == cudaSuccess, "widen");
        same(unpacked, with_sign ? e_symbols : bytes, 32, int{}, false, "widen");
    }
    cudaFree(packed);
    cudaFree(unpacked);
    for (const auto* list : {&inputs, &outputs}) {
        for (const auto& t : *list) cudaFree(t.data);
    }
    created.value().reset();
    cudaStreamDestroy(stream);
}

}  // namespace

int main() {
    steps(8, 16);
    steps(7, 5);  // no size here is a multiple of 8
    steps(34, 40);
    programs(8, 16);
    programs(7, 5);
    halves(8, 16);
    halves(7, 5);
    halves(34, 46);
    edges(8, 16, false);
    edges(34, 46, false);
    edges(34, 46, true);
    std::cout << "FP16 step tests passed\n";
}
