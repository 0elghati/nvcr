// The GPU steps of FP16 programs that are not matrix products, against plain loops, and what the
// executor does with parts of a program and with sizes its kernels cannot take.

#include "provider/cuda/fp16_executor.hpp"
#include "provider/cuda/fp16_ops.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <string>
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
    pack.data.resize(64);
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

}  // namespace

int main() {
    steps(8, 16);
    steps(7, 5);  // no size here is a multiple of 8
    steps(34, 40);
    programs(8, 16);
    programs(7, 5);
    std::cout << "FP16 step tests passed\n";
}
