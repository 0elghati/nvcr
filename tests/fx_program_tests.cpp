// nvcr.fx-program.v1: loading, the spec's load-time refusals, the data digest
// and running a small program through the CPU reference.
#include "common/sha256.hpp"
#include "deterministic/fx_program.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

namespace fx = nvcr::deterministic::fx;
namespace fs = std::filesystem;

int failures = 0;

void expect(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

struct Data final {
    std::string bytes;

    template <typename T>
    std::string add(const std::vector<T>& values) {
        const auto offset = bytes.size();
        bytes.append(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(T));
        return "[" + std::to_string(offset) + ", " + std::to_string(values.size()) + "]";
    }
};

// x (1 channel) -> im2col 3x3 -> cols (9) -> gemm (centre weight w, 2 rows summed) -> y (1)
//   -> pixel_shuffle check: z = pixel_unshuffle(pixel_shuffle(q)) for q (4 channels).
void write_program(const fs::path& dir, std::int16_t weight, std::int32_t shift) {
    Data data;
    std::vector<std::int16_t> w(18, 0);
    w[4] = weight;
    w[13] = 1;
    const auto weights = data.add(w);
    const auto bias = data.add(std::vector<std::int64_t>{0, 0});
    const auto shifts = data.add(std::vector<std::int32_t>{shift, shift});
    const auto dc = data.add(std::vector<std::int16_t>{7, 7, 7});
    std::ofstream(dir / "t.fxw", std::ios::binary) << data.bytes;
    auto digest = nvcr::detail::sha256_file(dir / "t.fxw", "test");
    std::ofstream(dir / "t.fxprog.json") << R"({"format": "nvcr.fx-program.v1", "profile": "nvcr.fx.v1", "fa": 14,
 "data": {"file": "t.fxw", "sha256": ")" << digest.value() << R"("},
 "tensors": [{"name": "x", "channels": 1}, {"name": "cols", "channels": 9}, {"name": "y", "channels": 1},
             {"name": "q", "channels": 4}, {"name": "up", "channels": 1}, {"name": "z", "channels": 4}],
 "inputs": [0, 3], "outputs": [2, 5],
 "delta_tables": [{"h": 2, "shift": 1, "dc": )" << dc << R"(}],
 "nodes": [
  {"op": "im2col", "inputs": [0], "output": 1, "kernel": 3, "stride": 1},
  {"op": "gemm", "inputs": [1], "output": 2, "in_channels": 9, "out_channels": 2, "group": 2, "input_shift": 0,
   "delta_table": 0, "weights": )" << weights << R"(, "bias": )" << bias << R"(, "shift": )" << shifts << R"(},
  {"op": "pixel_shuffle", "inputs": [3], "output": 4, "factor": 2},
  {"op": "pixel_unshuffle", "inputs": [4], "output": 5, "factor": 2}
 ]})";
}

void runs() {
    const auto dir = fs::temp_directory_path() / "nvcr_fx_program_tests";
    fs::create_directories(dir);
    write_program(dir, 2, 1);
    auto program = fx::load_program(dir, "t");
    expect(program.has_value(), "a valid program loads");
    if (!program) {
        std::cerr << program.error().describe() << '\n';
        return;
    }
    // x = 5 on a 1x1 image: row 0 = rsr(2 * 5, 1) = 5 and row 1 = rsr(5, 1) = 3, both above
    // the delta table's h = 2, so the activation keeps them; the group sums them to 8.
    const fx::Tensor x{1, 1, 1, {5}};
    const fx::Tensor q{4, 1, 1, {1, 2, 3, 4}};
    const fx::Tensor inputs[] = {x, q};
    auto outputs = fx::run(program.value(), inputs);
    expect(outputs && outputs.value()[0].values == std::vector<std::int32_t>{8}, "im2col, gemm and grouping");
    expect(outputs && outputs.value()[1].values == q.values, "pixel_unshuffle undoes pixel_shuffle");

    const fx::Tensor big{1, 1, 1, {(1 << 30) + 1}};
    const fx::Tensor bad_inputs[] = {big, q};
    expect(!fx::run(program.value(), bad_inputs), "an input above 2^30 fails the stage");

    auto digest = fx::program_digest(dir, "t");
    write_program(dir, 3, 1);
    auto changed = fx::program_digest(dir, "t");
    expect(digest && changed && digest.value() != changed.value(), "the digest covers the weights");

    write_program(dir, 32640, 1);
    expect(!fx::load_program(dir, "t"), "a gemm weight above two digits is refused");
    write_program(dir, 2, 32);
    expect(!fx::load_program(dir, "t"), "a shift of 32 is refused");

    write_program(dir, 2, 1);
    std::ofstream(dir / "t.fxw", std::ios::binary | std::ios::app) << 'x';
    auto tampered = fx::load_program(dir, "t");
    expect(!tampered && tampered.error().code() == nvcr::ErrorCode::digest_mismatch,
           "a changed data file is refused");
    fs::remove_all(dir);
}

constexpr float sixteenth = 1.0F / 65279.0F, center = 32512.0F * sixteenth;  // of a wide number, whose range is 0 ... 1

struct Small final {
    std::string profile = "nvcr.fx.v2", kept = "wide";
    std::size_t ratios = 1;
    float factor = 1;
};

// x (int32) -> wide -> gemm8 with an activation, 2 rows summed -> bytes -> depthwise8 -> gemm8 plus the wide numbers -> y (int32).
void write_small(const fs::path& dir, const Small& what) {
    Data data;
    const auto one = data.add(std::vector<float>{1}), zero = data.add(std::vector<float>{0});
    const auto both = data.add(std::vector<float>{what.factor, 1}), minus = data.add(std::vector<float>{-12582912, -12582912});
    const auto rows = data.add(std::vector<std::int8_t>{1, 1}), kernel = data.add(std::vector<std::int8_t>{0, 0, 0, 0, 1, 0, 0, 0, 0});
    const auto slope = data.add(std::vector<float>{0}), scale = data.add(std::vector<float>{0.015625F});
    const auto part = data.add(std::vector<float>{0.0078125F}), middle = data.add(std::vector<float>{-98304 + 0.5F});
    const auto edge = data.add(std::vector<std::int8_t>{0}), tap = data.add(std::vector<std::int8_t>{1});
    const auto part_of_wide = data.add(std::vector<float>{sixteenth}), middle_of_wide = data.add(std::vector<float>{center});
    const auto less = data.add(std::vector<float>{center - 12582912 * sixteenth});
    const auto ratio = data.add(std::vector<float>(what.ratios, sixteenth));
    std::ofstream(dir / "s.fxw", std::ios::binary) << data.bytes;
    auto digest = nvcr::detail::sha256_file(dir / "s.fxw", "test");
    std::ofstream(dir / "s.fxprog.json") << R"({"format": "nvcr.fx-program.v1", "profile": ")" << what.profile << R"(", "fa": 14,
 "data": {"file": "s.fxw", "sha256": ")" << digest.value() << R"("},
 "tensors": [{"name": "x", "channels": 1}, {"name": "w", "channels": 1, "type": ")" << what.kept << R"("},
             {"name": "t", "channels": 1, "type": "byte"}, {"name": "d", "channels": 1, "type": "byte"},
             {"name": "o", "channels": 1, "type": "wide"}, {"name": "y", "channels": 1}],
 "inputs": [0], "outputs": [5], "delta_tables": [],
 "nodes": [
  {"op": "rescale", "inputs": [0], "output": 1, "factor": )" << part_of_wide << R"(, "constant": )" << middle_of_wide << R"(},
  {"op": "gemm8", "inputs": [1], "output": 2, "in_channels": 1, "out_channels": 2, "group": 2, "weights": )" << rows
        << R"(, "factor": )" << both << R"(, "constant": )" << minus << R"(, "slope": )" << slope << R"(, "scale": )" << scale
        << R"(, "offset": )" << zero << R"(},
  {"op": "depthwise8", "inputs": [2], "output": 3, "weights": )" << kernel << R"(, "factor": )" << part << R"(, "constant": )"
        << middle << R"(, "outside": )" << edge << R"(},
  {"op": "gemm8", "inputs": [3, 1], "output": 4, "in_channels": 1, "out_channels": 1, "group": 1, "weights": )" << tap
        << R"(, "factor": )" << part_of_wide << R"(, "constant": )" << less << R"(, "ratio": )" << ratio << R"(},
  {"op": "rescale", "inputs": [4], "output": 5, "factor": )" << one << R"(, "constant": )" << zero << R"(}
 ]})";
}

void small_numbers() {
    const auto dir = fs::temp_directory_path() / "nvcr_fx_program_tests_v2";
    fs::create_directories(dir);
    write_small(dir, {});
    auto program = fx::load_program(dir, "s");
    expect(program.has_value(), "a program on bytes loads");
    if (!program) {
        std::cerr << program.error().describe() << '\n';
        return;
    }
    // 5000 is 312 wide units, read as 19: two rows give 38 / 64, which is byte 23, and the filter makes 23 / 128 + 1/2 = byte 45.
    // 16 * 312 + 45 sixteenths are 314 wide units.
    const fx::Tensor x{1, 1, 1, {5000}};
    auto y = fx::run(program.value(), {&x, 1});
    expect(y && y.value()[0].values == std::vector<std::int32_t>{16 * 314}, "bytes and wide numbers between int32 tensors");
    const auto refused = [&](const Small& what, const char* message) {
        write_small(dir, what);
        expect(!fx::load_program(dir, "s"), message);
    };
    expect(!fx::load_program(dir, "s", "nvcr.fx.v1"), "a program for nvcr.fx.v2 is refused under nvcr.fx.v1");
    refused({.profile = "nvcr.fx.v1"}, "nvcr.fx.v1 has no operations on bytes");
    refused({.kept = "int32"}, "gemm8 does not multiply int32 numbers");
    refused({.kept = "byte"}, "only wide numbers are added to a sum");
    refused({.kept = "half"}, "an unknown type is refused");
    refused({.ratios = 2}, "a ratio per row and added tensor");
    refused({.factor = 2.0e9F}, "a factor that could overflow is refused");
    fs::remove_all(dir);
}

struct Pictures final {
    int factor = 4;
    std::vector<std::int32_t> starts{0, 16};
    std::string type = "byte";
    int halves = 32;
    std::string last = "wide";
};

// x, two pictures, -> bytes -> the same pictures y; and those bytes together with themselves; and a last layer.
void write_pictures(const fs::path& dir, const Pictures& what) {
    Data data;
    const auto starts = data.add(what.starts);
    const auto one = data.add(std::vector<float>(32, 1)), zero = data.add(std::vector<float>(32, 0));
    const auto rows = data.add(std::vector<std::int8_t>(32 * 32, 0));
    std::ofstream(dir / "p.fxw", std::ios::binary) << data.bytes;
    auto digest = nvcr::detail::sha256_file(dir / "p.fxw", "test");
    std::ofstream(dir / "p.fxprog.json") << R"({"format": "nvcr.fx-program.v1", "profile": "nvcr.fx.v2", "fa": 14,
 "data": {"file": "p.fxw", "sha256": ")" << digest.value() << R"("},
 "tensors": [{"name": "x", "channels": 2}, {"name": "b", "channels": 32, "type": ")" << what.type << R"("}, {"name": "y", "channels": 2},
             {"name": "h", "channels": )" << what.halves << R"(, "type": "byte"},
             {"name": "t", "channels": )" << what.halves + 32 << R"(, "type": "byte"},
             {"name": "w", "channels": 32, "type": ")" << what.last << R"("}, {"name": "l", "channels": 32, "type": "byte"}],
 "inputs": [0], "outputs": [2], "delta_tables": [],
 "nodes": [
  {"op": "from_pixels", "inputs": [0], "output": 1, "factor": )" << what.factor << R"(},
  {"op": "pixels", "inputs": [1], "output": 2, "factor": 4, "starts": )" << starts << R"(},
  {"op": "concat", "inputs": [3, 1], "output": 4},
  {"op": "gemm8", "inputs": [5], "output": 6, "in_channels": 32, "out_channels": 32, "group": 1, "weights": )" << rows
        << R"(, "factor": )" << one << R"(, "constant": )" << zero << R"(}
 ]})";
}

void pictures() {
    const auto dir = fs::temp_directory_path() / "nvcr_fx_program_tests_pictures";
    fs::create_directories(dir);
    write_pictures(dir, {});
    auto program = fx::load_program(dir, "p");
    expect(program.has_value(), "a program on pictures loads");
    if (!program) {
        std::cerr << program.error().describe() << '\n';
        return;
    }
    program.value().nodes.resize(2);  // the others only have to load
    fx::Tensor x{2, 4, 8, {}};
    for (int i = 0; i < 64; ++i) x.values.push_back(4 * i);
    auto y = fx::run(program.value(), {&x, 1});
    expect(y && y.value()[0].values == x.values, "pictures become bytes and pictures again");
    x.height = 2;
    x.width = 16;
    expect(!fx::run(program.value(), {&x, 1}), "a picture with less than a whole cell");
    const auto refused = [&](const Pictures& what, const char* message) {
        write_pictures(dir, what);
        expect(!fx::load_program(dir, "p"), message);
    };
    refused({.factor = 8}, "a picture's cells are its channels");
    refused({.starts = {0, 8}}, "a picture starts at a line of channels");
    refused({.starts = {0, 32}}, "a picture ends within the channels");
    refused({.starts = {0}}, "a picture for every start");
    refused({.type = "wide"}, "pictures are made of bytes");
    refused({.halves = 16}, "bytes are put together in groups of 32 channels");
    refused({.last = "byte"}, "a last layer reads wide numbers");
    fs::remove_all(dir);
}

struct Moves final {
    std::string op = "concat", inputs = "[1, 1]", type = "byte";
    int channels = 64;
    std::vector<std::int32_t> outside{};
};

// x -> wide, and one node that makes `y` of it and says so to the caller.
void write_moves(const fs::path& dir, const Moves& what) {
    Data data;
    const auto part = data.add(std::vector<float>(32, sixteenth)), middle = data.add(std::vector<float>(32, center));
    const auto pair = data.add(std::vector<float>{1, 2}), rows = data.add(std::vector<std::int8_t>(32, 1));
    const auto outside = data.add(what.outside);
    std::ofstream(dir / "m.fxw", std::ios::binary) << data.bytes;
    auto digest = nvcr::detail::sha256_file(dir / "m.fxw", "test");
    std::ofstream(dir / "m.fxprog.json") << R"({"format": "nvcr.fx-program.v1", "profile": "nvcr.fx.v2", "fa": 14,
 "data": {"file": "m.fxw", "sha256": ")" << digest.value() << R"("},
 "tensors": [{"name": "x", "channels": 32}, {"name": "w", "channels": 32, "type": "wide"},
             {"name": "y", "channels": )" << what.channels << R"(, "type": ")" << what.type << R"("}, {"name": "qp", "channels": 1}],
 "inputs": [0, 3], "outputs": [2], "delta_tables": [],
 "nodes": [
  {"op": "rescale", "inputs": [0], "output": 1, "factor": )" << part << R"(, "constant": )" << middle << R"(},
  {"op": ")" << what.op << R"(", "inputs": )" << what.inputs << R"(, "output": 2, "in_channels": 32, "out_channels": 1, "group": 1,
   "weights": )" << rows << R"(, "factor": )" << pair << R"(, "constant": )" << pair << R"(, "kernel": 3, "stride": 1,
   "outside": )" << outside << R"(}
 ]})";
}

void moves() {
    const auto dir = fs::temp_directory_path() / "nvcr_fx_program_tests_moves";
    fs::create_directories(dir);
    fx::Tensor x{32, 1, 1, {}};
    for (int c = 0; c < 32; ++c) x.values.push_back(16 * (17 * c - 200));  // the wide numbers 17 c - 200
    const auto made = [&](const Moves& what, int qp) -> std::vector<std::int32_t> {
        write_moves(dir, what);
        auto program = fx::load_program(dir, "m");
        expect(program.has_value(), (what.op + " of packed tensors loads").c_str());
        if (!program) return {};
        const fx::Tensor inputs[]{x, {1, 1, 1, {qp}}};
        auto y = fx::run(program.value(), inputs);
        return y ? y.value()[0].values : std::vector<std::int32_t>{};
    };
    const auto refused = [&](const Moves& what, const char* message) {
        write_moves(dir, what);
        expect(!fx::load_program(dir, "m"), message);
    };
    auto y = made({}, 0);
    expect(y.size() == 64U && y[0] == -13 && y[32] == -13 && y[63] == 20, "the upper bytes of wide numbers, twice");
    y = made({.type = "wide"}, 0);
    expect(y.size() == 64U && y[0] == -200 && y[63] == 327, "wide numbers side by side");
    refused({.type = "int32"}, "numbers of different types do not lie side by side");
    std::vector<std::int32_t> outside(32, 9);
    y = made({"im2col", "[1]", "wide", 288, outside}, 0);
    expect(y.size() == 288U && y[3] == 9 && y[4] == -200 && y[13] == -183, "a cell of 3x3 with what lies around the picture");
    outside.back() = 5000;
    refused({"im2col", "[1]", "wide", 288, outside}, "what lies around the picture is a wide number too");
    refused({"im2col", "[1]", "wide", 288, {9}}, "it has a number for every channel");
    // The sum of 17 c - 200 is 2032.
    expect(made({"gemm8", "[1, 3]", "int32", 1, {}}, 0) == std::vector{2033}, "the first set of factors");
    expect(made({"gemm8", "[1, 3]", "int32", 1, {}}, 1) == std::vector{4066}, "the second set of factors");
    expect(made({"gemm8", "[1, 3]", "int32", 1, {}}, 2).empty(), "no third one");
    refused({"gemm8", "[1, 3]", "wide", 1, {}}, "only a last layer has several sets");
    refused({"gemm8", "[1, 1]", "int32", 1, {}}, "a last layer adds nothing");
    fs::remove_all(dir);
}

// x -> a -> (b, a + b = c) -> d, and a -> side: a run to d can stop at a and at c, and a run to `side` at a.
void stops() {
    fx::Program program;
    program.tensor_names = {"x", "a", "b", "c", "side", "d"};
    program.tensor_channels.assign(6, 1);
    program.inputs = {0};
    const auto add = [&](fx::Op op, std::vector<std::size_t> inputs, std::size_t output) {
        fx::Node node;
        node.op = op;
        node.inputs = std::move(inputs);
        node.output = output;
        program.nodes.push_back(std::move(node));
    };
    add(fx::Op::clamp, {0}, 1);
    add(fx::Op::clamp, {1}, 2);
    add(fx::Op::clamp, {1}, 4);
    add(fx::Op::add, {1, 2}, 3);
    add(fx::Op::clamp, {3}, 5);
    expect(fx::waypoints(program, 5) == std::vector<std::size_t>{1, 3}, "waypoints skip what a branch still needs");
    expect(fx::waypoints(program, 4) == std::vector<std::size_t>{1}, "waypoints ignore nodes the output does not need");
    expect(fx::waypoints(program, 1).empty(), "nothing lies before the first tensor");
}

}  // namespace

int main() {
    runs();
    small_numbers();
    pictures();
    moves();
    stops();
    if (failures == 0) std::cout << "nvcr.fx-program.v1 tests passed\n";
    return failures == 0 ? 0 : 1;
}
