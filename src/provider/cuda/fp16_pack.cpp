#include "fp16_pack.hpp"

#include "../../common/json.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <map>
#include <optional>

namespace nvcr::cuda {
namespace {

constexpr std::string_view subsystem = "cuda.fp16";
constexpr std::string_view magic = "NVCRF16\n";
// Older versions have fewer steps and fields. What they have means the same.
constexpr std::array<std::string_view, 4> formats{"nvcr.fp16-pack.v1", "nvcr.fp16-pack.v2", "nvcr.fp16-pack.v3",
                                                  "nvcr.fp16-pack.v4"};
constexpr std::int64_t max_channels = 1 << 16;
constexpr std::uint64_t max_header_bytes = 64ULL << 20U;
using Json = detail::json::Value;
using Op = Fp16Step::Op;

Error invalid(std::string message) {
    return Error(ErrorCode::invalid_argument, "FP16 pack: " + std::move(message), std::string(subsystem));
}

// Collects the first problem, so a program reads as a list of fields.
class Reader final {
public:
    explicit Reader(std::size_t data_bytes) : data_bytes_(data_bytes) {}

    [[nodiscard]] bool ok() const noexcept { return !problem_; }
    [[nodiscard]] Error error() const { return *problem_; }
    void fail(std::string message) {
        if (!problem_) problem_ = invalid(std::move(message));
    }
    void require(bool condition, const char* message) {
        if (!condition) fail(message);
    }

    const Json* field(const Json& object, std::string_view key) {
        const auto* value = object.find(key);
        if (value == nullptr) fail("missing field '" + std::string(key) + "'");
        return value;
    }
    std::int64_t integer(const Json* value, std::int64_t low, std::int64_t high) {
        if (value == nullptr || !value->integer_value || *value->integer_value < low || *value->integer_value > high) {
            fail("a number is missing or out of range");
            return low;
        }
        return *value->integer_value;
    }
    std::int64_t integer(const Json& object, std::string_view key, std::int64_t low, std::int64_t high) {
        return integer(field(object, key), low, high);
    }
    // A number that packs may leave out.
    std::int64_t integer(const Json& object, std::string_view key, std::int64_t low, std::int64_t high, std::int64_t otherwise) {
        return object.find(key) == nullptr ? otherwise : integer(object, key, low, high);
    }
    bool flag(const Json& object, std::string_view key) { return integer(object, key, 0, 1) != 0; }
    // A flag that packs may leave out.
    bool flag(const Json& object, std::string_view key, bool otherwise) {
        return object.find(key) == nullptr ? otherwise : flag(object, key);
    }
    std::string text(const Json& object, std::string_view key) {
        const auto* value = field(object, key);
        if (value == nullptr || value->string_value.empty()) {
            fail("field '" + std::string(key) + "' must be a name");
            return {};
        }
        return value->string_value;
    }
    const std::vector<Json>& array(const Json& object, std::string_view key) {
        static const std::vector<Json> none;
        const auto* value = field(object, key);
        if (value == nullptr || value->kind != Json::Kind::array) {
            fail("field '" + std::string(key) + "' must be a list");
            return none;
        }
        return value->array_value;
    }
    std::vector<std::size_t> indexes(const Json& object, std::string_view key, std::size_t count) {
        std::vector<std::size_t> out;
        for (const auto& item : array(object, key)) {
            out.push_back(static_cast<std::size_t>(integer(&item, 0, static_cast<std::int64_t>(count) - 1)));
        }
        return out;
    }
    // Reads [offset, bytes]. The kernels assume 16-byte aligned data.
    std::pair<std::size_t, std::size_t> blob(const Json& object, std::string_view key) {
        const auto& range = array(object, key);
        if (range.size() != 2U) {
            fail("field '" + std::string(key) + "' must be [offset, bytes]");
            return {};
        }
        const auto limit = static_cast<std::int64_t>(data_bytes_);
        const auto offset = static_cast<std::size_t>(integer(&range[0], 0, limit));
        const auto bytes = static_cast<std::size_t>(integer(&range[1], 1, limit));
        require(offset % 16U == 0 && bytes <= data_bytes_ - offset, "data lies outside the file");
        return {offset, bytes};
    }
    // The same for `count` half-precision values.
    std::size_t halves(const Json& object, std::string_view key, std::size_t count) {
        const auto [offset, bytes] = blob(object, key);
        require(bytes == count * 2U, "a layer has the wrong number of values");
        return offset;
    }

private:
    std::size_t data_bytes_{0};
    std::optional<Error> problem_;
};

const std::map<std::string, Op, std::less<>> op_names{
    {"conv", Op::conv}, {"block", Op::block}, {"unfold", Op::unfold}, {"shuffle", Op::shuffle},
    {"unshuffle", Op::unshuffle}, {"scale", Op::scale}, {"concat", Op::concat}, {"picture", Op::picture},
    {"real", Op::real}, {"bytes", Op::bytes}, {"pad", Op::pad}, {"round", Op::round}, {"choose", Op::choose},
    {"update", Op::update}, {"rows", Op::rows}, {"fixed", Op::fixed}, {"index", Op::index}, {"restore", Op::restore},
    {"crop", Op::crop},
};

const std::map<std::string, Fp16Type, std::less<>> type_names{
    {"half", Fp16Type::half}, {"int32", Fp16Type::int32}, {"uint8", Fp16Type::uint8}, {"int16", Fp16Type::int16},
};

// The types of a step's inputs and of its output. A step of halves can have any number of inputs.
struct Signature final {
    std::vector<Fp16Type> inputs;
    Fp16Type output{Fp16Type::half};
    std::size_t optional{0};  // of the last inputs
};
Signature signature(Op op) {
    using enum Fp16Type;
    switch (op) {
    case Op::picture: return {{uint8, uint8}, half};
    case Op::real: return {{int32}, half};
    case Op::bytes: return {{half}, uint8};
    case Op::round: return {{half}, int32};
    case Op::choose: return {{half, int32, int32, int32}, int32, 1};
    case Op::update: return {{half, int32, int32, int32, int32}, int32, 1};
    case Op::rows: return {{int32, int32}, int16};
    case Op::fixed:
    case Op::index: return {{half}, int32};
    case Op::restore: return {{int32, int32, int32, int32}, half, 2};  // or int32
    case Op::crop: return {{half, int32}, half};
    default: return {};
    }
}

Fp16Layer read_layer(Reader& read, const Json& json, std::size_t rows, std::size_t columns) {
    Fp16Layer layer;
    layer.weights = read.halves(json, "weights", rows * columns);
    layer.bias = read.halves(json, "bias", rows);
    return layer;
}

Fp16Layer read_product(Reader& read, const Json& json, std::size_t rows, std::size_t columns, std::size_t kernels) {
    auto layer = read_layer(read, json, rows, columns);
    layer.kernel = static_cast<int>(read.integer(json, "kernel", 0, static_cast<std::int64_t>(kernels) - 1));
    return layer;
}

int read_factor(Reader& read, const Json& json) {
    const auto factor = static_cast<int>(read.integer(json, "factor", 2, 8));
    read.require(factor == 2 || factor == 8, "a shuffle's factor must be 2 or 8");
    return factor;
}

// The active channel group for each parity, below `count`.
void read_groups(Reader& read, const Json& json, std::int64_t count, Fp16Step& step) {
    const auto& groups = read.array(json, "groups");
    read.require(groups.size() == step.groups.size(), "a choice needs a group for each parity");
    for (std::size_t index = 0; index < std::min(groups.size(), step.groups.size()); ++index) {
        step.groups[index] = static_cast<int>(read.integer(&groups[index], 0, std::max<std::int64_t>(count, 1) - 1));
    }
}

Fp16Step read_step(Reader& read, const Json& json, const Fp16Program& program, std::size_t kernels) {
    Fp16Step step;
    const auto tensors = program.channels.size();
    const auto op = op_names.find(read.text(json, "op"));
    step.inputs = read.indexes(json, "inputs", tensors);
    step.output = static_cast<std::size_t>(read.integer(json, "output", 0, static_cast<std::int64_t>(tensors) - 1));
    if (!read.ok() || op == op_names.end() || step.inputs.empty()) {  // a bad index reads as 0, which may not exist
        read.fail("a step has no inputs or an unknown op");
        return step;
    }
    step.op = op->second;
    if (step.op == Op::conv || step.op == Op::block) step.scaled = read.flag(json, "scaled");
    const auto types = signature(step.op);
    const auto parts = step.inputs.size() - (step.scaled || step.op == Op::scale ? 1U : 0U);
    const auto most = step.op == Op::concat ? step.inputs.size() : step.op == Op::conv ? 2U
                                            : std::max<std::size_t>(1U, types.inputs.size());
    read.require(parts >= std::max<std::size_t>(1U, types.inputs.size() - types.optional) && parts <= most,
                 "a step has the wrong number of inputs");
    if (!read.ok()) return step;
    const bool whole = step.op == Op::bytes && program.types[step.inputs[0]] == Fp16Type::int32;  // a picture of integers
    for (std::size_t index = 0; index < step.inputs.size(); ++index) {
        read.require(whole || program.types[step.inputs[index]] ==
                         (index < types.inputs.size() ? types.inputs[index] : Fp16Type::half),
                     "a step reads a tensor of the wrong type");
    }
    read.require(program.types[step.output] == types.output ||
                     (step.op == Op::restore && program.types[step.output] == Fp16Type::int32), "a step writes a tensor of the wrong type");
    std::int64_t in = 0;
    for (std::size_t index = 0; index < parts; ++index) in += program.channels[step.inputs[index]];
    const std::int64_t out = program.channels[step.output];
    if (step.scaled || step.op == Op::scale) {
        const auto id = step.inputs.back();
        read.require(program.channels[id] == out, "a scale has the wrong number of channels");
        read.require(std::find(program.inputs.begin(), program.inputs.end(), id) != program.inputs.end(),
                     "a scale must be an input of the program");
    }
    const auto rows = static_cast<std::size_t>(out);
    switch (step.op) {
    case Op::conv:
        step.layers.push_back(read_product(read, json, rows, static_cast<std::size_t>(in), kernels));
        break;
    case Op::block: {
        read.require(in == out, "a block changes the number of channels");
        step.inner = static_cast<int>(read.integer(json, "inner", 1, max_channels));
        step.hidden = static_cast<int>(read.integer(json, "hidden", 1, max_channels));
        step.chunks = static_cast<int>(read.integer(json, "chunks", 2, 4));
        read.require(step.chunks != 3, "a block adds up two or four groups");
        const auto inner = static_cast<std::size_t>(step.inner);
        const auto hidden = static_cast<std::size_t>(step.hidden);
        const auto& layers = read.array(json, "layers");
        if (layers.size() != 5U) {
            read.fail("a block needs five layers");
            break;
        }
        const std::size_t sizes[5][2] = {
            {inner, rows}, {inner, 9}, {rows, inner}, {hidden * static_cast<std::size_t>(step.chunks), rows}, {rows, hidden}};
        for (std::size_t index = 0; index < 5U; ++index) {
            step.layers.push_back(index == 1U ? read_layer(read, layers[index], sizes[index][0], sizes[index][1])
                                              : read_product(read, layers[index], sizes[index][0], sizes[index][1], kernels));
        }
        break;
    }
    case Op::unfold:
        step.kernel = static_cast<int>(read.integer(json, "kernel", 2, 3));
        step.stride = static_cast<int>(read.integer(json, "stride", 1, 4));
        step.padding = static_cast<int>(read.integer(json, "padding", 0, 3));
        read.require(out == in * step.kernel * step.kernel, "an unfold has the wrong number of channels");
        break;
    case Op::shuffle:
        step.factor = read_factor(read, json);
        step.clamped = read.flag(json, "clamped");
        read.require(in == out * step.factor * step.factor, "a shuffle has the wrong number of channels");
        break;
    case Op::unshuffle:
        step.factor = read_factor(read, json);
        read.require(out == in * step.factor * step.factor, "an unshuffle has the wrong number of channels");
        break;
    case Op::scale:
        read.require(in == out, "a scale changes the number of channels");
        break;
    case Op::concat:
        read.require(in == out, "a concat has the wrong number of channels");
        break;
    case Op::picture:
        step.centered = read.flag(json, "centered", false);
        read.require(in == out && 3 * program.channels[step.inputs[0]] == out, "a picture has one luma and two chroma channels");
        break;
    case Op::bytes:
        step.first = static_cast<int>(read.integer(json, "first", 0, 2));
        step.factor = static_cast<int>(read.integer(json, "factor", 1, 2));
        step.centered = read.flag(json, "centered", false);
        if (whole) step.shift = static_cast<int>(read.integer(json, "shift", 1, 20));
        read.require(in % 3 == 0 && 3 * out % in == 0 && step.first + 3 * out / in <= 3, "bytes of channels that do not exist");
        break;
    case Op::pad:
        step.factor = static_cast<int>(read.integer(json, "factor", 1, 64));
        read.require(in == out, "a pad changes the number of channels");
        break;
    case Op::real:
    case Op::round:
        step.shift = static_cast<int>(read.integer(json, "shift", 0, 24));
        read.require(in == out, "a conversion changes the number of channels");
        break;
    case Op::update:
    case Op::choose: {
        step.shift = static_cast<int>(read.integer(json, "shift", 0, 24));
        const bool every = step.op == Op::update;  // channel is written, not one group's worth
        const std::int64_t values = program.channels[step.inputs[0]];
        const std::int64_t count = every ? 4 : values / std::max<std::int64_t>(out, 1);
        if (parts > 3U) step.skipped = static_cast<int>(read.integer(json, "skipped", 0, 255));
        read_groups(read, json, count, step);
        read.require(every ? out % 4 == 0 && values == out : values == count * out, "a choice has the wrong number of channels");
        for (std::size_t index = 1; index < parts; ++index) {
            const auto channels = program.channels[step.inputs[index]];
            read.require(index == 1U ? channels == values || channels == 1 : channels == out,
                         "a choice has the wrong number of channels");
        }
        break;
    }
    case Op::rows:
        read.require(in == 2 * out && program.channels[step.inputs[0]] == out, "rows have the wrong number of channels");
        break;
    case Op::fixed:
    case Op::index: {
        step.shift = static_cast<int>(read.integer(json, "shift", 0, 24));
        step.first = static_cast<int>(read.integer(json, "first", 0, max_channels));
        const auto count = (in - step.first) / std::max<std::int64_t>(out, 1);
        read.require(count >= 1, "integers of channels that do not exist");
        if (json.find("groups") != nullptr) read_groups(read, json, count, step);
        constexpr std::int64_t limit = std::numeric_limits<std::int32_t>::max();
        if (step.op == Op::fixed) {
            step.least = static_cast<int>(read.integer(json, "least", -limit, limit, -limit));
            step.most = static_cast<int>(read.integer(json, "most", step.least, limit, limit));
            break;
        }
        const auto [offset, bytes] = read.blob(json, "edges");
        read.require(bytes % 4U == 0 && bytes <= 255U * 4U, "an index has the wrong number of edges");
        step.edges = offset;
        step.edge_count = static_cast<int>(bytes / 4U);
        step.threshold = static_cast<int>(read.integer(json, "threshold", -limit, limit));
        step.skipped = static_cast<int>(read.integer(json, "skipped", 0, 255));
        break;
    }
    case Op::restore: {
        step.shift = static_cast<int>(read.integer(json, "shift", 0, 24));
        read_groups(read, json, 4, step);
        const auto given = program.channels[step.inputs[0]];
        read.require(out % 4 == 0 && (given == out || 4 * given == out), "a restore has the wrong number of channels");
        for (std::size_t index = 1; index < parts; ++index) {
            read.require(program.channels[step.inputs[index]] == (index == 1U ? given : out),
                         "a restore has the wrong number of channels");
        }
        break;
    }
    case Op::crop:
        read.require(program.channels[step.inputs[0]] == out, "a crop changes the number of channels");
        break;
    }
    return step;
}

Fp16Program read_program(Reader& read, const Json& json, std::size_t kernels) {
    Fp16Program program;
    program.name = read.text(json, "name");
    for (const auto& tensor : read.array(json, "tensors")) {
        program.tensor_names.push_back(read.text(tensor, "name"));
        program.channels.push_back(static_cast<int>(read.integer(tensor, "channels", 1, max_channels)));
        const auto* type = tensor.find("type");
        const auto known = type_names.find(type == nullptr ? "half" : type->string_value);
        read.require(known != type_names.end(), "a tensor has an unknown type");
        program.types.push_back(known == type_names.end() ? Fp16Type::half : known->second);
    }
    program.inputs = read.indexes(json, "inputs", program.channels.size());
    program.outputs = read.indexes(json, "outputs", program.channels.size());
    if (!read.ok()) return program;
    std::vector<bool> written(program.channels.size(), false);
    for (const auto id : program.inputs) written[id] = true;
    for (const auto& item : read.array(json, "steps")) {
        auto step = read_step(read, item, program, kernels);
        if (!read.ok()) return program;
        for (const auto id : step.inputs) read.require(written[id], "a step reads a tensor before it is written");
        read.require(!written[step.output], "two steps write the same tensor");
        written[step.output] = true;
        program.steps.push_back(std::move(step));
    }
    for (const auto id : program.outputs) read.require(written[id], "an output is never written");
    for (std::size_t id = 0; id < program.types.size(); ++id) {
        const auto listed = [&](const auto& ids) { return std::find(ids.begin(), ids.end(), id) != ids.end(); };
        read.require(program.types[id] == Fp16Type::half || listed(program.inputs) || listed(program.outputs),
                     "a tensor inside a program must be of halves");
    }
    return program;
}

}  // namespace

std::size_t Fp16Program::find(std::string_view tensor) const noexcept {
    return static_cast<std::size_t>(
        std::find(tensor_names.begin(), tensor_names.end(), tensor) - tensor_names.begin());
}

Result<Fp16Pack> Fp16Pack::load(const std::filesystem::path& path) {
    // Mapped, because reading hundreds of megabytes into new memory takes longer than uploading them.
    const int descriptor = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (descriptor < 0) return Error(ErrorCode::missing_artifact, "cannot open " + path.string(), std::string(subsystem));
    struct stat status{};
    const bool sized = ::fstat(descriptor, &status) == 0 && S_ISREG(status.st_mode);
    const auto file_bytes = sized ? static_cast<std::size_t>(status.st_size) : 0U;
    void* mapped = file_bytes >= 16U ? ::mmap(nullptr, file_bytes, PROT_READ, MAP_PRIVATE | MAP_POPULATE, descriptor, 0) : MAP_FAILED;
    ::close(descriptor);
    if (mapped == MAP_FAILED) return invalid("cannot read " + path.string());
    Fp16Pack pack;
    pack.file = std::shared_ptr<const void>(mapped, [file_bytes](const void* memory) {
        ::munmap(const_cast<void*>(memory), file_bytes);
    });
    const std::string_view text(static_cast<const char*>(mapped), file_bytes);
    std::uint64_t header_bytes = 0;
    std::memcpy(&header_bytes, text.data() + 8, sizeof(header_bytes));
    if (text.substr(0, 8) != magic || header_bytes == 0 || header_bytes > max_header_bytes) {
        return invalid(path.string() + " is not a pack");
    }
    const auto data_begin = (16U + static_cast<std::size_t>(header_bytes) + 63U) / 64U * 64U;
    if (file_bytes < data_begin) return invalid(path.string() + " is truncated");
    const auto header = text.substr(16, static_cast<std::size_t>(header_bytes));
    pack.data = std::as_bytes(std::span(text.data() + data_begin, file_bytes - data_begin));

    auto json = detail::json::parse(header, subsystem);
    if (!json) return json.error();
    Reader read(pack.data.size());
    const auto version = read.text(json.value(), "format");
    read.require(std::find(formats.begin(), formats.end(), version) != formats.end(), "unsupported format");
    read.require(read.integer(json.value(), "data_bytes", 0, std::numeric_limits<std::int64_t>::max()) ==
                     static_cast<std::int64_t>(pack.data.size()), "the file is truncated");
    for (const auto& item : read.array(json.value(), "kernels")) {
        Fp16Kernel kernel;
        kernel.entry = read.text(item, "entry");
        const auto [code, bytes] = read.blob(item, "code");
        kernel.code = code;
        read.require(read.ok() && pack.data[code + bytes - 1U] == std::byte{0}, "a kernel is not terminated");
        kernel.shared_bytes = static_cast<int>(read.integer(item, "shared_bytes", 0, 1 << 20));
        kernel.warps = static_cast<int>(read.integer(item, "warps", 1, 32));
        kernel.block_rows = static_cast<int>(read.integer(item, "block_rows", 1, 1 << 12));
        kernel.block_columns = static_cast<int>(read.integer(item, "block_columns", 1, 1 << 12));
        pack.kernels.push_back(std::move(kernel));
    }
    for (const auto& item : read.array(json.value(), "programs")) {
        if (!read.ok()) break;
        pack.programs.push_back(read_program(read, item, pack.kernels.size()));
    }
    if (!read.ok()) return read.error();
    return pack;
}

Result<std::vector<std::size_t>> needed_steps(
    const Fp16Program& program, std::span<const std::size_t> given, std::span<const std::size_t> wanted) {
    std::vector<bool> have(program.channels.size(), false);
    std::vector<bool> need(program.channels.size(), false);
    for (const auto id : given) have[id] = true;
    for (const auto id : wanted) need[id] = !have[id];
    std::vector<std::size_t> steps;
    for (std::size_t index = program.steps.size(); index-- > 0;) {
        const auto& step = program.steps[index];
        if (!need[step.output]) continue;
        need[step.output] = false;
        steps.push_back(index);
        for (const auto id : step.inputs) need[id] = !have[id];
    }
    for (std::size_t id = 0; id < need.size(); ++id) {
        if (need[id]) return invalid(program.name + " needs the input " + program.tensor_names[id]);
    }
    std::reverse(steps.begin(), steps.end());
    return steps;
}

Result<std::vector<Extent>> infer_extents(
    const Fp16Program& program, std::span<const std::size_t> steps, std::span<const GivenExtent> given) {
    std::vector<Extent> extents(program.channels.size());
    for (const auto& [id, extent] : given) {
        if (extent.height < 1 || extent.width < 1) return invalid(program.name + ": empty " + program.tensor_names[id]);
        extents[id] = extent;
    }
    for (const auto index : steps) {
        const auto& step = program.steps[index];
        auto& out = extents[step.output];
        out = extents[step.inputs[0]];
        switch (step.op) {
        case Op::unfold:
            out.height = (out.height + 2 * step.padding - step.kernel) / step.stride + 1;
            out.width = (out.width + 2 * step.padding - step.kernel) / step.stride + 1;
            break;
        case Op::shuffle:
            out.height *= step.factor;
            out.width *= step.factor;
            break;
        case Op::unshuffle:
            if (out.height % step.factor != 0 || out.width % step.factor != 0) {
                return invalid(program.name + ": the picture size is not a multiple of " + std::to_string(step.factor));
            }
            out.height /= step.factor;
            out.width /= step.factor;
            break;
        case Op::concat:  // crops its inputs to the smallest
            for (const auto id : step.inputs) {
                out.height = std::min(out.height, extents[id].height);
                out.width = std::min(out.width, extents[id].width);
            }
            break;
        case Op::picture:
            if (Extent{2 * extents[step.inputs[1]].height, 2 * extents[step.inputs[1]].width} != out) {
                return invalid(program.name + ": the chroma planes need half the size of the picture");
            }
            break;
        case Op::bytes:
            out.height /= step.factor;
            out.width /= step.factor;
            break;
        case Op::pad:
            out.height = (out.height + step.factor - 1) / step.factor * step.factor;
            out.width = (out.width + step.factor - 1) / step.factor * step.factor;
            break;
        case Op::real:
        case Op::round:
        case Op::fixed:
        case Op::index: break;
        case Op::crop: {
            const auto& like = extents[step.inputs[1]];
            if (like.height > out.height || like.width > out.width) {
                return invalid(program.name + ": " + program.tensor_names[step.inputs[1]] + " is larger than what is cropped");
            }
            out = like;
            break;
        }
        case Op::choose:
        case Op::update:
        case Op::restore:
        case Op::rows:
            for (std::size_t input = 1; input < step.inputs.size(); ++input) {
                const auto id = step.inputs[input];
                const bool alike = input == 1U && (step.op == Op::choose || step.op == Op::update) && extents[id] == Extent{1, 1};  // one step size
                if (extents[id] != out && !alike) {
                    return invalid(program.name + ": " + program.tensor_names[id] + " has the wrong size");
                }
            }
            break;
        case Op::conv:
        case Op::block:
        case Op::scale: {
            const bool scaled = step.scaled || step.op == Op::scale;
            if (scaled && extents[step.inputs.back()] != Extent{1, 1}) {
                return invalid(program.name + ": " + program.tensor_names[step.inputs.back()] + " must have one position");
            }
            if (step.inputs.size() == (scaled ? 3U : 2U) && extents[step.inputs[1]] != out) {
                return invalid(program.name + ": " + program.tensor_names[step.inputs[1]] + " has the wrong size");
            }
            break;
        }
        }
        if (out.height < 1 || out.width < 1) return invalid(program.name + ": the picture is too small");
    }
    return extents;
}

}  // namespace nvcr::cuda
