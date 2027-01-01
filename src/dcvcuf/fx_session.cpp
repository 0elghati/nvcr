#include "fx_session.hpp"

#include "../codec/earlier_states.hpp"
#include "../codec/fx_stages.hpp"
#include "entropy/uf_rans_codec.hpp"
#include "numerics.hpp"
#include "tables.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <exception>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// DCVC-UF under nvcr.fx.v1 and v2. Every stage that decides an entropy table or the
// state carried to the next unit runs as an fx program on the provider (any
// provider that claims the profile). The I-frame codes its latent in four
// spatial steps; an eight-frame HT-S chunk takes all its entropy indexes from
// one prior and codes them in one pass, its spatial steps refining only the
// means. The analysis transforms and the pictures shown for a chunk stay FP16:
// nothing reads them back. Entropy coding (UF rANS), payloads and the chunk
// schedule are DCVC-UF's usual ones.
//
// A chunk's stages are submitted ahead of the host: while it codes symbols or
// returns pictures, the provider works on the reference of this or the next chunk.
//
// Native streams take the same way with the same stages as FP16 networks, whose
// tensors are the same integers. Only the providers that also choose the
// encoder's symbols run those.

namespace nvcr::dcvcuf {
namespace {

namespace api = provider::experimental;
using codec::fx::Bind;
using codec::fx::Buffer;
using Shape = std::array<std::int64_t, 4>;

constexpr std::string_view subsystem = "dcvcuf.fx";
constexpr int fa = 14;
constexpr std::int32_t one = 1 << fa;
constexpr int ch_y = 256;
constexpr int ch_z = 128;
constexpr int ch_feature = 512;
constexpr int min_symbols_per_stream = 32768;  // upstream def_const.h
constexpr int max_entropy_parallel = 8;
constexpr std::size_t group = 8;  // frames per HT-S chunk
// In host memory the entropy coder's integers are bytes.
constexpr auto for_indexes = api::TensorDataType::uint8;
constexpr auto for_symbols = api::TensorDataType::int8;

Error fail(std::string message) { return Error(ErrorCode::backend_error, std::move(message), std::string(subsystem)); }

std::int64_t round_up(std::int64_t value, std::int64_t multiple) { return (value + multiple - 1) / multiple * multiple; }

// Upstream get_mask_4x: in channel group g (64 channels each), step k codes the
// positions whose 2 (row % 2) + column % 2 equals four_way[k][g].
constexpr std::array<std::array<int, 4>, 4> four_way{{{0, 1, 2, 3}, {3, 2, 1, 0}, {2, 3, 0, 1}, {1, 0, 3, 2}}};

bool active(int k, int channel, std::int64_t row, std::int64_t col) {
    return four_way[static_cast<std::size_t>(k)][static_cast<std::size_t>(channel / (ch_y / 4))] ==
           2 * (row % 2) + col % 2;
}

struct Geometry final {
    std::int64_t width, height, ph, pw, yh, yw, yh4, yw4;

    static Geometry of(std::uint32_t width, std::uint32_t height) {
        Geometry g{};
        g.width = width;
        g.height = height;
        g.ph = round_up(height, 16);
        g.pw = round_up(width, 16);
        g.yh = g.ph / 16;
        g.yw = g.pw / 16;
        g.yh4 = round_up(g.yh, 4);
        g.yw4 = round_up(g.yw, 4);
        return g;
    }
    [[nodiscard]] Shape latent(std::int64_t channels) const { return {1, channels, yh, yw}; }
    [[nodiscard]] Shape feature(std::int64_t channels) const { return {1, channels, ph / 8, pw / 8}; }
    [[nodiscard]] Shape z() const { return {1, ch_z, yh4 / 4, yw4 / 4}; }
};

// One direction's carried state: the exact picture of an I-frame, or a chunk's feature and, unless the chunk reset it,
// its HT-S feature memory. Once `ready`, instead the memory of the next chunk and its context, or the stage that still
// has to compute the context from its tensor `memory_name`.
struct Reference final {
    std::optional<Buffer> frame;
    std::optional<Buffer> feature;
    std::optional<Buffer> memory;
    bool ready{false};
    std::optional<Buffer> context;
    std::string stage;
    std::string memory_name;
};

// How many chunks usually follow an I-frame, so that nothing is prepared for one that does not come.
class Cadence final {
public:
    void intra() {
        if (started_) usual_ = chunks_;
        started_ = true;
        chunks_ = 0;
    }
    // After a chunk: whether to expect another one.
    [[nodiscard]] bool goes_on() { return ++chunks_ != usual_; }

private:
    bool started_{false};
    std::size_t chunks_{0};
    std::size_t usual_{0};  // 0: not known yet
};

// The exact stages as FP16 networks, with rows of factors in place of the QP and without the masks.
std::vector<codec::fx::Fp16Stage> native_stages() {
    std::vector<codec::fx::Fp16Stage> stages;
    for (const auto& [component, inputs, outputs] : fx_stage_tensors) {
        codec::fx::Fp16Stage stage{std::string(component), {}};
        const auto add = [&](std::string_view name, api::TensorAccess access) {
            if (name.empty() || name == "qp" || name == "parity") return;
            stage.tensors.push_back({std::string(name), api::TensorDataType::int32, access,
                                     {{1, 1}, {1, 65535}, {1, 65535}, {1, 65535}}});
        };
        for (const auto name : inputs) add(name, api::TensorAccess::read);
        for (const auto name : outputs) add(name, api::TensorAccess::write);
        using codec::fx::factors;
        if (component == "i_synthesis") {
            stage.tensors.push_back(factors("q_scale_y_dec", ch_y));
            stage.tensors.push_back(factors("q_scale_dec", 384));
        } else if (component == "p_prior") {
            stage.tensors.push_back(factors("q_feature", ch_feature));
        } else if (component == "p_synthesis") {
            stage.tensors.push_back(factors("q_decoder", ch_feature));
        }
        stages.push_back(std::move(stage));
    }
    return stages;
}

class FxSession final : public ExecutionSession {
public:
    explicit FxSession(std::shared_ptr<api::IProviderSession> session)
        : session_(std::move(session)), owner_("dcvcuf-fx-" + std::string(session_->owner_id())) {}

    Result<void> initialize(const RuntimeConfiguration& configuration) {
        try {
            auto normative = normative_stages(configuration);
            if (!normative) return normative.error();
            native_ = !normative.value();
            if (!native_) {
                auto exact = session_->load_stages(normative.value()->descriptors);
                if (!exact) return exact.error();
                for (auto& stage : exact.value()) {
                    const auto id = stage->descriptor().stage_id;
                    stages_[id] = std::move(stage);
                }
            }
            using codec::fx::factors, codec::fx::reads, codec::fx::writes;
            using enum api::TensorDataType;
            const auto z_fixed = writes("z_fixed", int32, ch_z), z_symbols = writes("z_symbols", int32, ch_z);
            // Some providers can also choose the encoder's symbols and convert I-frames, so that nothing but the entropy
            // coder needs the host.
            std::vector<codec::fx::Fp16Stage> whole{
                {"i_encode", {reads("luma", uint8, 1), reads("chroma", uint8, 2), factors("q_enc", 384), factors("q_y", ch_y),
                              writes("y", float16, ch_y), z_fixed, z_symbols}},
                {"i_display", {reads("frame", int32, 3), writes("luma", uint8, 1), writes("chroma", uint8, 2)}},
                {"p_encode", {reads("luma", uint8, group), reads("chroma", uint8, 2 * group), reads("context", int32, ch_feature),
                              factors("q_encoder", ch_feature), writes("y", float16, ch_y), z_fixed, z_symbols}}};
            const std::map<std::string, std::string, std::less<>> skipping{
                {std::string(api::lowest_index_option), std::to_string(fx_lowest_coded_index)}};
            for (int k = 0; k < 4; ++k) {
                whole.push_back({"i_symbols_" + std::to_string(k),
                                 {reads("y", float16, ch_y), reads("steps", int32, 1), reads("means", int32, ch_y / 4),
                                  reads("indexes", int32, ch_y / 4), writes("symbols", int32, ch_y / 4),
                                  writes("rows", int16, ch_y / 4)}, skipping});
                whole.push_back({"p_symbols_" + std::to_string(k),
                                 {reads("y", float16, ch_y), reads("q_dec", int32, ch_y), reads("means", int32, ch_y),
                                  reads("indexes", int32, ch_y), writes("symbols", int32, ch_y)}, skipping});
                if (k > 0) whole.back().tensors.push_back(reads("before", int32, ch_y));
                if (k == 3) whole.back().tensors.push_back(writes("rows", int16, ch_y));
            }
            const auto loads_whole = codec::fx::load(*session_, configuration, "dcvc-uf", whole, stages_);
            whole_units_ = static_cast<bool>(loads_whole);
            if (native_) {
                if (!whole_units_) return loads_whole.error();
                if (auto loaded = codec::fx::load(*session_, configuration, "dcvc-uf", native_stages(), stages_); !loaded) {
                    return Error(loaded.error().code(), "native DCVC-UF needs the networks in native.fp16, which not every "
                                 "model directory has: " + std::string(loaded.error().message()), std::string(subsystem));
                }
            }
            const std::vector<codec::fx::Fp16Stage> needed{
                {"p_display", {reads("feature", int32, ch_feature), writes("luma", uint8, group), writes("chroma", uint8, 2 * group)}}};
            if (auto loaded = codec::fx::load(*session_, configuration, "dcvc-uf", needed, stages_); !loaded) return loaded.error();
            if (!whole_units_) {
                const std::vector<codec::fx::Fp16Stage> encoding{
                    {"i_analysis", {reads("luma", uint8, 1), reads("chroma", uint8, 2), factors("q_enc", 384), writes("y", float16, ch_y)}},
                    {"i_hyper_analysis", {reads("y_padded", float16, ch_y), writes("z", float16, ch_z)}},
                    {"p_encode", {reads("luma", uint8, group), reads("chroma", uint8, 2 * group), reads("context", int32, ch_feature),
                                  factors("q_encoder", ch_feature), writes("y", float16, ch_y)}},
                    {"p_hyper_analysis", {reads("y_padded", float16, ch_y), writes("z", float16, ch_z)}}};
                encodes_ = codec::fx::load_encoder(*session_, configuration, "dcvc-uf", encoding, stages_);
                if (!encodes_ && encodes_.error().code() != ErrorCode::not_implemented) return encodes_;
            }
            std::tie(image_, video_) = read_tables(configuration.artifacts.intra_engine_path / "tables.bin");
            encoder_before_.keep(configuration.codec.kept_states);
            decoder_before_.keep(configuration.codec.kept_states);
            return {};
        } catch (const std::exception& exception) {
            return fail(std::string("fx session initialization failed: ") + exception.what());
        }
    }

    std::string_view owner_id() const noexcept override { return owner_; }
    Result<api::BufferHandle> allocate(std::size_t, api::MemoryDomain) override {
        return fail("DCVC-UF fx buffers are codec-owned");
    }
    Result<api::ExecutableStage> load_stage(api::ExecutableStageDescriptor) override {
        return fail("DCVC-UF loads its fx stages itself");
    }
    Result<api::Completion> submit(const api::ExecutableStage&, std::span<const api::TensorView>,
                                   std::span<const api::ExecutionDependency>) override {
        return fail("DCVC-UF runs whole units, not single stages");
    }
    Result<void> reset() override { return session_->reset(); }
    Result<void> reset_encoder_state() override {
        encoder_ = {};
        encoder_before_.clear();
        return queue_.finish();
    }
    Result<void> reset_decoder_state() override {
        decoder_ = {};
        decoder_before_.clear();
        return {};
    }
    Result<void> rewind_encoder(std::size_t units) override { return encoder_before_.restore(units, encoder_); }
    Result<void> rewind_decoder(std::size_t units) override { return decoder_before_.restore(units, decoder_); }

    bool set_decoder_skips_latents(bool skips) override {
        decoder_lowest_ = skips ? fx_lowest_coded_index : 0;
        return true;
    }

    Result<Encoded> encode_intra(const Frame& frame, std::uint32_t qp) override {
        if (!encodes_) return encodes_.error();
        return guarded<Encoded>("encode", true, [&] { return encode_i(frame, qp); });
    }
    Result<Frame> decode_intra(std::span<const std::byte> bitstream, std::uint8_t parallel, std::uint32_t qp,
                               std::uint32_t width, std::uint32_t height, Timestamp timestamp) override {
        return guarded<Frame>("decode", true, [&] { return decode_i(bitstream, parallel, qp, width, height, timestamp); });
    }
    Result<Encoded> encode_predicted(std::span<const Frame> frames, std::uint32_t qp, bool reset) override {
        if (frames.size() != group) return Error(ErrorCode::invalid_argument, "HT-S encoding requires eight frames", std::string(subsystem));
        if (!encodes_) return encodes_.error();
        return guarded<Encoded>("encode", false, [&] { return encode_p(frames, qp, reset); });
    }
    Result<std::vector<Picture>> decode_predicted(std::span<const std::byte> bitstream, std::uint8_t parallel,
                                                std::uint32_t qp, std::uint32_t width, std::uint32_t height,
                                                std::span<const Timestamp> timestamps, bool reset) override {
        if (timestamps.empty() || timestamps.size() > group) {
            return Error(ErrorCode::invalid_argument, "HT-S timestamp count must be in [1, 8]", std::string(subsystem));
        }
        return guarded<std::vector<Picture>>(
            "decode", false, [&] { return decode_p(bitstream, parallel, qp, width, height, timestamps, reset); });
    }

private:
    // An error on its way out of a call. Its code tells a damaged packet from a failing device.
    struct Failure final : std::runtime_error {
        explicit Failure(const Error& reason) : std::runtime_error(std::string(reason.message())), error(reason) {}
        Error error;
    };
    template <class T, class F>
    Result<T> guarded(std::string_view operation, bool intra, F&& f) {
        struct Unit final {
            api::IProviderSession& session;
            ~Unit() { session.end_unit(); }
        };
        try {
            session_->begin_unit(operation, intra, units_++);
            const Unit unit{*session_};
            return f();
        } catch (const Failure& failure) {
            return failure.error;
        } catch (const std::exception& exception) {
            return fail(exception.what());
        }
    }

    static void check(const Result<void>& done) {
        if (!done) throw Failure(done.error());
    }
    template <class T>
    static T check(Result<T> made) {
        if (!made) throw Failure(made.error());
        return std::move(made.value());
    }

    // Runs f and reports its time on the host to a provider that profiles.
    template <class F>
    auto timed(std::string_view name, F&& f) {
        const auto start = std::chrono::steady_clock::now();
        auto made = f();
        session_->record_host_time(
            name, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        return made;
    }

    Buffer take(Shape shape, bool host, api::TensorDataType type = api::TensorDataType::int32) {
        return check(pool_.take(*session_, shape, host, type));
    }

    // What stays on the device between the predicted stages. Native ones would only convert integers back to halves.
    [[nodiscard]] api::TensorDataType for_features() const {
        return native_ ? api::TensorDataType::float16 : api::TensorDataType::int32;
    }

    // Submits a stage behind the ones before it.
    api::Completion submit(const std::string& id, const std::vector<Bind>& in, const std::vector<Bind>& out) {
        return check(queue_.submit(*session_, stages_.at(id), in, out));
    }
    void run(const std::string& id, const std::vector<Bind>& in, const std::vector<Bind>& out) {
        check(queue_.wait(submit(id, in, out)));
    }

    Buffer constant(Shape shape, std::int32_t value) {
        auto t = take(shape, true);
        std::fill(t.ints().begin(), t.ints().end(), value);
        return t;
    }

    // The FP16 row of a quantization table for qp, as the stages read it.
    Buffer q_row(const Tables& tables, const std::string& name, std::uint32_t qp) {
        const auto width = tables.q_width.at(name);
        auto t = take({1, width, 1, 1}, true, api::TensorDataType::float16);
        const auto& rows = tables.q.at(name);
        std::copy_n(rows.begin() + static_cast<std::ptrdiff_t>(qp) * width, width, t.halves().begin());
        return t;
    }

    // Channel 2 (row % 2) + column % 2 of the parity masks is 1 there, 0 elsewhere.
    const Buffer& parity(const Geometry& g) {
        if (!parity_ || parity_->shape[2] != g.yh || parity_->shape[3] != g.yw) {
            auto made = check(codec::fx::allocate(*session_, {1, 4, g.yh, g.yw}, true));
            const auto plane = g.yh * g.yw;
            auto v = made.ints();
            for (std::size_t i = 0; i < v.size(); ++i) {
                const auto at = static_cast<std::int64_t>(i) % plane;
                v[i] = 2 * (at / g.yw % 2) + at % g.yw % 2 == static_cast<std::int64_t>(i) / plane ? 1 : 0;
            }
            parity_ = std::move(made);
        }
        return *parity_;
    }

    // The frames' 8-bit planes at the padded size, edges replicated: one luma and two chroma channels per frame.
    std::pair<Buffer, Buffer> planes(std::span<const Frame> frames, const Geometry& g) {
        const auto n = static_cast<std::int64_t>(frames.size());
        auto luma = take({1, n, g.ph, g.pw}, true, api::TensorDataType::uint8);
        auto chroma = take({1, 2 * n, g.ph / 2, g.pw / 2}, true, api::TensorDataType::uint8);
        const auto pad = [](const std::byte* in, std::int64_t width, std::int64_t height, std::byte* out,
                            std::int64_t padded_width, std::int64_t padded_height) {
            for (std::int64_t row = 0; row < padded_height; ++row, out += padded_width) {
                const auto* line = in + std::min(row, height - 1) * width;
                std::copy_n(line, width, out);
                std::fill(out + width, out + padded_width, line[width - 1]);
            }
        };
        const auto w = g.width, h = g.height;
        auto* y = luma.handle->host_bytes().data();
        auto* c = chroma.handle->host_bytes().data();
        for (std::int64_t f = 0; f < n; ++f) {
            const auto* in = frames[static_cast<std::size_t>(f)].data().data();
            pad(in, w, h, y + f * g.ph * g.pw, g.pw, g.ph);
            for (std::int64_t k = 0; k < 2; ++k) {
                pad(in + w * h + k * (w * h / 4), w / 2, h / 2, c + (2 * f + k) * (g.ph / 2) * (g.pw / 2), g.pw / 2,
                    g.ph / 2);
            }
        }
        return {std::move(luma), std::move(chroma)};
    }

    // y (FP16 from an analysis stage) -> z symbols (NCHW) through the hyper analysis on y padded to a multiple of 4.
    std::vector<std::int8_t> hyper(const Buffer& y, const Geometry& g, const std::string& component) {
        auto padded = take({1, ch_y, g.yh4, g.yw4}, true, api::TensorDataType::float16);
        auto z = take(g.z(), true, api::TensorDataType::float16);
        const auto in = y.halves();
        auto out = padded.halves();
        for (std::int64_t c = 0; c < ch_y; ++c) {
            for (std::int64_t row = 0; row < g.yh4; ++row) {
                const auto* line = in.data() + (c * g.yh + std::min(row, g.yh - 1)) * g.yw;
                auto* padded_line = out.data() + (c * g.yh4 + row) * g.yw4;
                std::copy_n(line, g.yw, padded_line);
                std::fill(padded_line + g.yw, padded_line + g.yw4, line[g.yw - 1]);
            }
        }
        run(component, {{"y_padded", &padded}}, {{"z", &z}});
        std::vector<std::int8_t> symbols(z.count());
        std::transform(z.halves().begin(), z.halves().end(), symbols.begin(), [](std::uint16_t v) {
            return static_cast<std::int8_t>(std::clamp(std::nearbyint(half_to_double(v)), -128.0, 127.0));
        });
        return symbols;
    }

    // z symbols NCHW <-> the coder's NHWC order (the z CDF follows the channel).
    static std::vector<std::int8_t> nhwc(std::span<const std::int8_t> z, const Shape& s, bool to_nhwc) {
        std::vector<std::int8_t> out(z.size());
        const auto plane = s[2] * s[3];
        for (std::int64_t c = 0; c < s[1]; ++c) {
            for (std::int64_t p = 0; p < plane; ++p) {
                const auto chw = static_cast<std::size_t>(c * plane + p);
                const auto hwc = static_cast<std::size_t>(p * s[1] + c);
                out[to_nhwc ? hwc : chw] = z[to_nhwc ? chw : hwc];
            }
        }
        return out;
    }

    Buffer z_fixed(std::span<const std::int8_t> symbols, const Geometry& g) {
        auto z = take(g.z(), true);
        std::transform(symbols.begin(), symbols.end(), z.ints().begin(), [](std::int8_t v) { return v * one; });
        return z;
    }

    UfRansCodec& coder(bool image, bool encoder, int parallel) {
        auto& slot = coders_[image ? 0 : 1][encoder ? 0 : 1][static_cast<std::size_t>(parallel - 1)];
        if (!slot) {
            slot.emplace();
            const auto& tables = image ? image_ : video_;
            if (!slot->set_entropy_coder_parallel(static_cast<std::size_t>(parallel)) || !slot->add_cdf(tables.z) ||
                !slot->add_cdf(tables.y)) {
                throw std::runtime_error("cannot configure the UF entropy coder");
            }
        }
        return *slot;
    }

    // Of each step, all rows: signed symbol in the high byte, CDF row in the low byte. z is coded last (decoded first).
    Encoded entropy_encode(bool image, const std::vector<Buffer>& rows, std::span<const std::int8_t> z, const Geometry& g,
                           std::uint32_t qp) {
        std::vector<std::vector<std::int16_t>> steps;
        for (const auto& step : rows) steps.push_back(coded<std::int16_t>(step.as<std::int16_t>(), fx_lowest_coded_index));
        std::size_t total = 0;
        for (const auto& step : steps) total += step.size();
        const int parallel = std::clamp(static_cast<int>(total) / min_symbols_per_stream, 1, max_entropy_parallel);
        auto& codec = coder(image, true, parallel);
        codec.reset_encoder();
        for (auto step = steps.rbegin(); step != steps.rend(); ++step) check(codec.encode_y(*step, 1));
        check(codec.encode_z(nhwc(z, g.z(), true), 0, static_cast<std::size_t>(qp) * ch_z, ch_z));
        return Encoded{check(codec.finish_encode()), static_cast<std::uint8_t>(parallel), true};
    }

    std::vector<std::int8_t> decode_z(UfRansCodec& codec, std::span<const std::byte> bitstream, const Geometry& g,
                                      std::uint32_t qp) {
        check(codec.set_stream(bitstream));
        const auto s = g.z();
        const auto z = check(codec.decode_z(static_cast<std::size_t>(s[1] * s[2] * s[3]), 0,
                                            static_cast<std::size_t>(qp) * ch_z, ch_z));
        return nhwc(z, s, false);
    }

    // Whether an element with this index is coded: skipped_index is above all others.
    static bool is_coded(int index, int lowest) { return index >= lowest && index != skipped_index; }

    // What the coder codes, in tensor order: the elements whose index, the low byte, is coded.
    template <class T>
    static std::vector<T> coded(std::span<const T> elements, int lowest) {
        std::vector<T> out(elements.size());
        std::size_t count = 0;
        for (const auto element : elements) {  // no branch: which elements are skipped is hard to predict
            out[count] = element;
            count += is_coded(element & 0xff, lowest) ? 1U : 0U;
        }
        out.resize(count);
        return out;
    }

    // Decodes a step's symbols: those whose index is not skipped, 0 for the others.
    void decode(UfRansCodec& codec, const Buffer& indexes, const Buffer& symbols) const {
        const std::span<const std::uint8_t> index = indexes.as<std::uint8_t>();
        const auto start = std::chrono::steady_clock::now();
        auto decoded = check(codec.decode_y(coded(index, decoder_lowest_), 1));
        decoded.push_back(0);  // read, but not used, for elements skipped after the last coded one
        const auto out = symbols.as<std::int8_t>();
        std::size_t next = 0;
        for (std::size_t i = 0; i < index.size(); ++i) {
            const int kept = is_coded(index[i], decoder_lowest_) ? 1 : 0;
            out[i] = static_cast<std::int8_t>(decoded[next] * kept);
            next += static_cast<std::size_t>(kept);
        }
        session_->record_host_time(
            "entropy_decode", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    }

    // The encoder's symbol round(y_scaled - mean) of one element, clamped like upstream; skipped elements are 0.
    static std::int8_t quantize(double y_scaled, std::int32_t mean, std::uint8_t index) {
        if (!is_coded(index, fx_lowest_coded_index)) return 0;
        return static_cast<std::int8_t>(std::clamp(std::nearbyint(y_scaled - static_cast<double>(mean) / one), -128.0, 127.0));
    }

    static std::int16_t row(std::int8_t symbol, std::uint8_t index) {
        return static_cast<std::int16_t>(static_cast<std::uint16_t>(static_cast<std::uint8_t>(symbol)) << 8U | index);
    }

    // 8-bit 4:2:0 from an exact picture in [-1/2, 1/2] at 2^-fa: luma round(255 v), chroma round(255 mean of 2x2).
    static Frame show(const Buffer& picture, const Geometry& g, Timestamp timestamp) {
        const auto v = picture.ints();
        const auto plane = static_cast<std::size_t>(g.ph * g.pw);
        const auto w = static_cast<std::size_t>(g.width), h = static_cast<std::size_t>(g.height);
        const auto stride = static_cast<std::size_t>(g.pw);
        auto frame = Frame::create(static_cast<std::uint32_t>(g.width), static_cast<std::uint32_t>(g.height),
                                   PixelFormat::yuv420p8, timestamp);
        if (!frame) throw std::runtime_error(std::string(frame.error().message()));
        auto* out = reinterpret_cast<std::uint8_t*>(frame.value().data().data());
        const auto at = [&](std::size_t c, std::size_t y, std::size_t x) {
            return std::clamp<std::int64_t>(v[c * plane + y * stride + x] + one / 2, 0, one);
        };
        for (std::size_t y = 0; y < h; ++y) {
            for (std::size_t x = 0; x < w; ++x) *out++ = static_cast<std::uint8_t>((at(0, y, x) * 255 + one / 2) >> fa);
        }
        for (std::size_t c = 1; c < 3; ++c) {
            for (std::size_t y = 0; y < h; y += 2) {
                for (std::size_t x = 0; x < w; x += 2) {
                    const auto sum = at(c, y, x) + at(c, y, x + 1) + at(c, y + 1, x) + at(c, y + 1, x + 1);
                    *out++ = static_cast<std::uint8_t>((sum * 255 + 2 * one) >> (fa + 2));
                }
            }
        }
        return std::move(frame.value());
    }

    // Frame f of p_display's 8-bit planes, cropped to the visible size.
    static Frame shown(const Buffer& luma, const Buffer& chroma, std::size_t f, const Geometry& g, Timestamp timestamp) {
        const auto w = static_cast<std::size_t>(g.width), h = static_cast<std::size_t>(g.height);
        const auto pw = static_cast<std::size_t>(g.pw), ph = static_cast<std::size_t>(g.ph);
        auto frame = Frame::create(static_cast<std::uint32_t>(g.width), static_cast<std::uint32_t>(g.height),
                                   PixelFormat::yuv420p8, timestamp);
        if (!frame) throw std::runtime_error(std::string(frame.error().message()));
        auto* out = frame.value().data().data();
        const auto* y = luma.handle->host_bytes().data() + f * ph * pw;
        for (std::size_t row = 0; row < h; ++row, out += w) std::copy_n(y + row * pw, w, out);
        for (std::size_t k = 0; k < 2; ++k) {
            const auto* c = chroma.handle->host_bytes().data() + (2 * f + k) * (ph / 2) * (pw / 2);
            for (std::size_t row = 0; row < h / 2; ++row, out += w / 2) std::copy_n(c + row * (pw / 2), w / 2, out);
        }
        return std::move(frame.value());
    }

    // What a unit's exact stages leave.
    struct Coded final {
        Buffer reference;          // the I-frame's picture or the chunk's feature,
        api::Completion done;      // and when it is there
        std::vector<Buffer> rows;  // the encoder's: of each coded step, the coder row of every element,
        api::Completion chosen;    // and when they are there
    };

    // The encoder's networks on the provider: y and z for the stages that follow, and z for the host's coder.
    struct Analysed final {
        Buffer y;
        Buffer z;
        Buffer z_symbols;
        api::Completion done;
    };
    Analysed analyse(const std::string& id, const std::vector<Bind>& in, const Geometry& g) {
        Analysed result{take(g.latent(ch_y), false, api::TensorDataType::float16), take(g.z(), false), take(g.z(), true), {}};
        result.done = submit(id, in, {{"y", &result.y}, {"z_fixed", &result.z}, {"z_symbols", &result.z_symbols}});
        return result;
    }

    Encoded finish(bool image, const Coded& unit, const Analysed& analysed, const Geometry& g, std::uint32_t qp) {
        check(queue_.wait(analysed.done));
        const auto values = analysed.z_symbols.ints();
        std::vector<std::int8_t> z(values.size());
        std::transform(values.begin(), values.end(), z.begin(), [](std::int32_t v) { return static_cast<std::int8_t>(v); });
        return finish(image, unit, z, g, qp);
    }
    Encoded finish(bool image, const Coded& unit, std::span<const std::int8_t> z, const Geometry& g, std::uint32_t qp) {
        check(queue_.wait(unit.chosen));
        // This does not depend on the stages still running, which prepare the next unit. Should one of them fail, the next
        // call says so, or reset_encoder_state().
        return timed("entropy_encode", [&] { return entropy_encode(image, unit.rows, z, g, qp); });
    }

    // ---- I-frame ------------------------------------------------------------------------------------------------
    // Submits the exact stages, up to the picture. For the encoder: y, scaled by q_scale_y_enc, in the provider's memory
    // when that chooses the symbols, else as numbers for the host; codec: the decoder's.
    Coded intra(const Geometry& g, std::uint32_t qp, const Buffer& z, const Buffer* y, const std::vector<double>* y_scaled,
                UfRansCodec* codec) {
        const bool ahead = y != nullptr;
        const bool host = y_scaled != nullptr;  // which then reads the means
        const Shape reduced = g.latent(ch_y / 4);
        auto ref = constant(g.latent(1), 0);
        auto unit_step = constant({1, 1, 1, 1}, one);
        const auto& par = parity(g);
        auto common = take(g.latent(ch_y), false);
        auto indexes = ahead ? take(reduced, false) : take(reduced, true, for_indexes);
        auto means = take(reduced, host);
        std::vector<Bind> given{{"z_fixed", &z}, {"latent_ref", &ref}};
        if (!native_) given.push_back({"parity", &par});
        auto last = submit("i_prior", given, {{"common", &common}, {"indexes", &indexes}, {"means", &means}});
        Coded result;
        std::optional<Buffer> y_hat;
        for (int k = 0;; ++k) {
            auto symbols = ahead ? take(reduced, false) : take(reduced, true, for_symbols);
            if (ahead || host) result.rows.push_back(take(reduced, true, api::TensorDataType::int16));
            if (ahead) {
                result.chosen = submit("i_symbols_" + std::to_string(k),
                                       {{"y", y}, {"steps", &unit_step}, {"means", &means}, {"indexes", &indexes}},
                                       {{"symbols", &symbols}, {"rows", &result.rows.back()}});
            } else {
                check(queue_.wait(last));
                if (host) choose(k, g, *y_scaled, means, indexes, symbols, result.rows.back());
                else decode(*codec, indexes, symbols);
                result.chosen = last;
            }
            if (k == 3) {
                if (codec != nullptr) check(codec->finish_decode());
                // Without a stage for that, the host converts the decoder's picture.
                result.reference = take({1, 3, g.ph, g.pw}, codec != nullptr && !whole_units_);
                std::vector<Bind> in{{"y_hat", &*y_hat}, {"symbols", &symbols}, {"symbol_means", &means}};
                std::vector<Buffer> by_qp;
                if (native_) {
                    by_qp = {q_row(image_, "q_scale_y_dec", qp), q_row(image_, "q_scale_dec", qp)};
                    in.insert(in.end(), {{"q_scale_y_dec", &by_qp[0]}, {"q_scale_dec", &by_qp[1]}});
                } else {
                    by_qp = {constant({1, 1, 1, 1}, static_cast<std::int32_t>(qp))};
                    in.insert(in.end(), {{"qp", by_qp.data()}, {"parity", &par}});
                }
                result.done = submit("i_synthesis", in, {{"frame", &result.reference}});
                return result;
            }
            auto next = take(g.latent(ch_y), false);
            auto next_indexes = ahead ? take(reduced, false) : take(reduced, true, for_indexes);
            auto next_means = take(reduced, host);
            std::vector<Bind> in{{"symbols", &symbols}, {"symbol_means", &means}, {"common", &common}};
            if (!native_) in.push_back({"parity", &par});
            if (y_hat) in.push_back({"y_hat", &*y_hat});
            last = submit("i_spatial_prior_" + std::to_string(k + 1), in,
                          {{"y_hat_next", &next}, {"indexes", &next_indexes}, {"means", &next_means}});
            y_hat = std::move(next);
            indexes = std::move(next_indexes);
            means = std::move(next_means);
        }
    }

    // Step k's symbols and coder rows. Reduced element r is, for its channel c of 64 and position, the step's active one.
    static void choose(int k, const Geometry& g, const std::vector<double>& y_scaled, const Buffer& means,
                       const Buffer& indexes, const Buffer& symbols, const Buffer& rows) {
        const auto index = indexes.as<std::uint8_t>();
        const auto mean = means.ints();
        const auto out = symbols.as<std::int8_t>();
        const auto coder_rows = rows.as<std::int16_t>();
        std::size_t r = 0;
        for (std::int64_t c = 0; c < ch_y / 4; ++c) {
            for (std::int64_t row_index = 0; row_index < g.yh; ++row_index) {
                for (std::int64_t col = 0; col < g.yw; ++col, ++r) {
                    int full = 0;
                    while (!active(k, full * (ch_y / 4), row_index, col)) ++full;
                    const auto at = static_cast<std::size_t>(((full * (ch_y / 4) + c) * g.yh + row_index) * g.yw + col);
                    out[r] = quantize(y_scaled[at], mean[r], index[r]);
                    coder_rows[r] = row(out[r], index[r]);
                }
            }
        }
    }

    Result<Encoded> encode_i(const Frame& frame, std::uint32_t qp) {
        const auto g = Geometry::of(frame.width(), frame.height());
        const auto [luma, chroma] = timed("frame_copy", [&] { return planes(std::span(&frame, 1), g); });
        const auto q = q_row(image_, "q_scale_enc", qp);
        const auto q_y = q_row(image_, "q_scale_y_enc", qp);
        Coded unit;
        Encoded encoded;
        if (whole_units_) {
            const auto analysed = analyse("i_encode", {{"luma", &luma}, {"chroma", &chroma}, {"q_enc", &q}, {"q_y", &q_y}}, g);
            unit = intra(g, qp, analysed.z, &analysed.y, nullptr, nullptr);
            encoded = finish(true, unit, analysed, g, qp);
        } else {
            auto y = take(g.latent(ch_y), true, api::TensorDataType::float16);
            run("i_analysis", {{"luma", &luma}, {"chroma", &chroma}, {"q_enc", &q}}, {{"y", &y}});
            const auto z = hyper(y, g, "i_hyper_analysis");
            std::vector<double> scaled(y.count());
            const auto plane = static_cast<std::size_t>(g.yh * g.yw);
            const auto& value_of = half_values();
            for (std::size_t i = 0; i < scaled.size(); ++i) {
                scaled[i] = value_of[y.halves()[i]] * value_of[q_y.halves()[i / plane]];
            }
            unit = intra(g, qp, z_fixed(z, g), nullptr, &scaled, nullptr);
            encoded = finish(true, unit, z, g, qp);
        }
        encoder_ = {};
        encoder_before_.clear();
        encoder_.frame = std::move(unit.reference);
        encoder_cadence_.intra();
        return encoded;
    }

    Result<Frame> decode_i(std::span<const std::byte> bitstream, std::uint8_t parallel, std::uint32_t qp,
                           std::uint32_t width, std::uint32_t height, Timestamp timestamp) {
        const auto g = Geometry::of(width, height);
        auto& codec = coder(true, false, parallel);
        const auto z = timed("entropy_decode", [&] { return decode_z(codec, bitstream, g, qp); });
        auto unit = intra(g, qp, z_fixed(z, g), nullptr, nullptr, &codec);
        auto shown_frame = [&] {
            if (!whole_units_) {
                check(queue_.wait(unit.done));
                return timed("frame_copy", [&] { return show(unit.reference, g, timestamp); });
            }
            auto luma = take({1, 1, g.ph, g.pw}, true, api::TensorDataType::uint8);
            auto chroma = take({1, 2, g.ph / 2, g.pw / 2}, true, api::TensorDataType::uint8);
            run("i_display", {{"frame", &unit.reference}}, {{"luma", &luma}, {"chroma", &chroma}});
            return timed("frame_copy", [&] { return shown(luma, chroma, 0, g, timestamp); });
        }();
        decoder_ = {};
        decoder_before_.clear();
        decoder_.frame = std::move(unit.reference);
        decoder_cadence_.intra();
        return shown_frame;
    }

    // ---- HT-S chunk ---------------------------------------------------------------------------------------------
    // Submits the memory the next chunk starts from: made of the I-frame's picture, of the last chunk's last picture
    // after a reset, or of the last memory and feature. And its context, unless the provider can do that separately and
    // nothing needs it soon: a decoder leaves it to the time in which the host decodes symbols.
    void refer(Reference& reference, const Geometry& g, bool with_context) {
        if (reference.ready) {
            if (with_context) add_context(reference, g);
            return;
        }
        Reference next;
        std::vector<Bind> in;
        next.stage = "p_reference_frame";
        next.memory_name = "memory";
        if (reference.frame) {
            in = {{"frame", &*reference.frame}};
        } else if (!reference.feature) {
            throw std::runtime_error("HT-S chunk without a reference");
        } else if (!reference.memory) {
            next.stage = "p_reset_reference";
            in = {{"feature", &*reference.feature}};
        } else {
            next.stage = "p_reference_memory";
            next.memory_name = "memory_next";
            in = {{"memory", &*reference.memory}, {"feature", &*reference.feature}};
        }
        next.memory = take(g.feature(ch_feature), false, for_features());
        std::vector<Bind> out{{next.memory_name, &*next.memory}};
        if (with_context || !session_->splits_stages()) {
            next.context = take(g.feature(ch_feature), false, for_features());
            out.push_back({"context", &*next.context});
        }
        submit(next.stage, in, out);
        next.ready = true;
        reference = std::move(next);
    }

    void add_context(Reference& reference, const Geometry& g) {
        if (reference.context) return;
        reference.context = take(g.feature(ch_feature), false, for_features());
        submit(reference.stage, {{reference.memory_name, &*reference.memory}}, {{"context", &*reference.context}});
    }

    // What a chunk leaves: its feature becomes the reference, and what the next chunk needs of it is submitted right
    // away, unless an I-frame should come first.
    void advance(Reference& reference, Cadence& cadence, Buffer feature, bool reset, const Geometry& g, bool encoder) {
        Reference next;
        next.feature = std::move(feature);
        if (!reset) next.memory = std::move(reference.memory);
        if (cadence.goes_on()) refer(next, g, encoder);
        reference = std::move(next);
    }

    // Submits the chunk's exact stages, up to its feature. y (encoder): in host memory when the host chooses the
    // symbols; codec: the decoder's.
    Coded chunk(Reference& reference, const Geometry& g, std::uint32_t qp, const Buffer& z, const Buffer* y,
                UfRansCodec* codec) {
        const bool ahead = y != nullptr && !y->host;  // the provider chooses the symbols
        const bool host = y != nullptr && y->host;    // the host does, from the step sizes and the means
        const auto latent = g.latent(ch_y);
        auto ref = constant(g.latent(1), 0);
        // The QP, or natively its factors for the prior and for the synthesis.
        auto by_qp = native_ ? q_row(video_, "q_feature", qp) : constant({1, 1, 1, 1}, static_cast<std::int32_t>(qp));
        const auto& par = parity(g);
        auto q_dec = take(latent, host);
        auto indexes = ahead ? take(latent, false) : take(latent, true, for_indexes);
        auto means = take(latent, host);
        auto reduced = take(latent, false, for_features());
        auto last = submit("p_prior",
                           {{"z_fixed", &z}, {"memory", &*reference.memory}, {native_ ? "q_feature" : "qp", &by_qp},
                            {"latent_ref", &ref}},
                           {{"q_dec", &q_dec}, {"indexes", &indexes}, {"means", &means}, {"reduced", &reduced}});
        add_context(reference, g);
        Coded result;
        auto symbols = ahead ? take(latent, false) : take(latent, true, for_symbols);
        if (y != nullptr) result.rows.push_back(take(latent, true, api::TensorDataType::int16));
        if (codec != nullptr) {
            check(queue_.wait(last));
            decode(*codec, indexes, symbols);
            check(codec->finish_decode());
        }
        std::optional<Buffer> y_hat;
        for (int k = 0;; ++k) {
            if (ahead) {
                std::vector<Bind> in{{"y", y}, {"q_dec", &q_dec}, {"means", &means}, {"indexes", &indexes}};
                auto chosen = take(latent, false);
                std::vector<Bind> out{{"symbols", &chosen}};
                if (k > 0) in.push_back({"before", &symbols});
                if (k == 3) out.push_back({"rows", &result.rows[0]});
                result.chosen = submit("p_symbols_" + std::to_string(k), in, out);
                symbols = std::move(chosen);
            } else if (host) {
                check(queue_.wait(last));
                choose(k, g, *y, q_dec, means, indexes, symbols);
            }
            if (k == 3) break;
            auto next = take(latent, false);
            auto next_means = take(latent, host);
            std::vector<Bind> in{{"symbols", &symbols}, {"symbol_means", &means}, {"reduced", &reduced}};
            if (!native_) in.push_back({"parity", &par});
            if (y_hat) in.push_back({"y_hat", &*y_hat});
            last = submit("p_spatial_prior_" + std::to_string(k + 1), in, {{"y_hat_next", &next}, {"means", &next_means}});
            y_hat = std::move(next);
            means = std::move(next_means);
        }
        result.reference = take(g.feature(ch_feature), false, for_features());
        std::vector<Bind> in{{"y_hat", &*y_hat}, {"symbols", &symbols}, {"symbol_means", &means}, {"q_dec", &q_dec},
                             {"context", &*reference.context}};
        if (native_) {
            by_qp = q_row(video_, "q_decoder", qp);
            in.push_back({"q_decoder", &by_qp});
        } else {
            in.insert(in.end(), {{"qp", &by_qp}, {"parity", &par}});
        }
        result.done = submit("p_synthesis", in, {{"feature", &result.reference}});
        if (host) {
            const auto symbol = symbols.as<std::int8_t>();
            const auto index = indexes.as<std::uint8_t>();
            std::transform(symbol.begin(), symbol.end(), index.begin(), result.rows[0].as<std::int16_t>().begin(), row);
            result.chosen = last;
        }
        return result;
    }

    // Step k's symbols, from y / q_dec and the step's means. Those of later steps stay 0: the stages scale every symbol
    // before they mask.
    static void choose(int k, const Geometry& g, const Buffer& y, const Buffer& q_dec, const Buffer& means,
                       const Buffer& indexes, const Buffer& symbols) {
        const auto out = symbols.as<std::int8_t>();
        if (k == 0) std::fill(out.begin(), out.end(), std::int8_t{0});
        const auto index = indexes.as<std::uint8_t>();
        const auto values = y.halves();
        const auto steps = q_dec.ints();
        const auto mean = means.ints();
        const auto& value_of = half_values();
        // Group g of the channels codes the positions of parity four_way[k][g] at this step.
        for (std::int64_t c = 0; c < ch_y; ++c) {
            const int parity = four_way[static_cast<std::size_t>(k)][static_cast<std::size_t>(c / (ch_y / 4))];
            for (std::int64_t row = parity / 2; row < g.yh; row += 2) {
                const auto end = static_cast<std::size_t>((c * g.yh + row + 1) * g.yw);
                for (auto at = static_cast<std::size_t>((c * g.yh + row) * g.yw + parity % 2); at < end; at += 2) {
                    out[at] = quantize(value_of[values[at]] / (static_cast<double>(steps[at]) / one), mean[at], index[at]);
                }
            }
        }
    }

    // Before the state is replaced. Where a stage can compute the context alone, that is done again if it is needed.
    void keep(Reference state, codec::EarlierStates<Reference>& before) {
        if (session_->splits_stages()) state.context.reset();
        before.add(std::move(state));
    }

    Result<Encoded> encode_p(std::span<const Frame> frames, std::uint32_t qp, bool reset) {
        const auto g = Geometry::of(frames.front().width(), frames.front().height());
        refer(encoder_, g, true);
        const auto [luma, chroma] = timed("frame_copy", [&] { return planes(frames, g); });
        const auto q = q_row(video_, "q_encoder", qp);
        const std::vector<Bind> in{{"luma", &luma}, {"chroma", &chroma}, {"context", &*encoder_.context}, {"q_encoder", &q}};
        if (whole_units_) {
            const auto analysed = analyse("p_encode", in, g);
            const auto unit = chunk(encoder_, g, qp, analysed.z, &analysed.y, nullptr);
            keep(encoder_, encoder_before_);
            advance(encoder_, encoder_cadence_, unit.reference, reset, g, true);
            return finish(false, unit, analysed, g, qp);
        }
        auto y = take(g.latent(ch_y), true, api::TensorDataType::float16);
        run("p_encode", in, {{"y", &y}});
        const auto z = hyper(y, g, "p_hyper_analysis");
        const auto unit = chunk(encoder_, g, qp, z_fixed(z, g), &y, nullptr);
        keep(encoder_, encoder_before_);
        advance(encoder_, encoder_cadence_, unit.reference, reset, g, true);
        return finish(false, unit, z, g, qp);
    }

    Result<std::vector<Picture>> decode_p(std::span<const std::byte> bitstream, std::uint8_t parallel, std::uint32_t qp,
                                        std::uint32_t width, std::uint32_t height, std::span<const Timestamp> timestamps,
                                        bool reset) {
        const auto g = Geometry::of(width, height);
        refer(decoder_, g, false);
        auto& codec = coder(false, false, parallel);
        const auto z = timed("entropy_decode", [&] { return decode_z(codec, bitstream, g, qp); });
        const auto unit = chunk(decoder_, g, qp, z_fixed(z, g), nullptr, &codec);
        auto luma = take({1, static_cast<std::int64_t>(group), g.ph, g.pw}, true, api::TensorDataType::uint8);
        auto chroma = take({1, 2 * static_cast<std::int64_t>(group), g.ph / 2, g.pw / 2}, true, api::TensorDataType::uint8);
        const auto done = submit("p_display", {{"feature", &unit.reference}}, {{"luma", &luma}, {"chroma", &chroma}});
        keep(decoder_, decoder_before_);
        advance(decoder_, decoder_cadence_, unit.reference, reset, g, false);
        check(queue_.wait(done));
        std::vector<Picture> pictures;  // each keeps the planes from being reused until it is taken
        for (std::size_t f = 0; f < timestamps.size(); ++f) {
            pictures.push_back([luma, chroma, f, g, time = timestamps[f]]() -> Result<Frame> {
                try {
                    return shown(luma, chroma, f, g, time);
                } catch (const std::exception& exception) {
                    return fail(exception.what());
                }
            });
        }
        return pictures;
    }

    // Every binary16 value as a double, by bit pattern.
    static const std::vector<double>& half_values() {
        static const std::vector<double> table = [] {
            std::vector<double> t(65536);
            for (std::size_t h = 0; h < t.size(); ++h) t[h] = half_to_double(static_cast<std::uint16_t>(h));
            return t;
        }();
        return table;
    }

    // IEEE binary16 bit pattern -> double (the quantization tables).
    static double half_to_double(std::uint16_t h) {
        const int exponent = (h >> 10) & 0x1f;
        const int mantissa = h & 0x3ff;
        const double sign = (h & 0x8000) != 0 ? -1.0 : 1.0;
        if (exponent == 0) return sign * std::ldexp(mantissa, -24);
        if (exponent == 31) return mantissa != 0 ? std::nan("") : sign * HUGE_VAL;
        return sign * std::ldexp(mantissa + 1024, exponent - 25);
    }

    std::shared_ptr<api::IProviderSession> session_;
    std::string owner_;
    codec::fx::Stages stages_;
    codec::fx::Queue queue_;
    codec::fx::BufferPool pool_;
    std::optional<Buffer> parity_;
    Tables image_;
    Tables video_;
    std::array<std::array<std::array<std::optional<UfRansCodec>, static_cast<std::size_t>(max_entropy_parallel)>, 2>, 2> coders_;
    Reference encoder_;
    Reference decoder_;
    codec::EarlierStates<Reference> encoder_before_;
    codec::EarlierStates<Reference> decoder_before_;
    std::uint64_t units_{0};  // begun, of both directions: only for profiles
    Cadence encoder_cadence_;
    Cadence decoder_cadence_;
    int decoder_lowest_{0};  // the entropy index from which on the decoded sequence codes its elements
    bool native_{};  // the stages are FP16 networks instead of exact programs
    bool whole_units_{};  // whether the provider also chooses the encoder's symbols and converts I-frames
    Result<void> encodes_;  // or why it can only decode
};

}  // namespace

Result<std::shared_ptr<ExecutionSession>> make_fx_session(std::shared_ptr<api::IProviderSession> provider,
                                                          const RuntimeConfiguration& configuration) {
    if (!provider) return fail("the fx session needs a provider session");
    auto session = std::make_shared<FxSession>(std::move(provider));
    auto initialized = session->initialize(configuration);
    if (!initialized) return initialized.error();
    return std::shared_ptr<ExecutionSession>(std::move(session));
}

}  // namespace nvcr::dcvcuf
