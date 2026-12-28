#include "fx_backend.hpp"

#include "../codec/earlier_states.hpp"
#include "../codec/fx_stages.hpp"
#include "../common/json.hpp"
#include "../deterministic/fx_program.hpp"
#include "host_ops.hpp"
#include "numerics.hpp"
#include "orchestration.hpp"

#include "nvcr/numerics/profiles.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

// DCVC-RT under nvcr.fx.v1 and v2. Every stage that decides an entropy table or the
// reference runs as an fx program on the provider (any provider that claims the
// profile), including the spatial steps: a stage returns a step's entropy
// indexes and means and takes its symbols back. The encoder's analysis
// transforms and the P-frame display picture, which nothing reads back, stay
// FP16. Entropy coding, payloads, QP schedule and reference decisions are
// DCVC-RT's usual orchestration, so streams keep the NVI1/NVP1 syntax.
//
// Stages are submitted ahead of the host: while it codes symbols or returns a
// picture, the provider works on the reference features of this or the next one.

namespace nvcr::dcvcrt {
namespace {

namespace api = provider::experimental;
using host_ops::Half;
using codec::CodecDecodeResult;
using codec::CodecEncodeResult;
using codec::SequenceStateView;

constexpr std::string_view subsystem = "dcvcrt.fx";
constexpr int fa = 14;
constexpr std::int64_t one = std::int64_t{1} << fa;
// In host memory the entropy coder's integers are bytes.
constexpr auto for_indexes = api::TensorDataType::uint8;
constexpr auto for_symbols = api::TensorDataType::int8;

Error fail(std::string message) { return Error(ErrorCode::backend_error, std::move(message), std::string(subsystem)); }

std::int32_t round_up(std::int32_t value, std::int32_t multiple) { return (value + multiple - 1) / multiple * multiple; }

using codec::fx::Bind;
using codec::fx::Buffer;

// ---- codec rules ---------------------------------------------------------------------------------------------------
// Upstream DCVC-RT's spatial masks: in group g of the channels, step k codes the
// positions whose (row % 2, column % 2) equals pattern[k][g] (index 2 row + column).
constexpr std::array<std::array<int, 4>, 4> four_way{{{0, 1, 2, 3}, {3, 2, 1, 0}, {2, 3, 0, 1}, {1, 0, 3, 2}}};
constexpr std::array<std::array<int, 2>, 2> two_way{{{0, 1}, {1, 0}}};  // 0: row == column parity

// One spatial step: for each position the single active channel of each group.
struct Step final {
    int groups;  // 4 (I-frame) or 2 (P-frame)
    int k;

    [[nodiscard]] bool active(int g, int row, int col) const {
        if (groups == 4) return four_way[static_cast<std::size_t>(k)][static_cast<std::size_t>(g)] == 2 * (row % 2) + col % 2;
        return two_way[static_cast<std::size_t>(k)][static_cast<std::size_t>(g)] == ((row % 2) != (col % 2) ? 1 : 0);
    }
};

// Visits the active element of every reduced position: f(reduced_index, full_index).
template <typename F>
void each_active(const Step& step, int channels, int height, int width, F&& f) {
    const int per_group = channels / step.groups;
    std::size_t reduced = 0;
    for (int c = 0; c < per_group; ++c) {
        for (int row = 0; row < height; ++row) {
            for (int col = 0; col < width; ++col, ++reduced) {
                for (int g = 0; g < step.groups; ++g) {
                    if (!step.active(g, row, col)) continue;
                    f(reduced, (static_cast<std::size_t>(g * per_group + c) * static_cast<std::size_t>(height) +
                                static_cast<std::size_t>(row)) * static_cast<std::size_t>(width) +
                                   static_cast<std::size_t>(col));
                }
            }
        }
    }
}

struct Geometry final {
    std::int32_t width, height, padded_height, padded_width, yh, yw, yh4, yw4;

    static Geometry of(std::uint32_t width, std::uint32_t height) {
        Geometry g{};
        g.width = static_cast<std::int32_t>(width);
        g.height = static_cast<std::int32_t>(height);
        g.padded_height = round_up(g.height, 16);
        g.padded_width = round_up(g.width, 16);
        g.yh = g.padded_height / 16;
        g.yw = g.padded_width / 16;
        g.yh4 = round_up(g.yh, 4);
        g.yw4 = round_up(g.yw, 4);
        return g;
    }
    [[nodiscard]] std::size_t z_per_channel() const {
        return static_cast<std::size_t>(yh4 / 4) * static_cast<std::size_t>(yw4 / 4);
    }
};

struct Reference final {
    std::optional<Buffer> frame;    // exact picture (int32, 2^-fa)
    std::optional<Buffer> feature;  // exact reference feature
    std::optional<Buffer> shared;   // the part of its extractor that both outputs need, if computed ahead,
    std::optional<Buffer> context;  // and the whole context
    std::uint32_t qp{};             // the feature's QP
    ReferenceState semantics;

    void clear() {
        *this = {};
    }
};

class FxBackend final : public codec::CodecBackend {
public:
    explicit FxBackend(std::shared_ptr<api::IProviderSession> session) : session_(std::move(session)) {}

    Result<void> initialize(const RuntimeConfiguration& configuration) override {
        try {
            auto normative = normative_stages(configuration);
            if (!normative) return normative.error();
            if (!normative.value()) return fail("the fx backend needs the profile nvcr.fx.v1 or nvcr.fx.v2");
            auto exact = session_->load_stages(normative.value()->descriptors);
            if (!exact) return exact.error();
            for (auto& stage : exact.value()) {
                const auto id = stage->descriptor().stage_id;
                stages_[id] = std::move(stage);
            }
            const auto& root = configuration.artifacts.intra_engine_path;
            using codec::fx::factors, codec::fx::reads, codec::fx::writes;
            using enum api::TensorDataType;
            // Some providers can also choose the encoder's symbols and convert I-frames, so that nothing but the entropy
            // coder needs the host.
            std::vector<codec::fx::Fp16Stage> intra_stages{
                {"i_encode", {reads("luma", uint8, 1), reads("chroma", uint8, 2), factors("q_enc", 368), writes("y", float16, 256),
                              writes("z_fixed", int32, 128), writes("z_symbols", int32, 128)}},
                {"i_display", {reads("frame", int32, 3), writes("luma", uint8, 1), writes("chroma", uint8, 2)}}};
            const std::map<std::string, std::string, std::less<>> skipping{
                {std::string(api::lowest_index_option), std::to_string(fx_lowest_coded_index)}};
            for (int k = 0; k < 4; ++k) {
                intra_stages.push_back({"i_symbols_" + std::to_string(k),
                                        {reads("y", float16, 256), reads("steps", int32, 1), reads("means", int32, 64),
                                         reads("indexes", int32, 64), writes("symbols", int32, 64), writes("rows", int16, 64)}, skipping});
            }
            std::vector<codec::fx::Fp16Stage> predicted_stages;
            for (int k = 0; k < 2; ++k) {
                predicted_stages.push_back({"p_symbols_" + std::to_string(k),
                                            {reads("y", float16, 128), reads("q", int32, 128), reads("means", int32, 64),
                                             reads("indexes", int32, 64), writes("symbols", int32, 64), writes("rows", int16, 64)}, skipping});
            }
            const auto load = [&](std::span<const codec::fx::Fp16Stage> stages) {
                return codec::fx::load(*session_, configuration, "dcvc-rt", stages, stages_);
            };
            chooses_intra_ = static_cast<bool>(load(intra_stages));
            chooses_predicted_ = static_cast<bool>(load(predicted_stages));
            // The networks around a P picture have the scales of every QP themselves, or get those of one.
            const auto around = [](bool by_qp) {
                return std::vector<codec::fx::Fp16Stage>{
                    {"p_encode", {reads("luma", uint8, 1), reads("chroma", uint8, 2), reads("context", int32, 256),
                                  by_qp ? reads("qp", int32, 1) : factors("q_encoder", 256), writes("y", float16, 128)}},
                    {"p_display", {reads("feature", int32, 256), by_qp ? reads("qp", int32, 1) : factors("q_recon", 320),
                                   writes("luma", uint8, 1), writes("chroma", uint8, 2)}}};
            };
            scales_by_qp_ = static_cast<bool>(load(around(true)));
            if (!scales_by_qp_) {
                if (auto loaded = load(around(false)); !loaded) return loaded.error();
            }
            std::vector<codec::fx::Fp16Stage> encoding;
            if (!chooses_intra_) {
                encoding.push_back({"i_analysis", {reads("frame", float16, 3), factors("q_enc", 368), writes("y", float16, 256)}});
                encoding.push_back({"i_hyper_analysis", {reads("y_padded", float16, 256), writes("z", float16, 128)}});
            }
            if (!chooses_predicted_) {
                encoding.push_back({"p_hyper_analysis", {reads("y_padded", float16, 128), writes("z", float16, 128)}});
            }
            encodes_ = codec::fx::load_encoder(*session_, configuration, "dcvc-rt", encoding, stages_);
            if (!encodes_ && encodes_.error().code() != ErrorCode::not_implemented) return encodes_;
            auto directory = configuration.artifacts.normative_program_path;
            if (directory.empty()) directory = root / normative_program_subdirectory;
            auto rules = detail::json::parse_file(directory / fx_entropy_file, subsystem);
            if (!rules) return rules.error();
            const auto* threshold = rules.value().find("skip_threshold");
            if (threshold == nullptr || threshold->integer_value.value_or(0) >= 0) {
                return fail("fx_entropy.json must have no skip threshold");
            }
            if (session_->splits_stages()) {
                if (auto split = split_extractor(directory); !split) return split.error();
            }
            auto intra = intra_.initialize(root);
            if (!intra) return intra.error();
            auto predicted = predicted_.initialize(root);
            if (!predicted) return predicted.error();
            intra_.set_skip_latents(true);
            predicted_.set_skip_latents(true);
            qp_ = configuration.codec.intra_qp;
            verify_ = configuration.codec.verify_encoder_reconstruction;
            gop_size_ = configuration.codec.gop_size;
            encoder_before_.keep(configuration.codec.kept_states);
            decoder_before_.keep(configuration.codec.kept_states);
            return {};
        } catch (const std::exception& exception) {
            return fail(std::string("fx backend initialization failed: ") + exception.what());
        }
    }

    Result<CodecEncodeResult> encode(const Frame& frame, FrameType type, const SequenceStateView& state) override {
        auto supported = check_frame_dimensions(frame.width(), frame.height());
        if (!supported) return supported.error();
        if (!encodes_) return encodes_.error();
        try {
            return type == FrameType::intra ? encode_intra(frame, state) : encode_predicted(frame, state);
        } catch (const std::exception& exception) {
            return fail(std::string("fx encoding failed: ") + exception.what());
        }
    }

    Result<CodecDecodeResult> decode(std::span<const std::byte> payload, FrameType type, Timestamp timestamp,
                                     const SequenceStateView& state) override {
        try {
            return type == FrameType::intra ? decode_intra(payload, timestamp, state)
                                            : decode_predicted(payload, timestamp, state);
        } catch (const std::exception& exception) {
            return fail(std::string("fx decoding failed: ") + exception.what());
        }
    }

    Result<void> flush() override {
        if (auto done = queue_.finish(); !done) return done;
        return session_->reset();
    }
    void reset() noexcept override {
        reset_encoder();
        reset_decoder();
    }
    void reset_encoder() noexcept override {
        encoder_.clear();
        encoder_before_.clear();
    }
    void reset_decoder() noexcept override {
        decoder_.clear();
        decoder_before_.clear();
    }
    Result<void> set_qp(std::uint32_t qp) override {
        qp_ = qp;
        return {};
    }
    Result<void> rewind_encoder(std::size_t units) override { return encoder_before_.restore(units, encoder_); }
    Result<void> rewind_decoder(std::size_t units) override { return decoder_before_.restore(units, decoder_); }

private:
    using Tensors = std::vector<Bind>;

    // Submits a stage behind the ones before it.
    Result<api::Completion> submit(const std::string& id, const Tensors& in, const Tensors& out) {
        return queue_.submit(*session_, stages_.at(id), in, out);
    }
    Result<void> run(const std::string& id, const Tensors& in, const Tensors& out) {
        auto completion = submit(id, in, out);
        if (!completion) return completion.error();
        return queue_.wait(completion.value());
    }

    // p_reference_feature in parts: up to the features both of its outputs need, and halfway from there to the context.
    Result<void> split_extractor(const std::filesystem::path& directory) {
        auto loaded = deterministic::fx::load_program(directory, "p_reference_feature");
        if (!loaded) return loaded.error();
        const auto& program = loaded.value();
        const auto output = [&](std::string_view name) {
            return *std::find_if(program.outputs.begin(), program.outputs.end(),
                                 [&](std::size_t id) { return program.tensor_names[id] == name; });
        };
        const auto to_context = deterministic::fx::waypoints(program, output("context"));
        const auto to_prior = deterministic::fx::waypoints(program, output("temporal_context"));
        const auto split = std::find_first_of(to_context.rbegin(), to_context.rend(), to_prior.rbegin(), to_prior.rend());
        if (split == to_context.rend()) return {};  // the outputs share nothing: the stage stays whole
        const auto shared = static_cast<std::size_t>(to_context.rend() - split) - 1U;
        const auto part = [&](std::size_t at) {
            return Part{program.tensor_names[to_context[at]], program.tensor_channels[to_context[at]]};
        };
        parts_ = Parts{part(shared), part((shared + to_context.size()) / 2U)};
        return {};
    }

    Result<Buffer> take(std::array<std::int64_t, 4> shape, bool host,
                        api::TensorDataType type = api::TensorDataType::int32) {
        return pool_.take(*session_, shape, host, type);
    }

    // Full-tensor offsets of a spatial step's active elements, in the entropy coder's order.
    const std::vector<std::uint32_t>& active(const Step& step, int channels, const Geometry& g) {
        auto& offsets = active_[{step.groups, step.k, g.yh, g.yw}];
        if (offsets.empty()) {
            offsets.resize(static_cast<std::size_t>(channels / step.groups) * static_cast<std::size_t>(g.yh) *
                           static_cast<std::size_t>(g.yw));
            each_active(step, channels, g.yh, g.yw,
                        [&](std::size_t r, std::size_t i) { offsets[r] = static_cast<std::uint32_t>(i); });
        }
        return offsets;
    }

    // The row of a QP.
    Result<Buffer> scales(std::span<const float> table, std::size_t channels, std::uint32_t qp) {
        auto q = take({1, static_cast<std::int64_t>(channels), 1, 1}, true, api::TensorDataType::float16);
        if (!q) return q;
        const auto row = table.subspan(qp * channels, channels);
        std::transform(row.begin(), row.end(), q.value().halves().begin(), [](float v) { return host_ops::to_half(v); });
        return q;
    }
    Result<Buffer> encoder_scales(bool intra, std::uint32_t qp) {
        if (intra) return scales(intra_.encoder_quantization(), 368, qp);
        return scales_by_qp_ ? qp_tensor(qp) : scales(predicted_.encoder_quantization(), 256, qp);
    }

    // Encoder: y (scaled by the caller) and z symbols from the analysis stages; P frames read the exact context.
    Result<std::pair<Buffer, std::vector<std::int8_t>>> analyse(const Frame& frame, const Geometry& g, bool intra,
                                                                 std::uint32_t qp, const Buffer* context) {
        const std::int64_t channels = intra ? 256 : 128;
        auto q = encoder_scales(intra, qp);
        if (!q) return q.error();
        auto y = take({1, channels, g.yh, g.yw}, true, api::TensorDataType::float16);
        if (!y) return y.error();
        const auto bytes = frame.data();
        const std::span<const std::uint8_t> yuv{reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()};
        Result<void> ran{};
        if (intra) {
            auto picture = take({1, 3, g.padded_height, g.padded_width}, true, api::TensorDataType::float16);
            if (!picture) return picture.error();
            if (!host_ops::yuv420p8_to_ycbcr_padded(yuv, g.width, g.height, picture.value().halves(), g.padded_height,
                                                    g.padded_width)) {
                return fail("input color conversion");
            }
            ran = run("i_analysis", {{"frame", &picture.value()}, {"q_enc", &q.value()}}, {{"y", &y.value()}});
        } else {
            const auto u8 = api::TensorDataType::uint8;
            auto luma = take({1, 1, g.padded_height, g.padded_width}, true, u8);
            auto chroma = take({1, 2, g.padded_height / 2, g.padded_width / 2}, true, u8);
            if (!luma || !chroma) return fail("cannot allocate the encoder picture");
            pad_planes(yuv, g, luma.value(), chroma.value());
            ran = run("p_encode",
                      {{"luma", &luma.value()}, {"chroma", &chroma.value()}, {"context", context},
                       {scales_by_qp_ ? "qp" : "q_encoder", &q.value()}},
                      {{"y", &y.value()}});
        }
        if (!ran) return ran.error();
        auto padded = take({1, channels, g.yh4, g.yw4}, true, api::TensorDataType::float16);
        auto z = take({1, 128, g.yh4 / 4, g.yw4 / 4}, true, api::TensorDataType::float16);
        if (!padded) return padded.error();
        if (!z) return z.error();
        if (!host_ops::replicate_pad(y.value().halves(), padded.value().halves(),
                                     {1, static_cast<std::int32_t>(channels), g.yh, g.yw}, g.yh4, g.yw4)) {
            return fail("replicate_pad");
        }
        ran = run(intra ? "i_hyper_analysis" : "p_hyper_analysis", {{"y_padded", &padded.value()}}, {{"z", &z.value()}});
        if (!ran) return ran.error();
        std::vector<std::int8_t> symbols(z.value().count());
        if (!host_ops::round_to_int8(z.value().halves(), symbols)) return fail("round_to_int8");
        return std::pair{std::move(y.value()), std::move(symbols)};
    }

    // A picture's y for the provider to choose symbols from, and its z: for the prior, and for the host's coder.
    // context: a P picture's, from which its networks start too.
    struct Analysed final {
        Buffer y;
        Buffer z;
        Buffer z_symbols;
        api::Completion done;
    };
    Result<Analysed> analyse_ahead(const Frame& frame, const Geometry& g, std::uint32_t qp, const Buffer* context) {
        const auto u8 = api::TensorDataType::uint8;
        const auto half = api::TensorDataType::float16;
        const bool intra = context == nullptr;
        const std::array<std::int64_t, 4> small{1, 128, g.yh4 / 4, g.yw4 / 4};
        auto luma = take({1, 1, g.padded_height, g.padded_width}, true, u8);
        auto chroma = take({1, 2, g.padded_height / 2, g.padded_width / 2}, true, u8);
        auto q = encoder_scales(intra, qp);
        auto y = take({1, intra ? 256 : 128, g.yh, g.yw}, false, half);
        auto z = take(small, false);
        auto z_symbols = take(small, true);
        if (!luma || !chroma || !q || !y || !z || !z_symbols) return fail("cannot allocate the encoder picture");
        const auto bytes = frame.data();
        pad_planes({reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()}, g, luma.value(), chroma.value());
        Tensors in{{"luma", &luma.value()}, {"chroma", &chroma.value()},
                   {intra ? "q_enc" : scales_by_qp_ ? "qp" : "q_encoder", &q.value()}};
        if (!intra) in.push_back({"context", context});
        auto done = submit(intra ? "i_encode" : "p_encode", in,
                           {{"y", &y.value()}, {"z_fixed", &z.value()}, {"z_symbols", &z_symbols.value()}});
        if (!done) return done.error();
        return Analysed{std::move(y.value()), std::move(z.value()), std::move(z_symbols.value()), done.value()};
    }
    // Its z symbols, once they are there.
    Result<std::vector<std::int8_t>> coded_z(const Analysed& analysed) {
        if (auto ready = queue_.wait(analysed.done); !ready) return ready.error();
        const auto values = analysed.z_symbols.ints();
        std::vector<std::int8_t> z(values.size());
        std::transform(values.begin(), values.end(), z.begin(), [](std::int32_t v) { return static_cast<std::int8_t>(v); });
        return z;
    }

    // The coder rows of each spatial step, and when they are there.
    using Rows = std::vector<std::pair<Buffer, api::Completion>>;
    template <class Orchestration>
    Result<void> encode_rows(Orchestration& coder, const Rows& rows) {
        for (const auto& [row, chosen] : rows) {
            if (auto ready = queue_.wait(chosen); !ready) return ready;
            const auto coded_rows = row.template as<std::int16_t>();
            for (auto& r : coded_rows) r = static_cast<std::int16_t>(r | (left_out(r & 0xff) ? 0xff : 0));
            if (auto coded = coder.encode_y(coded_rows); !coded) return coded.error();
        }
        return {};
    }
    // Lets the provider choose the symbols of a step.
    Result<void> choose_ahead(const std::string& stage, const Tensors& in, const Buffer& symbols, Rows& rows) {
        auto row = take(symbols.shape, true, api::TensorDataType::int16);
        if (!row) return row.error();
        auto chosen = submit(stage, in, {{"symbols", &symbols}, {"rows", &row.value()}});
        if (!chosen) return chosen.error();
        rows.emplace_back(std::move(row.value()), chosen.value());
        return {};
    }

    // The 8-bit picture at the padded size with its edges replicated: luma, and both chroma planes at half size.
    static void pad_planes(std::span<const std::uint8_t> yuv, const Geometry& g, const Buffer& luma, const Buffer& chroma) {
        const auto pad = [](const std::uint8_t* in, std::size_t width, std::size_t height, std::byte* out,
                            std::size_t padded_width, std::size_t padded_height) {
            for (std::size_t row = 0; row < padded_height; ++row, out += padded_width) {
                const auto* line = reinterpret_cast<const std::byte*>(in + std::min(row, height - 1) * width);
                std::copy_n(line, width, out);
                std::fill(out + width, out + padded_width, line[width - 1]);
            }
        };
        const auto w = static_cast<std::size_t>(g.width), h = static_cast<std::size_t>(g.height);
        const auto pw = static_cast<std::size_t>(g.padded_width), ph = static_cast<std::size_t>(g.padded_height);
        pad(yuv.data(), w, h, luma.handle->host_bytes().data(), pw, ph);
        auto* c = chroma.handle->host_bytes().data();
        pad(yuv.data() + w * h, w / 2, h / 2, c, pw / 2, ph / 2);
        pad(yuv.data() + w * h + w * h / 4, w / 2, h / 2, c + pw / 2 * (ph / 2), pw / 2, ph / 2);
    }

    Result<Buffer> z_fixed(std::span<const std::int8_t> symbols, const Geometry& g) {
        auto z = take({1, 128, g.yh4 / 4, g.yw4 / 4}, true);
        if (!z) return z.error();
        for (std::size_t i = 0; i < symbols.size(); ++i) z.value().ints()[i] = symbols[i] * static_cast<std::int32_t>(one);
        return z;
    }

    // The spatial steps' parity masks: channel 2 (row % 2) + column % 2 is 1 there, 0 elsewhere.
    Result<Buffer> parity(const Geometry& g) {
        if (!parity_ || parity_->shape[2] != g.yh || parity_->shape[3] != g.yw) {
            auto made = codec::fx::allocate(*session_, {1, 4, g.yh, g.yw}, true);
            if (!made) return made.error();
            auto v = made.value().ints();
            const auto plane = static_cast<std::size_t>(g.yh) * static_cast<std::size_t>(g.yw);
            for (std::size_t i = 0; i < v.size(); ++i) {
                const auto at = i % plane;
                const auto row = at / static_cast<std::size_t>(g.yw);
                const auto col = at % static_cast<std::size_t>(g.yw);
                v[i] = 2 * (row % 2) + col % 2 == i / plane ? 1 : 0;
            }
            parity_ = std::move(made.value());
        }
        return *parity_;
    }

    static bool left_out(int index) { return index < fx_lowest_coded_index; }
    // Marks what a frame with skipped latents leaves out, as the entropy coder expects it.
    static void leave_out(std::span<std::uint8_t> indexes) {
        for (auto& index : indexes) index = left_out(index) ? RansCodec::skipped_index : index;
    }

    // The coder's part of spatial step k: symbols for the stage's indexes, decoded, or chosen by the encoder as
    // round(y_scaled - mean) at the step's active elements (and recorded as packed symbol/index rows). `ready`: of the
    // indexes and means.
    template <typename Decode>
    Result<void> code(const Step& step, const Geometry& g, int channels, const api::Completion& ready, const Buffer& indexes,
                      const Buffer& means, const Buffer& symbols, const std::vector<double>* y_scaled, Rows& rows,
                      Decode&& decode) {
        const auto count = indexes.count();
        const auto index = indexes.as<std::uint8_t>();
        auto out = symbols.as<std::int8_t>();
        if (y_scaled == nullptr) {
            auto decoded = decode(index);
            if (!decoded) return decoded.error();
            if (decoded.value().size() != count) return fail("decoded symbol count");
            std::copy(decoded.value().begin(), decoded.value().end(), out.begin());
            return {};
        }
        const auto& offsets = active(step, channels, g);
        auto packed = take(indexes.shape, true, api::TensorDataType::int16);
        if (!packed) return packed.error();
        const auto row = packed.value().template as<std::int16_t>();
        for (std::size_t r = 0; r < count; ++r) {
            const double v = std::nearbyint((*y_scaled)[offsets[r]] - static_cast<double>(means.ints()[r]) / static_cast<double>(one));
            out[r] = left_out(index[r]) ? std::int8_t{0} : static_cast<std::int8_t>(std::clamp(v, -128.0, 127.0));
            row[r] = static_cast<std::int16_t>(static_cast<std::uint16_t>(static_cast<std::uint8_t>(out[r])) << 8U | index[r]);
        }
        rows.emplace_back(std::move(packed.value()), ready);
        return {};
    }

    // YUV 4:2:0 8-bit from the exact picture: luma round(255 v), chroma round(255 mean of 2x2), clamped to [0, 255].
    Result<Frame> display(const Buffer& picture, const Geometry& g, Timestamp timestamp) {
        const auto v = picture.ints();
        const auto stride = static_cast<std::size_t>(g.padded_width);
        const auto plane = static_cast<std::size_t>(g.padded_height) * stride;
        const auto width = static_cast<std::size_t>(g.width);
        const auto height = static_cast<std::size_t>(g.height);
        std::vector<std::byte> bytes(width * height * 3 / 2);
        auto* out = reinterpret_cast<std::uint8_t*>(bytes.data());
        for (std::size_t y = 0; y < height; ++y) {
            for (std::size_t x = 0; x < width; ++x) {
                const std::int64_t p = std::clamp<std::int64_t>(v[y * stride + x], 0, one);
                *out++ = static_cast<std::uint8_t>((p * 255 + one / 2) >> fa);
            }
        }
        for (std::size_t c = 1; c < 3; ++c) {
            for (std::size_t y = 0; y < height; y += 2) {
                for (std::size_t x = 0; x < width; x += 2) {
                    const auto* q = &v[c * plane + y * stride + x];
                    const std::int64_t sum = std::int64_t{q[0]} + q[1] + q[stride] + q[stride + 1];
                    *out++ = static_cast<std::uint8_t>(std::clamp<std::int64_t>((sum * 255 + 2 * one) >> (fa + 2), 0, 255));
                }
            }
        }
        return Frame::copy_from(static_cast<std::uint32_t>(g.width), static_cast<std::uint32_t>(g.height),
                                PixelFormat::yuv420p8, bytes, timestamp);
    }

    // A P picture p_display already converted: the visible part of its padded 8-bit planes.
    Result<Frame> display(const Buffer& luma, const Buffer& chroma, const Geometry& g, Timestamp timestamp) {
        const auto width = static_cast<std::size_t>(g.width);
        const auto height = static_cast<std::size_t>(g.height);
        const auto stride = static_cast<std::size_t>(g.padded_width);
        const auto plane = static_cast<std::size_t>(g.padded_height) / 2 * (stride / 2);
        auto frame = Frame::create(static_cast<std::uint32_t>(g.width), static_cast<std::uint32_t>(g.height),
                                   PixelFormat::yuv420p8, timestamp);
        if (!frame) return frame;
        auto* out = frame.value().data().data();
        const auto* y = luma.handle->host_bytes().data();
        for (std::size_t row = 0; row < height; ++row, out += width) std::copy_n(y + row * stride, width, out);
        const auto* c = chroma.handle->host_bytes().data();
        for (std::size_t part = 0; part < 2; ++part) {
            for (std::size_t row = 0; row < height / 2; ++row, out += width / 2) {
                std::copy_n(c + part * plane + row * (stride / 2), width / 2, out);
            }
        }
        return frame;
    }

    // Only its size matters (stages crop to it); zeros keep it inside the profile's range.
    Result<Buffer> latent_ref(const Geometry& g) {
        auto t = take({1, 1, g.yh, g.yw}, true);
        if (t) std::fill(t.value().ints().begin(), t.value().ints().end(), 0);
        return t;
    }

    Result<Buffer> qp_tensor(std::uint32_t qp) {
        auto t = take({1, 1, 1, 1}, true);
        if (t) t.value().ints()[0] = static_cast<std::int32_t>(qp);
        return t;
    }

    // ---- I-frames ----
    struct IntraResult final {
        Buffer picture;
        api::Completion done;
        Rows rows;
    };

    // y: the encoder's, in host memory when the host chooses the symbols; `decode` reads them otherwise.
    template <typename Decode>
    Result<IntraResult> intra(const Geometry& g, std::uint32_t qp, const Buffer& z, const Buffer* y, Decode&& decode) {
        const bool ahead = y != nullptr && !y->host;
        const bool host = y != nullptr && y->host;  // which then reads the means
        const std::array<std::int64_t, 4> reduced{1, 64, g.yh, g.yw};
        const auto index_type = ahead ? api::TensorDataType::int32 : for_indexes;
        const auto symbol_type = ahead ? api::TensorDataType::int32 : for_symbols;
        auto ref = latent_ref(g);
        auto par = parity(g);
        auto params = take({1, 514, g.yh, g.yw}, false);
        auto common = take({1, 256, g.yh, g.yw}, false);
        auto indexes = take(reduced, !ahead, index_type);
        auto means = take(reduced, host);
        auto q = take({1, 1, g.yh, g.yw}, y != nullptr);
        if (!ref || !par || !params || !common || !indexes || !means || !q) return fail("cannot allocate I-frame tensors");
        auto last = submit("i_prior", {{"z_fixed", &z}, {"latent_ref", &ref.value()}, {"parity", &par.value()}},
                           {{"params", &params.value()}, {"common", &common.value()}, {"indexes", &indexes.value()},
                            {"means", &means.value()}, {"q", &q.value()}});
        if (!last) return last.error();
        IntraResult result;
        const std::vector<double>* y_scaled = nullptr;
        std::optional<Buffer> steps;
        if (y != nullptr) {  // y q_enc, q_enc = 1.5 sigmoid(q) + 0.5 (encoder only)
            if (auto ready = queue_.wait(last.value()); !ready) return ready.error();
            const auto plane = static_cast<std::size_t>(g.yh) * static_cast<std::size_t>(g.yw);
            std::vector<double> factor(plane);
            for (std::size_t i = 0; i < plane; ++i) {
                factor[i] = 1.5 / (1.0 + std::exp(-static_cast<double>(q.value().ints()[i]) / static_cast<double>(one))) + 0.5;
            }
            if (ahead) {
                auto taken = take({1, 1, g.yh, g.yw}, true);
                if (!taken) return taken.error();
                steps = std::move(taken.value());
                std::transform(factor.begin(), factor.end(), steps->ints().begin(),
                               [](double f) { return static_cast<std::int32_t>(std::lround(static_cast<double>(one) / f)); });
            } else {
                scaled_.resize(y->count());
                const auto values = y->halves();
                for (std::size_t i = 0; i < values.size(); ++i) {
                    scaled_[i] = static_cast<double>(host_ops::to_float(values[i])) * factor[i % plane];
                }
                y_scaled = &scaled_;
            }
        }
        std::optional<Buffer> y_hat;
        auto symbols = take(reduced, !ahead, symbol_type);
        if (!symbols) return symbols.error();
        for (int k = 0;; ++k) {
            Result<void> coded{};
            if (ahead) {
                coded = choose_ahead("i_symbols_" + std::to_string(k),
                                     {{"y", y}, {"steps", &*steps}, {"means", &means.value()}, {"indexes", &indexes.value()}},
                                     symbols.value(), result.rows);
            } else {
                coded = queue_.wait(last.value());
                if (coded) {
                    coded = code(Step{4, k}, g, 256, last.value(), indexes.value(), means.value(), symbols.value(), y_scaled,
                                 result.rows, decode);
                }
            }
            if (!coded) return coded.error();
            if (k == 3) break;
            auto next = take({1, 256, g.yh, g.yw}, false);
            auto next_indexes = take(reduced, !ahead, index_type);
            auto next_means = take(reduced, host);
            if (!next || !next_indexes || !next_means) return fail("cannot allocate I-frame tensors");
            Tensors in{{"symbols", &symbols.value()}, {"symbol_means", &means.value()},
                                 {"common", &common.value()}, {"parity", &par.value()}};
            if (y_hat) in.push_back({"y_hat", &*y_hat});
            last = submit("i_spatial_prior_" + std::to_string(k + 1), in,
                          {{"y_hat_next", &next.value()}, {"indexes", &next_indexes.value()}, {"means", &next_means.value()}});
            if (!last) return last.error();
            y_hat = std::move(next.value());
            indexes = std::move(next_indexes);
            means = std::move(next_means);
            symbols = take(reduced, !ahead, symbol_type);
            if (!symbols) return symbols.error();
        }
        auto picture = take({1, 3, g.padded_height, g.padded_width}, !chooses_intra_);  // which includes to convert it
        auto qp_t = qp_tensor(qp);
        if (!picture || !qp_t) return fail("cannot allocate the I-frame picture");
        last = submit("i_synthesis",
                      {{"y_hat", &*y_hat}, {"symbols", &symbols.value()}, {"symbol_means", &means.value()},
                       {"params", &params.value()}, {"qp", &qp_t.value()}, {"parity", &par.value()}},
                      {{"frame", &picture.value()}});
        if (!last) return last.error();
        result.done = last.value();
        result.picture = std::move(picture.value());
        return result;
    }

    // The I-frame to show, once it is there.
    Result<Frame> display(const IntraResult& coded, const Geometry& g, Timestamp timestamp) {
        if (!chooses_intra_) {
            if (auto ready = queue_.wait(coded.done); !ready) return ready.error();
            return display(coded.picture, g, timestamp);
        }
        const auto u8 = api::TensorDataType::uint8;
        auto luma = take({1, 1, g.padded_height, g.padded_width}, true, u8);
        auto chroma = take({1, 2, g.padded_height / 2, g.padded_width / 2}, true, u8);
        if (!luma || !chroma) return fail("cannot allocate the shown picture");
        auto ran = run("i_display", {{"frame", &coded.picture}}, {{"luma", &luma.value()}, {"chroma", &chroma.value()}});
        if (!ran) return ran.error();
        return display(luma.value(), chroma.value(), g, timestamp);
    }

    Result<CodecEncodeResult> encode_intra(const Frame& frame, const SequenceStateView& state) {
        const auto g = Geometry::of(frame.width(), frame.height());
        const auto never = [](auto&) -> Result<std::vector<std::int8_t>> { return fail("decode"); };
        std::optional<Analysed> ahead;
        std::vector<std::int8_t> z_symbols;
        const auto code_picture = [&]() -> Result<IntraResult> {
            if (chooses_intra_) {
                auto analysed = analyse_ahead(frame, g, qp_, nullptr);
                if (!analysed) return analysed.error();
                ahead = std::move(analysed.value());
                return intra(g, qp_, ahead->z, &ahead->y, never);
            }
            auto analysed = analyse(frame, g, true, qp_, nullptr);
            if (!analysed) return analysed.error();
            z_symbols = std::move(analysed.value().second);
            auto z = z_fixed(z_symbols, g);
            if (!z) return z.error();
            return intra(g, qp_, z.value(), &analysed.value().first, never);
        };
        auto coded = code_picture();
        if (!coded) return coded.error();
        const bool two_coders = static_cast<std::uint64_t>(g.width) * static_cast<std::uint64_t>(g.height) >= 1280ULL * 720ULL;
        auto begun = intra_.begin_encode(two_coders);
        if (!begun) return begun.error();
        if (ahead) {
            auto z = coded_z(*ahead);
            if (!z) return z.error();
            z_symbols = std::move(z.value());
        }
        auto encoded_z = intra_.encode_z(z_symbols, qp_, g.z_per_channel());
        if (!encoded_z) return encoded_z.error();
        if (auto encoded_y = encode_rows(intra_, coded.value().rows); !encoded_y) return encoded_y.error();
        auto payload = intra_.finish_encode(frame.width(), frame.height(), qp_, two_coders);
        if (!payload) return payload.error();
        Frame shown;  // like that of a P-frame, only to verify the encoder
        if (verify_) {
            auto picture = display(coded.value(), g, frame.timestamp());
            if (!picture) return picture.error();
            shown = std::move(picture.value());
        }
        reset_encoder();
        encoder_.frame = std::move(coded.value().picture);
        encoder_.semantics.commit(state, false);
        return CodecEncodeResult{std::move(payload.value()), std::move(shown), {}, qp_};
    }

    Result<CodecDecodeResult> decode_intra(std::span<const std::byte> payload, Timestamp timestamp,
                                           const SequenceStateView& state) {
        auto parsed = intra_.parse_payload(payload);
        if (!parsed) return parsed.error();
        const auto info = parsed.value();
        const auto g = Geometry::of(info.width, info.height);
        auto begun = intra_.begin_decode(info);
        if (!begun) return begun.error();
        auto symbols = intra_.decode_z(128 * g.z_per_channel(), info.qp, g.z_per_channel());
        if (!symbols) return symbols.error();
        auto z = z_fixed(symbols.value(), g);
        if (!z) return z.error();
        auto decoded = intra(g, info.qp, z.value(), nullptr,
                             [&](std::span<std::uint8_t> indexes) {
                                 if (info.skips_latents) leave_out(indexes);
                                 return intra_.decode_y(indexes);
                             });
        if (!decoded) return decoded.error();
        auto ended = intra_.end_decode();
        if (!ended) return ended.error();
        auto shown = display(decoded.value(), g, timestamp);
        if (!shown) return shown.error();
        reset_decoder();
        decoder_.frame = std::move(decoded.value().picture);
        decoder_.semantics.commit(state, false);
        return CodecDecodeResult{std::move(shown.value()), {}};
    }

    // ---- P-frames ----
    struct Context final {
        Buffer temporal;
        Buffer context;
        std::vector<std::pair<std::string, Buffer>> rest;  // the tensors on the way to the context still to compute
        Buffer reached;                                    // and the one computed last
        std::string at;
    };

    std::array<std::int64_t, 4> eighth(std::int64_t channels, const Geometry& g) const {
        return {1, channels, g.padded_height / 8, g.padded_width / 8};
    }

    // Computes what the next picture will need of a new reference feature: what both outputs of the extractor share,
    // and the context itself for the encoder, whose first stage reads it.
    Result<void> prepare(Reference& reference, const Geometry& g, bool with_context) {
        if (!parts_) return {};
        auto shared = take(eighth(parts_->shared.channels, g), false);
        if (!shared) return shared.error();
        Tensors out{{parts_->shared.name, &shared.value()}};
        std::optional<Buffer> context;
        if (with_context) {
            auto taken = take(eighth(256, g), false);
            if (!taken) return taken.error();
            context = std::move(taken.value());
            out.push_back({"context", &*context});
        }
        auto submitted = submit("p_reference_feature", {{"feature", &*reference.feature}}, out);
        if (!submitted) return submitted.error();
        reference.shared = std::move(shared.value());
        reference.context = std::move(context);
        return {};
    }

    static void replace(Reference& current, codec::EarlierStates<Reference>& before, Reference next) {
        std::swap(current, next);
        next.shared.reset();  // can be computed again
        next.context.reset();
        before.add(std::move(next));
    }

    // Submits the next part of the context, if there is any left.
    Result<void> advance(Context& ctx) {
        if (ctx.rest.empty()) return {};
        auto [name, buffer] = std::move(ctx.rest.front());
        ctx.rest.erase(ctx.rest.begin());
        auto submitted = submit("p_reference_feature", {{ctx.at, &ctx.reached}}, {{name, &buffer}});
        if (!submitted) return submitted.error();
        ctx.at = std::move(name);
        ctx.reached = std::move(buffer);
        return {};
    }

    // The prior's context, submitted, and the synthesis's or the encoder's, submitted too unless `in_parts` leaves
    // that to advance().
    Result<Context> context(Reference& reference, bool use_frame, std::uint32_t qp, const Geometry& g, bool in_parts) {
        auto temporal = take(eighth(256, g), false);
        auto context = take(eighth(256, g), false);
        auto qp_t = qp_tensor(qp);
        if (!temporal || !context || !qp_t) return fail("cannot allocate the P-frame context");
        if (use_frame && !reference.frame && reference.feature) {  // a reset: the exact picture of the feature
            auto frame = take({1, 3, g.padded_height, g.padded_width}, false);
            auto last_qp = qp_tensor(reference.qp);
            if (!frame || !last_qp) return fail("cannot allocate the reset picture");
            auto reset = submit("p_reset_frame", {{"feature", &*reference.feature}, {"qp", &last_qp.value()}},
                                {{"frame", &frame.value()}});
            if (!reset) return reset.error();
            reference.frame = std::move(frame.value());
        }
        if (use_frame && !reference.frame) return fail("no reference picture");
        if (!use_frame && !reference.feature) return fail("no reference feature");
        Context result{std::move(temporal.value()), std::move(context.value()), {}, {}, {}};
        if (use_frame || !parts_) {
            auto whole = submit(use_frame ? "p_reference_frame" : "p_reference_feature",
                                {use_frame ? Bind{"frame", &*reference.frame} : Bind{"feature", &*reference.feature},
                                 {"qp", &qp_t.value()}},
                                {{"temporal_context", &result.temporal}, {"context", &result.context}});
            if (!whole) return whole.error();
            return result;
        }
        if (!reference.shared) {
            if (auto prepared = prepare(reference, g, !in_parts); !prepared) return prepared.error();
        }
        auto scaled = submit("p_reference_feature", {{parts_->shared.name, &*reference.shared}, {"qp", &qp_t.value()}},
                             {{"temporal_context", &result.temporal}});
        if (!scaled) return scaled.error();
        if (reference.context) {
            result.context = *reference.context;
            return result;
        }
        auto middle = take(eighth(parts_->middle.channels, g), false);
        if (!middle) return middle.error();
        result.at = parts_->shared.name;
        result.reached = *reference.shared;
        result.rest = {{parts_->middle.name, std::move(middle.value())}, {"context", result.context}};
        return result;
    }

    struct PredictedResult final {
        Buffer luma;  // the shown picture, 8-bit 4:2:0 at the padded size
        Buffer chroma;
        Buffer feature;
        Rows rows;
        api::Completion done;  // of everything above, still to wait for
    };

    template <typename Decode>
    // show: also the P picture (the decoder; the encoder when it verifies its reconstruction).
    // y: the encoder's, in host memory when the host chooses the symbols; `decode` reads them otherwise.
    Result<PredictedResult> predicted(const Geometry& g, std::uint32_t qp, Context& ctx, const Buffer& z,
                                      const Buffer* y, bool show, Decode&& decode) {
        const bool ahead = y != nullptr && !y->host;
        const bool host = y != nullptr && y->host;  // which then reads q and the means
        const std::array<std::int64_t, 4> reduced{1, 64, g.yh, g.yw};
        auto ref = latent_ref(g);
        auto par = parity(g);
        auto params = take({1, 384, g.yh, g.yw}, false);
        // What the host reads or writes of them.
        const auto index_type = ahead ? api::TensorDataType::int32 : for_indexes;
        const auto symbol_type = ahead ? api::TensorDataType::int32 : for_symbols;
        auto indexes = take(reduced, !ahead, index_type);
        auto means = take(reduced, host);
        auto q_dec = take({1, 128, g.yh, g.yw}, host);
        auto symbols = take(reduced, !ahead, symbol_type);
        if (!ref || !par || !params || !indexes || !means || !q_dec || !symbols) {
            return fail("cannot allocate P-frame tensors");
        }
        auto prior = submit("p_prior",
                            {{"z_fixed", &z}, {"temporal_context", &ctx.temporal}, {"latent_ref", &ref.value()},
                             {"parity", &par.value()}},
                            {{"params", &params.value()}, {"indexes", &indexes.value()}, {"means", &means.value()},
                             {"q", &q_dec.value()}});
        if (!prior) return prior.error();
        PredictedResult result;
        const std::vector<double>* scaled = nullptr;
        // The symbols of spatial step k, whose indexes and means the stage `last` computes.
        const auto choose = [&](int k, const api::Completion& last, const Buffer& index, const Buffer& mean,
                                const Buffer& symbol) -> Result<void> {
            if (ahead) {
                return choose_ahead("p_symbols_" + std::to_string(k),
                                    {{"y", y}, {"q", &q_dec.value()}, {"means", &mean}, {"indexes", &index}}, symbol, result.rows);
            }
            if (auto more = advance(ctx); !more) return more;
            if (auto ready = queue_.wait(last); !ready) return ready;
            if (host && k == 0) {  // y / max(q_dec, 0.5)
                scaled_.resize(y->count());
                const auto values = y->halves();
                for (std::size_t i = 0; i < values.size(); ++i) {
                    const double q = std::max(static_cast<double>(q_dec.value().ints()[i]) / static_cast<double>(one), 0.5);
                    scaled_[i] = static_cast<double>(host_ops::to_float(values[i])) / q;
                }
                scaled = &scaled_;
            }
            return code(Step{2, k}, g, 128, last, index, mean, symbol, scaled, result.rows, decode);
        };
        auto coded = choose(0, prior.value(), indexes.value(), means.value(), symbols.value());
        if (!coded) return coded.error();
        auto y_hat = take({1, 128, g.yh, g.yw}, false);
        auto indexes_1 = take(reduced, !ahead, index_type);
        auto means_1 = take(reduced, host);
        auto symbols_1 = take(reduced, !ahead, symbol_type);
        if (!y_hat || !indexes_1 || !means_1 || !symbols_1) return fail("cannot allocate P-frame tensors");
        auto spatial = submit("p_spatial_prior",
                              {{"symbols", &symbols.value()}, {"symbol_means", &means.value()}, {"params", &params.value()},
                               {"parity", &par.value()}},
                              {{"y_hat_next", &y_hat.value()}, {"indexes", &indexes_1.value()}, {"means", &means_1.value()}});
        if (!spatial) return spatial.error();
        coded = choose(1, spatial.value(), indexes_1.value(), means_1.value(), symbols_1.value());
        if (!coded) return coded.error();
        auto feature = take({1, 256, g.padded_height / 8, g.padded_width / 8}, false);
        const auto u8 = api::TensorDataType::uint8;
        auto luma = take({1, 1, g.padded_height, g.padded_width}, true, u8);
        auto chroma = take({1, 2, g.padded_height / 2, g.padded_width / 2}, true, u8);
        auto qp_t = qp_tensor(qp);
        if (!feature || !luma || !chroma || !qp_t) return fail("cannot allocate the P-frame outputs");
        auto last = submit("p_synthesis",
                           {{"y_hat", &y_hat.value()}, {"symbols", &symbols_1.value()}, {"symbol_means", &means_1.value()},
                            {"params", &params.value()}, {"context", &ctx.context}, {"qp", &qp_t.value()},
                            {"parity", &par.value()}},
                           {{"feature", &feature.value()}});
        if (!last) return last.error();
        result.done = last.value();
        result.feature = std::move(feature.value());
        if (!show) return result;
        auto q = scales_by_qp_ ? std::move(qp_t) : scales(predicted_.reconstruction_quantization(), 320, qp);
        if (!q) return q.error();
        last = submit("p_display", {{"feature", &result.feature}, {scales_by_qp_ ? "qp" : "q_recon", &q.value()}},
                      {{"luma", &luma.value()}, {"chroma", &chroma.value()}});
        if (!last) return last.error();
        result.done = last.value();
        result.luma = std::move(luma.value());
        result.chroma = std::move(chroma.value());
        return result;
    }

    Result<CodecEncodeResult> encode_predicted(const Frame& frame, const SequenceStateView& state) {
        const auto g = Geometry::of(frame.width(), frame.height());
        auto decision = predicted_.select_frame(qp_, state, encoder_.semantics);
        if (!decision) return decision.error();
        const auto qp = decision.value().qp;
        auto ctx = context(encoder_, decision.value().use_frame_reference, qp, g, false);
        if (!ctx) return ctx.error();
        std::vector<std::int8_t> z_symbols;
        std::optional<Analysed> ahead;
        const auto code_picture = [&]() -> Result<PredictedResult> {
            const auto never = [](auto&) -> Result<std::vector<std::int8_t>> { return fail("decode"); };
            if (chooses_predicted_) {
                auto analysed = analyse_ahead(frame, g, qp, &ctx.value().context);
                if (!analysed) return analysed.error();
                ahead = std::move(analysed.value());
                return predicted(g, qp, ctx.value(), ahead->z, &ahead->y, verify_, never);
            }
            auto analysed = analyse(frame, g, false, qp, &ctx.value().context);
            if (!analysed) return analysed.error();
            z_symbols = std::move(analysed.value().second);
            auto z = z_fixed(z_symbols, g);
            if (!z) return z.error();
            return predicted(g, qp, ctx.value(), z.value(), &analysed.value().first, verify_, never);
        };
        auto coded = code_picture();
        if (!coded) return coded.error();
        Reference next;
        next.feature = std::move(coded.value().feature);
        next.qp = qp;
        const auto following = state.frame_index + 1U;
        if ((gop_size_ == 0U || following % gop_size_ != 0U) && !PredictedOrchestration::resets_feature(following)) {
            if (auto prepared = prepare(next, g, true); !prepared) return prepared.error();
        }
        const bool two_coders = predicted_.needs_two_coders(frame.width(), frame.height(), decision.value().use_frame_reference);
        auto begun = predicted_.begin_encode(two_coders);
        if (!begun) return begun.error();
        if (ahead) {
            auto z = coded_z(*ahead);
            if (!z) return z.error();
            z_symbols = std::move(z.value());
        }
        auto encoded_z = predicted_.encode_z(z_symbols, qp, g.z_per_channel());
        if (!encoded_z) return encoded_z.error();
        if (auto encoded_y = encode_rows(predicted_, coded.value().rows); !encoded_y) return encoded_y.error();
        auto payload = predicted_.finish_encode(frame.width(), frame.height(), qp, two_coders,
                                                decision.value().use_frame_reference);
        if (!payload) return payload.error();
        // The payload does not depend on the stages still running, which prepare the next picture. Should one of them
        // fail, the next call says so, or flush().
        Frame shown;  // like native: a P reconstruction only when the encoder verifies it
        if (verify_) {
            if (auto done = queue_.wait(coded.value().done); !done) return done.error();
            auto picture = display(coded.value().luma, coded.value().chroma, g, frame.timestamp());
            if (!picture) return picture.error();
            shown = std::move(picture.value());
        }
        next.semantics = encoder_.semantics;
        next.semantics.commit(state, true);
        replace(encoder_, encoder_before_, std::move(next));
        return CodecEncodeResult{std::move(payload.value()), std::move(shown), {}, qp};
    }

    Result<CodecDecodeResult> decode_predicted(std::span<const std::byte> payload, Timestamp timestamp,
                                               const SequenceStateView& state) {
        auto parsed = predicted_.parse_payload(payload);
        if (!parsed) return parsed.error();
        const auto info = parsed.value();
        auto valid = predicted_.validate_decode_reference(info.use_frame_reference, state, decoder_.semantics);
        if (!valid) return valid.error();
        const auto g = Geometry::of(info.width, info.height);
        auto begun = predicted_.begin_decode(info);
        if (!begun) return begun.error();
        auto symbols = predicted_.decode_z(128 * g.z_per_channel(), info.qp, g.z_per_channel());
        if (!symbols) return symbols.error();
        auto z = z_fixed(symbols.value(), g);
        if (!z) return z.error();
        auto ctx = context(decoder_, info.use_frame_reference, info.qp, g, true);
        if (!ctx) return ctx.error();
        auto decoded = predicted(g, info.qp, ctx.value(), z.value(), nullptr, true,
                                 [&](std::span<std::uint8_t> indexes) {
                                     if (info.skips_latents) leave_out(indexes);
                                     return predicted_.decode_y(indexes);
                                 });
        if (!decoded) return decoded.error();
        auto ended = predicted_.end_decode();
        if (!ended) return ended.error();
        Reference next;
        next.feature = std::move(decoded.value().feature);
        next.qp = info.qp;
        if (!PredictedOrchestration::resets_feature(state.frame_index + 1U)) {
            if (auto prepared = prepare(next, g, false); !prepared) return prepared.error();
        }
        if (auto done = queue_.wait(decoded.value().done); !done) return done.error();
        auto shown = display(decoded.value().luma, decoded.value().chroma, g, timestamp);
        if (!shown) return shown.error();
        next.semantics = decoder_.semantics;
        next.semantics.commit(state, true);
        replace(decoder_, decoder_before_, std::move(next));
        return CodecDecodeResult{std::move(shown.value()), {}};
    }

    std::shared_ptr<api::IProviderSession> session_;
    codec::fx::Stages stages_;
    codec::fx::Queue queue_;
    codec::fx::BufferPool pool_;
    // A tensor inside p_reference_feature, at an eighth of the picture's size.
    struct Part final {
        std::string name;
        std::int64_t channels{0};
    };
    struct Parts final {
        Part shared;
        Part middle;
    };
    std::optional<Parts> parts_;  // when the provider can split the stage
    std::map<std::array<int, 4>, std::vector<std::uint32_t>> active_;
    std::optional<Buffer> parity_;
    std::vector<double> scaled_;  // the encoder's y / step size, reused across frames
    IntraOrchestration intra_;
    PredictedOrchestration predicted_;
    Reference encoder_;
    Reference decoder_;
    codec::EarlierStates<Reference> encoder_before_;
    codec::EarlierStates<Reference> decoder_before_;
    std::uint32_t qp_{};
    std::uint32_t gop_size_{};
    bool verify_{};
    bool chooses_intra_{};  // whether the provider chooses the encoder's symbols and converts the picture,
    bool chooses_predicted_{};  // and whether it does the first of P pictures
    bool scales_by_qp_{};       // whether p_encode and p_display read the QP
    Result<void> encodes_;      // or why the provider can only decode
};

}  // namespace

Result<std::unique_ptr<codec::CodecBackend>> make_fx_backend(std::shared_ptr<api::IProviderSession> session) {
    if (!session) return fail("the fx backend needs a provider session");
    return std::unique_ptr<codec::CodecBackend>(std::make_unique<FxBackend>(std::move(session)));
}

}  // namespace nvcr::dcvcrt
