#include "nvcr/dcvcuf/adapter.hpp"

#include "../codec/earlier_states.hpp"
#include "../codec/stream_numerics.hpp"
#include "execution_session.hpp"
#include "fx_session.hpp"
#include "numerics.hpp"
#include "tensorrt_session.hpp"

#include "nvcr/bitstream/access_unit.hpp"
#include "nvcr/dcvcuf/backend.hpp"
#include "nvcr/numerics/profiles.hpp"
#include "nvcr/runtime/registry.hpp"
#include "nvcr/statistics/statistics.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <utility>
#include <vector>

namespace nvcr::dcvcuf {
namespace {

constexpr std::array<std::byte, 4> intra_magic{
    std::byte{'U'}, std::byte{'F'}, std::byte{'I'}, std::byte{'1'}};
constexpr std::array<std::byte, 4> predicted_magic{
    std::byte{'U'}, std::byte{'F'}, std::byte{'P'}, std::byte{'1'}};

Error codec_error(ErrorCode code, std::string message) {
    return Error(code, std::move(message), "dcvcuf");
}

void append_u64(std::vector<std::byte>& output, std::uint64_t value) {
    for (unsigned shift = 0; shift < 64; shift += 8)
        output.push_back(static_cast<std::byte>((value >> shift) & 0xffU));
}

std::uint64_t read_u64(std::span<const std::byte> input, std::size_t offset) {
    std::uint64_t value = 0;
    for (unsigned shift = 0; shift < 64; shift += 8)
        value |= static_cast<std::uint64_t>(
                     std::to_integer<std::uint8_t>(input[offset + shift / 8]))
                 << shift;
    return value;
}

// Little-endian base 128, as in NVCS records. Changes of either sign stay short.
void append_change(std::vector<std::byte>& output, std::uint64_t change) {
    auto value = (change << 1U) ^ (0U - (change >> 63U));
    for (; value >= 0x80U; value >>= 7U) output.push_back(static_cast<std::byte>(value | 0x80U));
    output.push_back(static_cast<std::byte>(value));
}

std::optional<std::uint64_t> read_change(std::span<const std::byte> input, std::size_t& offset) {
    std::uint64_t value = 0;
    for (unsigned shift = 0; shift < 64U && offset < input.size(); shift += 7U) {
        const auto byte = std::to_integer<std::uint64_t>(input[offset++]);
        if (shift == 63U && byte > 1U) return std::nullopt;
        value |= (byte & 0x7FU) << shift;
        if (byte < 0x80U) return (value >> 1U) ^ (0U - (value & 1U));
    }
    return std::nullopt;
}

// Upstream test_video.py schedule: frame types are decided once per step (one
// intra frame or one eight-frame HT-S group), and HT-S feature memory resets
// when the group ends at an index congruent to 1 modulo this interval. Every
// intra frame starts the schedule again. Upstream keeps counting: after its
// second intra frame neither an intra frame nor a reset falls due again, and
// quality collapses.
constexpr std::uint64_t group_frames = 8;
// The interval upstream recommends. Its test script defaults to 32, which costs 5 to 29 % more bits; without a reset
// for 256 frames quality collapses. Decoders follow the flag in each group, so an encoder is free to choose.
constexpr std::uint64_t reset_interval = 128;
constexpr std::uint32_t max_qp = 63;  // rows of the q-scale tables

// Predicted payload flag byte; the upstream UF stream carries the same bit.
constexpr std::uint8_t reset_feature_memory_flag = 0x01;
// Intra payload flag byte, for the whole sequence (fx_lowest_coded_index). Sessions that do not know it refuse the unit.
constexpr std::uint8_t skips_latents_flag = 0x02;
// UF splits a frame's entropy stream over 1-8 coders (upstream MAX_EC_PARALLEL).
constexpr std::uint8_t max_entropy_parallel = 8;
// The head byte of a compact unit's payload has the number of frames and of coders, each less one, in three bits.
constexpr std::uint8_t compact_coders_shift = 3;
constexpr std::uint8_t compact_reset_flag = 0x40;
constexpr std::uint8_t compact_uneven_flag = 0x80;

struct CodecPayload final {
    std::uint8_t entropy_parallel{};
    bool reset_feature_memory{};
    bool skips_latents{};
    std::vector<Timestamp> timestamps;
    std::span<const std::byte> bitstream;
};

std::vector<std::byte> make_intra_payload(const Encoded& encoded, Timestamp timestamp) {
    std::vector<std::byte> output;
    output.reserve(16 + encoded.bitstream.size());
    output.insert(output.end(), intra_magic.begin(), intra_magic.end());
    output.insert(output.end(), {std::byte{1}, static_cast<std::byte>(encoded.entropy_parallel),
                                 static_cast<std::byte>(encoded.skips_latents ? skips_latents_flag : 0U),
                                 std::byte{0}});
    append_u64(output, static_cast<std::uint64_t>(timestamp.count()));
    output.insert(output.end(), encoded.bitstream.begin(), encoded.bitstream.end());
    return output;
}

// The packet has the first frame's time. The others follow at equal distances, which is one number, or else each
// distance is the change of the one before.
std::vector<std::byte> make_compact_payload(
    const Encoded& encoded, std::span<const Timestamp> timestamps, bool reset_feature_memory) {
    std::vector<std::uint64_t> distances;
    for (std::size_t index = 1; index < timestamps.size(); ++index)
        distances.push_back(static_cast<std::uint64_t>(timestamps[index].count()) -
                            static_cast<std::uint64_t>(timestamps[index - 1U].count()));
    const bool uneven =
        std::adjacent_find(distances.begin(), distances.end(), std::not_equal_to<>()) != distances.end();
    std::vector<std::byte> output;
    output.reserve(16 + encoded.bitstream.size());
    output.push_back(static_cast<std::byte>(
        (timestamps.size() - 1U) |
        static_cast<std::size_t>(encoded.entropy_parallel - 1U) << compact_coders_shift |
        (reset_feature_memory ? compact_reset_flag : 0U) | (uneven ? compact_uneven_flag : 0U)));
    std::uint64_t last = 0;
    for (const auto distance : distances) {
        append_change(output, distance - last);
        last = distance;
        if (!uneven) break;
    }
    output.insert(output.end(), encoded.bitstream.begin(), encoded.bitstream.end());
    return output;
}

Result<CodecPayload> parse_compact_payload(std::span<const std::byte> payload, Timestamp first) {
    const auto head = std::to_integer<std::uint8_t>(payload.front());
    const std::size_t count = (head & 7U) + 1U;
    const bool uneven = (head & compact_uneven_flag) != 0;
    CodecPayload parsed;
    parsed.entropy_parallel = static_cast<std::uint8_t>(((head >> compact_coders_shift) & 7U) + 1U);
    parsed.reset_feature_memory = (head & compact_reset_flag) != 0;
    parsed.timestamps.push_back(first);
    auto time = static_cast<std::uint64_t>(first.count());
    std::uint64_t distance = 0;
    std::size_t offset = 1;
    for (std::size_t index = 1; index < count; ++index) {
        if (index == 1U || uneven) {
            const auto change = read_change(payload, offset);
            if (!change)
                return codec_error(ErrorCode::malformed_bitstream, "invalid DCVC-UF frame times");
            distance += *change;
        }
        time += distance;
        parsed.timestamps.emplace_back(static_cast<Timestamp::rep>(time));
    }
    parsed.bitstream = payload.subspan(offset);
    if (parsed.bitstream.empty())
        return codec_error(ErrorCode::malformed_bitstream, "DCVC-UF payload has no entropy stream");
    return parsed;
}

// The payload of a full unit. NVCR up to 1.9.3 wrote every group like this.
Result<CodecPayload> parse_payload(
    FrameType type, std::span<const std::byte> payload) {
    const auto& magic = type == FrameType::intra ? intra_magic : predicted_magic;
    if (payload.size() < 17 ||
        !std::equal(magic.begin(), magic.end(), payload.begin())) {
        return codec_error(
            ErrorCode::malformed_bitstream, "invalid DCVC-UF codec payload header");
    }
    const auto count = std::to_integer<std::uint8_t>(payload[4]);
    const auto entropy_parallel = std::to_integer<std::uint8_t>(payload[5]);
    const auto flags = std::to_integer<std::uint8_t>(payload[6]);
    const auto allowed_flags =
        type == FrameType::intra ? skips_latents_flag : reset_feature_memory_flag;
    if ((flags & ~allowed_flags) != 0 || payload[7] != std::byte{0} ||
        entropy_parallel == 0 || entropy_parallel > max_entropy_parallel ||
        count == 0 || count > 8 ||
        (type == FrameType::intra && count != 1)) {
        return codec_error(
            ErrorCode::malformed_bitstream, "invalid DCVC-UF payload fields");
    }
    const auto header = 8U + static_cast<std::size_t>(count) * 8U;
    if (payload.size() <= header) {
        return codec_error(
            ErrorCode::malformed_bitstream, "DCVC-UF payload has no entropy stream");
    }
    CodecPayload parsed;
    parsed.entropy_parallel = entropy_parallel;
    parsed.reset_feature_memory = (flags & reset_feature_memory_flag) != 0;
    parsed.skips_latents = (flags & skips_latents_flag) != 0;
    parsed.timestamps.reserve(count);
    for (std::size_t index = 0; index < count; ++index)
        parsed.timestamps.emplace_back(static_cast<Timestamp::rep>(
            read_u64(payload, 8U + index * 8U)));
    parsed.bitstream = payload.subspan(header);
    return parsed;
}

// Exact streams state their numerics on intra units; the HT-S groups of the
// sequence inherit it, and like DCVC-RT's predicted units state only what the
// intra unit does not.
Result<Packet> wrap_access_unit(
    const RuntimeConfiguration& configuration, const codec::StreamNumerics& numerics,
    codec::SentUnits& sent, std::uint64_t index, FrameType type, std::uint32_t width, std::uint32_t height,
    Timestamp timestamp, std::vector<std::byte> payload) {
    const auto max_bytes = configuration.runtime.max_packet_bytes;
    const bool intra = type == FrameType::intra;
    AccessUnit access_unit{
        configuration.stream.bitstream_model_id,
        width,
        height,
        configuration.codec.intra_qp,
        type,
        intra,
        std::move(payload)};
    if (intra) sent.intra(timestamp);
    else sent.predicted(access_unit, timestamp);
    auto serialized = !intra ? AccessUnitIO::serialize_compact(access_unit, max_bytes)
        : numerics.exact()
        ? numerics.serialize_random_access(std::move(access_unit), configuration.codec.id, index,
                                           configuration.codec.kept_states, max_bytes)
        : AccessUnitIO::serialize(access_unit, max_bytes);
    if (!serialized) return serialized.error();
    return Packet(std::move(serialized.value()), timestamp, type);
}

class Encoder final : public IEncoderSession {
public:
    Encoder(
        RuntimeConfiguration configuration,
        std::shared_ptr<ExecutionSession> provider,
        std::shared_ptr<Statistics> statistics, codec::StreamNumerics numerics)
        : configuration_(std::move(configuration)),
          provider_(std::move(provider)),
          statistics_(std::move(statistics)),
          numerics_(std::move(numerics)),
          sent_(configuration_.codec.kept_states) {}

    Result<void> send_frame(const Frame& frame) override {
        if (flushed_)
            return codec_error(ErrorCode::invalid_state, "encoder is flushed");
        auto valid = validate_frame(frame);
        if (!valid) return valid.error();

        if (starts_sequence()) {
            const auto started = std::chrono::steady_clock::now();
            auto encoded = provider_->encode_intra(
                frame, configuration_.codec.intra_qp);
            if (!encoded) return encoded.error();
            auto packet = wrap_access_unit(
                configuration_, numerics_, sent_, frame_index_, FrameType::intra, frame.width(), frame.height(),
                frame.timestamp(), make_intra_payload(encoded.value(), frame.timestamp()));
            if (!packet) return packet.error();
            statistics_->record_encode(
                packet.value().size(),
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - started));
            outputs_.push_back(std::move(packet.value()));
            step_index_ = 1;
        } else {
            add(frame);
            if (waiting_ == group_frames) {
                auto emitted = emit_predicted();
                if (!emitted) return emitted.error();
            }
        }
        ++frame_index_;
        return {};
    }

    Result<Packet> receive_access_unit() override {
        if (!outputs_.empty()) {
            Packet output = std::move(outputs_.front());
            outputs_.pop_front();
            return output;
        }
        if (flushed_)
            return codec_error(ErrorCode::end_of_stream, "encoder is drained");
        return codec_error(ErrorCode::try_again, "encoder needs more input");
    }

    Result<void> flush() override {
        if (flushed_) return {};
        if (waiting_ > 0U) {
            const auto valid_count = waiting_;
            while (waiting_ < group_frames) add(pending_[waiting_ - 1U]);
            auto emitted = emit_predicted(valid_count);
            if (!emitted) return emitted.error();
        }
        flushed_ = true;
        sent_.reset();
        return provider_->reset_encoder_state();
    }

    Result<void> reset() override {
        waiting_ = 0;
        outputs_.clear();
        sent_.reset();
        frame_index_ = 0;
        step_index_ = 0;
        flushed_ = false;
        return provider_->reset_encoder_state();
    }

    // Like upstream, only the first frame of a step can start an intra
    // frame; frames inside an open HT-S group always join that group.
    bool starts_sequence() const override {
        const auto period = static_cast<std::uint64_t>(configuration_.codec.gop_size);
        return waiting_ == 0U &&
            (step_index_ == 0 || period == 1 ||
             (period > 1 && step_index_ != 1 && step_index_ % period == 1));
    }

    Result<void> set_qp(std::uint32_t qp) override {
        configuration_.codec.intra_qp = qp;
        return {};
    }

    // docs/spec/dcvc-uf-v1.md is about exact streams only.
    Result<std::vector<std::byte>> stream_header() const override {
        if (!numerics_.exact()) return std::vector<std::byte>{};
        return StreamHeaderIO::serialize(
            numerics_.header(configuration_.codec.id, configuration_.stream.bitstream_model_id));
    }

    // Frames that wait for their group to be complete stay in it.
    Result<bool> return_to(Timestamp last_decoded) override {
        const auto units = sent_.go_back(last_decoded);
        if (!units) return false;
        if (*units > 0U) {
            if (auto rewound = provider_->rewind_encoder(*units); !rewound) return rewound.error();
            step_index_ -= *units * group_frames;  // the schedule goes on as if those groups had never been
        }
        return true;
    }

private:
    void add(const Frame& frame) {
        if (waiting_ < pending_.size()) pending_[waiting_] = frame;
        else pending_.push_back(frame);
        ++waiting_;
    }

    Result<void> validate_frame(const Frame& frame) {
        if (frame.pixel_format() != PixelFormat::yuv420p8 ||
            frame.width() == 0 || frame.height() == 0 ||
            (frame.width() & 1U) != 0 || (frame.height() & 1U) != 0) {
            return codec_error(
                ErrorCode::invalid_argument,
                "DCVC-UF requires nonempty even-dimension YUV420P8 frames");
        }
        if (frame_index_ != 0 &&
            (frame.width() != width_ || frame.height() != height_)) {
            return codec_error(
                ErrorCode::invalid_argument,
                "DCVC-UF does not support resolution changes within a sequence");
        }
        if (frame_index_ == 0) {
            width_ = frame.width();
            height_ = frame.height();
        }
        return {};
    }

    Result<void> emit_predicted(std::size_t valid_count = group_frames) {
        const bool reset_feature_memory =
            (step_index_ + group_frames) % reset_interval == 1;
        const auto started = std::chrono::steady_clock::now();
        auto encoded = provider_->encode_predicted(
            std::span<const Frame>(pending_.data(), waiting_),
            configuration_.codec.intra_qp, reset_feature_memory);
        if (!encoded) return encoded.error();
        std::vector<Timestamp> timestamps;
        timestamps.reserve(valid_count);
        for (std::size_t index = 0; index < valid_count; ++index)
            timestamps.push_back(pending_[index].timestamp());
        auto packet = wrap_access_unit(
            configuration_, numerics_, sent_, frame_index_, FrameType::predicted, width_, height_,
            timestamps.front(),
            make_compact_payload(encoded.value(), timestamps, reset_feature_memory));
        if (!packet) return packet.error();
        statistics_->record_encode(
            packet.value().size(),
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - started));
        outputs_.push_back(std::move(packet.value()));
        waiting_ = 0;
        step_index_ += valid_count;
        return {};
    }

    RuntimeConfiguration configuration_;
    std::shared_ptr<ExecutionSession> provider_;
    std::shared_ptr<Statistics> statistics_;
    codec::StreamNumerics numerics_;
    codec::SentUnits sent_;
    std::vector<Frame> pending_;  // kept from group to group: the system takes a while to hand out that much memory again
    std::size_t waiting_{0};      // how many of them wait for their group to be complete
    std::deque<Packet> outputs_;
    std::uint64_t frame_index_{};
    std::uint64_t step_index_{};  // frames since the last intra frame, at the step start
    std::uint32_t width_{};
    std::uint32_t height_{};
    bool flushed_{};
};

class Decoder final : public IDecoderSession {
public:
    Decoder(
        RuntimeConfiguration configuration,
        std::shared_ptr<ExecutionSession> provider,
        std::shared_ptr<Statistics> statistics, codec::StreamNumerics numerics)
        : configuration_(std::move(configuration)),
          provider_(std::move(provider)),
          statistics_(std::move(statistics)),
          numerics_(std::move(numerics)),
          decoded_(configuration_.codec.kept_states) {}

    Result<void> send_access_unit(const Packet& packet) override {
        if (flushed_)
            return codec_error(ErrorCode::invalid_state, "decoder is flushed");
        if (packet.size() > configuration_.runtime.max_packet_bytes)
            return codec_error(
                ErrorCode::resource_exhausted,
                "DCVC-UF packet exceeds configured limit");
        const bool compact = AccessUnitIO::is_compact(packet.data());
        if (compact && !sequence_)
            return codec_error(
                ErrorCode::malformed_bitstream,
                "compact access unit without a preceding random-access unit");
        const auto max_bytes = configuration_.runtime.max_packet_bytes;
        auto access_unit = compact
            ? AccessUnitIO::deserialize_compact(packet.data(), *sequence_, max_bytes)
            : AccessUnitIO::deserialize(packet.data(), max_bytes);
        if (!access_unit) return access_unit.error();
        if (access_unit.value().model_id !=
                configuration_.stream.bitstream_model_id ||
            access_unit.value().frame_type != packet.frame_type()) {
            return codec_error(
                ErrorCode::malformed_bitstream,
                "DCVC-UF access-unit identity or frame type mismatch");
        }
        if (access_unit.value().qp > max_qp)
            return codec_error(ErrorCode::malformed_bitstream, "DCVC-UF QP exceeds 63");
        // The numerics requirement is resolved before any decode work.
        auto compatible = numerics_.check(access_unit.value());
        if (!compatible) return compatible.error();
        auto payload = compact
            ? parse_compact_payload(access_unit.value().payload, packet.timestamp())
            : parse_payload(access_unit.value().frame_type, access_unit.value().payload);
        if (!payload) return payload.error();
        if (payload.value().bitstream.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            return codec_error(ErrorCode::resource_exhausted, "DCVC-UF entropy stream is too large");

        const auto started = std::chrono::steady_clock::now();
        if (access_unit.value().frame_type == FrameType::intra) {
            if (!provider_->set_decoder_skips_latents(payload.value().skips_latents))
                return codec_error(
                    ErrorCode::incompatible_precision,
                    "the stream leaves out latents, which native DCVC-UF does only on the cuda provider");
            reference_valid_ = false;
            decoded_.reset();
            const auto& unit = access_unit.value();
            sequence_ = AccessUnit{unit.model_id, unit.width, unit.height, unit.qp, unit.frame_type, true, {}};
            auto reset = provider_->reset_decoder_state();
            if (!reset) return reset.error();
            auto decoded = provider_->decode_intra(
                payload.value().bitstream, payload.value().entropy_parallel,
                access_unit.value().qp, access_unit.value().width,
                access_unit.value().height, payload.value().timestamps.front());
            if (!decoded) return decoded.error();
            outputs_.push_back([frame = std::move(decoded.value())]() mutable -> Result<Frame> { return std::move(frame); });
            reference_valid_ = true;
            decoded_.intra();
        } else {
            // A failed unit leaves the reference state undefined; decoding a
            // later group from it could emit wrong frames.
            if (!reference_valid_)
                return codec_error(
                    ErrorCode::malformed_bitstream,
                    "DCVC-UF HT-S group without a valid reference: no intra unit "
                    "decoded since the start, a reset or a failed unit");
            if (compact) {
                const auto units = decoded_.go_back(access_unit.value());
                if (!units) return units.error();
                if (units.value() > 0U) {
                    if (auto rewound = provider_->rewind_decoder(units.value()); !rewound) return rewound.error();
                }
            }
            reference_valid_ = false;
            auto decoded = provider_->decode_predicted(
                payload.value().bitstream, payload.value().entropy_parallel,
                access_unit.value().qp, access_unit.value().width,
                access_unit.value().height, payload.value().timestamps,
                payload.value().reset_feature_memory);
            if (!decoded) {
                // The exact state is still that from before a damaged group, and a later group that builds on it says so.
                reference_valid_ = numerics_.exact() && compact && !access_unit.value().dependencies.empty() &&
                    decoded.error().code() == ErrorCode::malformed_bitstream;
                return decoded.error();
            }
            for (auto& picture : decoded.value())
                outputs_.push_back(std::move(picture));
            reference_valid_ = true;
            decoded_.predicted(access_unit.value(), compact);
        }
        for (std::size_t index = 0; index < payload.value().timestamps.size(); ++index)
            statistics_->record_decode(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - started) /
                payload.value().timestamps.size());
        return {};
    }

    Result<Frame> receive_frame() override {
        if (!outputs_.empty()) {
            auto output = outputs_.front()();
            outputs_.pop_front();
            return output;
        }
        if (flushed_)
            return codec_error(ErrorCode::end_of_stream, "decoder is drained");
        return codec_error(ErrorCode::try_again, "decoder needs more input");
    }

    Result<void> flush() override {
        flushed_ = true;
        return {};
    }

    Result<void> reset() override {
        outputs_.clear();
        flushed_ = false;
        reference_valid_ = false;
        decoded_.reset();
        sequence_.reset();
        numerics_.reset();
        return provider_->reset_decoder_state();
    }

private:
    RuntimeConfiguration configuration_;
    std::shared_ptr<ExecutionSession> provider_;
    std::shared_ptr<Statistics> statistics_;
    codec::StreamNumerics numerics_;
    std::deque<Picture> outputs_;
    std::optional<AccessUnit> sequence_;  // what compact units inherit from the last intra unit
    codec::DecodedUnits decoded_;
    bool flushed_{};
    bool reference_valid_{};
};

class Adapter final : public codec::ICodecAdapter {
public:
    codec::CodecDescriptor descriptor() const override {
        return codec_descriptor();
    }
    codec::CodecCapabilities capabilities() const override {
        auto entry = runtime::Registry::instance().find_codec(codec_descriptor().id);
        return entry ? entry->capabilities : codec::CodecCapabilities{};
    }
    codec::OptionSchema encoder_options() const override {
        auto entry = runtime::Registry::instance().find_codec(codec_descriptor().id);
        return entry ? entry->encoder_options : codec::OptionSchema{};
    }
    codec::OptionSchema decoder_options() const override {
        auto entry = runtime::Registry::instance().find_codec(codec_descriptor().id);
        return entry ? entry->decoder_options : codec::OptionSchema{};
    }

    Result<codec::Sessions> create_sessions(
        const RuntimeConfiguration& configuration,
        std::shared_ptr<provider::experimental::IProviderSession> session) override {
        auto normative = normative_stages(configuration);
        if (!normative) return normative.error();
        codec::StreamNumerics numerics("dcvcuf", std::string(payload_profile));
        auto set = numerics.set(normative.value() ? std::optional(normative.value()->identity) : std::nullopt);
        if (!set) return set.error();
        // Under exact numerics one provider-neutral flow serves every provider that implements them. The cuda provider
        // has its stages for native streams too.
        std::shared_ptr<ExecutionSession> native;
        if (numerics.exact() || configuration.provider.id == "cuda") {
            auto fx = make_fx_session(std::move(session), configuration);
            if (!fx) return fx.error();
            native = std::move(fx.value());
        } else {
            native = std::dynamic_pointer_cast<ExecutionSession>(session);
        }
#ifdef NVCR_HAS_TENSORRT
        if (!native) {
            auto wrapped = make_tensorrt_session(session);
            if (!wrapped) return wrapped.error();
            native = std::move(wrapped.value());
        }
#endif
        if (!native)
            return codec_error(
                ErrorCode::missing_provider,
                "native DCVC-UF runs on the cuda, dcvcuf-upstream-cuda or tensorrt provider");
        if (configuration.codec.gop_size != 1 &&
            configuration.codec.gop_size % 8 != 0) {
            return codec_error(
                ErrorCode::invalid_argument,
                "DCVC-UF HT-S requires a GOP size of 1 or a multiple of 8");
        }
        auto statistics = std::make_shared<Statistics>();
        codec::Sessions output;
        output.encoder = std::make_unique<Encoder>(
            configuration, native, statistics, numerics);
        output.decoder = std::make_unique<Decoder>(
            configuration, std::move(native), statistics, std::move(numerics));
        output.statistics = std::move(statistics);
        return output;
    }
};

}  // namespace

Result<std::unique_ptr<codec::ICodecAdapter>> make_adapter() {
    return std::unique_ptr<codec::ICodecAdapter>(std::make_unique<Adapter>());
}

}  // namespace nvcr::dcvcuf
