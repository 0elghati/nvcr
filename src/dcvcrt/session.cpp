#include "session.hpp"

#include "numerics.hpp"
#include "payload.hpp"
#include "../codec/earlier_states.hpp"
#include "../codec/stream_numerics.hpp"

#include "nvcr/bitstream/access_unit.hpp"
#include "nvcr/bitstream/numerics_identity.hpp"
#include "nvcr/codec/sequence_state.hpp"
#include "nvcr/logging/logger.hpp"
#include "nvcr/numerics/profiles.hpp"

#include <chrono>
#include <deque>
#include <exception>
#include <new>
#include <optional>
#include <string>
#include <utility>

namespace nvcr::dcvcrt {
namespace {

class SessionCore final {
public:
    SessionCore(
        RuntimeConfiguration configuration,
        std::unique_ptr<codec::CodecBackend> backend,
        std::shared_ptr<Logger> logger,
        std::shared_ptr<Statistics> statistics)
        : configuration_(std::move(configuration)),
          backend_(std::move(backend)),
          encoder_state_(configuration_.codec.gop_size),
          decoder_state_(configuration_.codec.gop_size),
          sent_(configuration_.codec.kept_states),
          decoded_(configuration_.codec.kept_states),
          logger_(std::move(logger)),
          statistics_(std::move(statistics)) {}

    [[nodiscard]] Result<void> initialize() {
        // The normative stages and their program digests are the codec's
        // declaration; the backend loads them on its provider, which refuses
        // a profile it does not implement.
        auto normative = normative_stages(configuration_);
        if (!normative) return normative.error();
        if (normative.value()) {
            auto set = numerics_.set(normative.value()->identity);
            if (!set) return set.error();
        }
        auto initialized = backend_->initialize(configuration_);
        if (!initialized) return initialized.error();
        initialized_ = true;
        logger_->log(LogLevel::info, "DCVC-RT sessions initialized");
        return {};
    }

    [[nodiscard]] Result<Packet> encode(const Frame& frame) {
        if (!initialized_) {
            return Error(ErrorCode::invalid_state, "session is not initialized", "dcvcrt");
        }
        if (frame.size_bytes() == 0U) {
            return Error(ErrorCode::invalid_argument, "cannot encode an empty frame", "dcvcrt");
        }
        const auto started = std::chrono::steady_clock::now();
        auto frame_type = encoder_state_.next_frame_type();
        if (!frame_type) return frame_type.error();

        auto encoded = backend_->encode(frame, frame_type.value(), encoder_state_.view());
        if (!encoded) return encoded.error();
        AccessUnit access_unit{
            configuration_.stream.bitstream_model_id,
            frame.width(),
            frame.height(),
            encoded.value().effective_qp,
            frame_type.value(),
            frame_type.value() == FrameType::intra,
            std::move(encoded.value().payload)};
        // Exact streams state their numerics on random-access units; the
        // other units of the sequence inherit it.
        const auto max_bytes = configuration_.runtime.max_packet_bytes;
        const bool intra = frame_type.value() == FrameType::intra;
        if (intra) encoded_sequence_ = sequence_of(access_unit);
        // A predicted unit states only what its sequence does not.
        const bool compact = !intra && encoded_sequence_ &&
            encoded_sequence_->width == access_unit.width &&
            encoded_sequence_->height == access_unit.height;
        if (intra) sent_.intra(frame.timestamp());
        else sent_.predicted(access_unit, frame.timestamp());
        if (compact) access_unit.payload = compact_predicted_payload(access_unit.payload);
        auto serialized = compact ? AccessUnitIO::serialize_compact(access_unit, max_bytes)
            : numerics_.exact() && intra
            ? numerics_.serialize_random_access(std::move(access_unit), configuration_.codec.id, encoded_frames_,
                                                configuration_.codec.kept_states, max_bytes)
            : AccessUnitIO::serialize(access_unit, max_bytes);
        if (!serialized) return serialized.error();
        ++encoded_frames_;
        Packet packet(std::move(serialized.value()), frame.timestamp(), frame_type.value());
        auto committed = encoder_state_.commit(
            std::move(encoded.value().reconstructed_frame),
            std::move(encoded.value().latent_state),
            frame_type.value());
        if (!committed) return committed.error();
        statistics_->record_encode(
            packet.size(),
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - started));
        return packet;
    }

    [[nodiscard]] Result<Frame> decode(const Packet& packet) {
        if (!initialized_) {
            return Error(ErrorCode::invalid_state, "session is not initialized", "dcvcrt");
        }
        if (packet.size() > configuration_.runtime.max_packet_bytes) {
            return Error(
                ErrorCode::resource_exhausted,
                "packet exceeds configured limit",
                "dcvcrt");
        }
        std::optional<AccessUnit> access_unit;
        std::span<const std::byte> codec_payload = packet.data();
        const bool compact = AccessUnitIO::is_compact(packet.data());
        if (compact && !decoded_sequence_) {
            return Error(
                ErrorCode::malformed_bitstream,
                "compact access unit without a preceding random-access unit",
                "dcvcrt");
        }
        if (compact || AccessUnitIO::has_magic(packet.data())) {
            const auto max_bytes = configuration_.runtime.max_packet_bytes;
            auto parsed = compact
                ? AccessUnitIO::deserialize_compact(packet.data(), *decoded_sequence_, max_bytes)
                : AccessUnitIO::deserialize(packet.data(), max_bytes);
            if (!parsed) return parsed.error();
            if (compact) {
                parsed.value().payload = expand_predicted_payload(
                    parsed.value().width, parsed.value().height, parsed.value().qp,
                    parsed.value().payload);
            }
            if (parsed.value().model_id != configuration_.stream.bitstream_model_id) {
                return Error(
                    ErrorCode::malformed_bitstream,
                    "access-unit model identity does not match the configured bundle",
                    "dcvcrt");
            }
            if (parsed.value().frame_type != packet.frame_type()) {
                return Error(
                    ErrorCode::malformed_bitstream,
                    "packet and access-unit frame types disagree",
                    "dcvcrt");
            }
            access_unit = std::move(parsed.value());
            if (access_unit->reset_state) {
                decoder_state_.reset();
                decoded_.reset();
                decoded_sequence_ = sequence_of(*access_unit);
            }
            codec_payload = access_unit->payload;
        } else if (numerics_.exact()) {
            return Error(ErrorCode::incompatible_target,
                         "this decoder runs exact numerics; the stream carries no numerics identity",
                         "dcvcrt");
        } else if (!configuration_.stream.allow_legacy_access_units) {
            return Error(
                ErrorCode::malformed_bitstream,
                "legacy codec payload rejected by configuration",
                "dcvcrt");
        }
        // The numerics requirement is resolved before any decode work.
        if (access_unit) {
            auto compatible = numerics_.check(*access_unit);
            if (!compatible) return compatible.error();
        }
        if (compact) {
            const auto units = decoded_.go_back(*access_unit);
            if (!units) return units.error();
            if (units.value() > 0U) {
                if (auto rewound = backend_->rewind_decoder(units.value()); !rewound) return rewound.error();
                decoder_state_.rewind(units.value());
            }
        }
        auto valid = decoder_state_.validate_packet(packet.frame_type());
        if (!valid) return valid.error();
        const auto started = std::chrono::steady_clock::now();
        auto decoded = backend_->decode(
            codec_payload, packet.frame_type(), packet.timestamp(), decoder_state_.view());
        if (!decoded) return decoded.error();

        Frame output = std::move(decoded.value().frame);
        if (access_unit &&
            (output.width() != access_unit->width || output.height() != access_unit->height)) {
            return Error(
                ErrorCode::malformed_bitstream,
                "decoded dimensions do not match the access unit",
                "dcvcrt");
        }
        auto committed = decoder_state_.commit(
            {},  // the backend keeps the reference on its device
            std::move(decoded.value().latent_state),
            packet.frame_type());
        if (!committed) return committed.error();
        if (packet.frame_type() == FrameType::intra) decoded_.intra();
        else if (access_unit) decoded_.predicted(*access_unit, compact);
        statistics_->record_decode(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - started));
        return output;
    }

    [[nodiscard]] Result<void> flush_encoder() {
        auto flushed = backend_->flush();
        if (!flushed) return flushed.error();
        reset_encoder();
        return {};
    }

    [[nodiscard]] Result<void> flush_decoder() {
        auto flushed = backend_->flush();
        if (!flushed) return flushed.error();
        reset_decoder();
        return {};
    }

    [[nodiscard]] Result<void> set_qp(std::uint32_t qp) { return backend_->set_qp(qp); }
    [[nodiscard]] bool starts_sequence() const {
        const auto next = encoder_state_.next_frame_type();
        return next && next.value() == FrameType::intra;
    }

    [[nodiscard]] Result<bool> return_to(Timestamp last_decoded) {
        const auto units = sent_.go_back(last_decoded);
        if (!units) return false;
        if (*units > 0U) {
            if (auto rewound = backend_->rewind_encoder(*units); !rewound) return rewound.error();
            encoder_state_.rewind(*units);
        }
        return true;
    }

    // docs/spec/dcvc-rt-v1.md is about streams under nvcr.fx.v1 and v2 only.
    [[nodiscard]] Result<std::vector<std::byte>> stream_header() const {
        if (!numerics::is_fx(configuration_.codec.numerics_profile)) return std::vector<std::byte>{};
        return StreamHeaderIO::serialize(numerics_.header(configuration_.codec.id, configuration_.stream.bitstream_model_id));
    }

    void reset_encoder() noexcept {
        encoder_state_.reset();
        sent_.reset();
        encoded_sequence_.reset();
        encoded_frames_ = 0;
        backend_->reset_encoder();
        logger_->log(LogLevel::debug, "encoder sequence state reset");
    }

    void reset_decoder() noexcept {
        decoder_state_.reset();
        decoded_.reset();
        decoded_sequence_.reset();
        numerics_.reset();
        backend_->reset_decoder();
        logger_->log(LogLevel::debug, "decoder sequence state reset");
    }

private:
    // The fields compact predicted units inherit from a random-access unit.
    static AccessUnit sequence_of(const AccessUnit& unit) {
        return {unit.model_id, unit.width, unit.height, unit.qp, unit.frame_type, true, {}};
    }

    std::optional<AccessUnit> encoded_sequence_;
    std::optional<AccessUnit> decoded_sequence_;
    RuntimeConfiguration configuration_;
    std::unique_ptr<codec::CodecBackend> backend_;
    codec::StreamNumerics numerics_{"dcvcrt", std::string(payload_profile)};
    std::uint64_t encoded_frames_{0};
    codec::SequenceState encoder_state_;
    codec::SequenceState decoder_state_;
    codec::SentUnits sent_;
    codec::DecodedUnits decoded_;
    std::shared_ptr<Logger> logger_;
    std::shared_ptr<Statistics> statistics_;
    bool initialized_{false};
};

class EncoderSession final : public IEncoderSession {
public:
    explicit EncoderSession(std::shared_ptr<SessionCore> core) : core_(std::move(core)) {}

    [[nodiscard]] Result<void> send_frame(const Frame& frame) override {
        if (flushed_) {
            return Error(ErrorCode::invalid_state, "encoder is flushed", "dcvcrt");
        }
        auto packet = core_->encode(frame);
        if (!packet) return packet.error();
        outputs_.push_back(std::move(packet.value()));
        return {};
    }

    [[nodiscard]] Result<Packet> receive_access_unit() override {
        if (!outputs_.empty()) {
            Packet output = std::move(outputs_.front());
            outputs_.pop_front();
            return output;
        }
        if (flushed_) {
            return Error(ErrorCode::end_of_stream, "encoder is drained", "dcvcrt");
        }
        return Error(ErrorCode::try_again, "no encoded output available", "dcvcrt");
    }

    [[nodiscard]] Result<void> flush() override {
        if (flushed_) return {};
        auto flushed = core_->flush_encoder();
        if (!flushed) return flushed.error();
        flushed_ = true;
        return {};
    }

    [[nodiscard]] Result<void> reset() override {
        outputs_.clear();
        core_->reset_encoder();
        flushed_ = false;
        return {};
    }

    [[nodiscard]] Result<void> set_qp(std::uint32_t qp) override { return core_->set_qp(qp); }
    [[nodiscard]] bool starts_sequence() const override { return core_->starts_sequence(); }
    [[nodiscard]] Result<bool> return_to(Timestamp last_decoded) override {
        if (flushed_) return false;
        return core_->return_to(last_decoded);
    }
    [[nodiscard]] Result<std::vector<std::byte>> stream_header() const override { return core_->stream_header(); }

private:
    std::shared_ptr<SessionCore> core_;
    std::deque<Packet> outputs_;
    bool flushed_{false};
};

class DecoderSession final : public IDecoderSession {
public:
    explicit DecoderSession(std::shared_ptr<SessionCore> core) : core_(std::move(core)) {}

    [[nodiscard]] Result<void> send_access_unit(const Packet& packet) override {
        if (flushed_) {
            return Error(ErrorCode::invalid_state, "decoder is flushed", "dcvcrt");
        }
        auto frame = core_->decode(packet);
        if (!frame) return frame.error();
        outputs_.push_back(std::move(frame.value()));
        return {};
    }

    [[nodiscard]] Result<Frame> receive_frame() override {
        if (!outputs_.empty()) {
            Frame output = std::move(outputs_.front());
            outputs_.pop_front();
            return output;
        }
        if (flushed_) {
            return Error(ErrorCode::end_of_stream, "decoder is drained", "dcvcrt");
        }
        return Error(ErrorCode::try_again, "no decoded output available", "dcvcrt");
    }

    [[nodiscard]] Result<void> flush() override {
        if (flushed_) return {};
        auto flushed = core_->flush_decoder();
        if (!flushed) return flushed.error();
        flushed_ = true;
        return {};
    }

    [[nodiscard]] Result<void> reset() override {
        outputs_.clear();
        core_->reset_decoder();
        flushed_ = false;
        return {};
    }

private:
    std::shared_ptr<SessionCore> core_;
    std::deque<Frame> outputs_;
    bool flushed_{false};
};

}  // namespace

Result<codec::Sessions> make_sessions(
    RuntimeConfiguration configuration,
    std::unique_ptr<codec::CodecBackend> backend) {
    if (!backend) {
        return Error(
            ErrorCode::dependency_unavailable,
            "DCVC-RT requires a codec backend",
            "dcvcrt");
    }
    try {
        auto statistics = std::make_shared<Statistics>();
        auto logger_factory = make_default_logger_factory(configuration.runtime.log_level);
        auto core = std::make_shared<SessionCore>(
            std::move(configuration),
            std::move(backend),
            logger_factory->create("dcvcrt"),
            statistics);
        auto initialized = core->initialize();
        if (!initialized) return initialized.error();
        codec::Sessions sessions;
        sessions.encoder = std::make_unique<EncoderSession>(core);
        sessions.decoder = std::make_unique<DecoderSession>(std::move(core));
        sessions.statistics = std::move(statistics);
        return sessions;
    } catch (const std::bad_alloc&) {
        return Error(
            ErrorCode::resource_exhausted,
            "unable to allocate DCVC-RT sessions",
            "dcvcrt");
    } catch (const std::exception& exception) {
        return Error(ErrorCode::internal_error, exception.what(), "dcvcrt");
    }
}

}  // namespace nvcr::dcvcrt
