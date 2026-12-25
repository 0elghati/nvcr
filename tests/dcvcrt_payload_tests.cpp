#include "fx_backend.hpp"
#include "payload.hpp"
#include "session.hpp"

#include <nvcr/nvcr.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace {

int fail(const char* message) {
    std::cerr << message << '\n';
    return 1;
}

bool bytes_equal(std::span<const std::byte> left, std::span<const std::byte> right) {
    return left.size() == right.size() &&
        std::equal(left.begin(), left.end(), right.begin());
}

using Payloads = std::vector<std::vector<std::byte>>;

// Records the payloads it encodes and is asked to decode; no codec runs.
class RecordingBackend final : public nvcr::codec::CodecBackend {
public:
    RecordingBackend(Payloads& encoded, Payloads& decoded) : encoded_(encoded), decoded_(decoded) {}

    nvcr::Result<void> initialize(const nvcr::RuntimeConfiguration&) override { return {}; }
    nvcr::Result<nvcr::codec::CodecEncodeResult> encode(
        const nvcr::Frame& frame, nvcr::FrameType type,
        const nvcr::codec::SequenceStateView&) override {
        const std::vector<std::byte> rans(8 + encoded_.size(), std::byte{0x5A});
        encoded_.push_back(type == nvcr::FrameType::intra
            ? nvcr::dcvcrt::make_intra_payload(frame.width(), frame.height(), 32, true, rans)
            : nvcr::dcvcrt::make_predicted_payload(
                  frame.width(), frame.height(), 40, true, encoded_.size() == 1, rans));
        return nvcr::codec::CodecEncodeResult{
            encoded_.back(), frame, {}, type == nvcr::FrameType::intra ? 32U : 40U};
    }
    nvcr::Result<nvcr::codec::CodecDecodeResult> decode(
        std::span<const std::byte> payload, nvcr::FrameType type, nvcr::Timestamp timestamp,
        const nvcr::codec::SequenceStateView&) override {
        decoded_.emplace_back(payload.begin(), payload.end());
        std::uint32_t width = 0;
        std::uint32_t height = 0;
        if (type == nvcr::FrameType::intra) {
            auto info = nvcr::dcvcrt::parse_intra_payload(payload);
            if (!info) return info.error();
            width = info.value().width, height = info.value().height;
        } else {
            auto info = nvcr::dcvcrt::parse_predicted_payload(payload);
            if (!info) return info.error();
            width = info.value().width, height = info.value().height;
        }
        auto frame = nvcr::Frame::create(width, height, nvcr::PixelFormat::yuv420p8, timestamp);
        if (!frame) return frame.error();
        return nvcr::codec::CodecDecodeResult{std::move(frame.value()), {}};
    }
    nvcr::Result<void> flush() override { return {}; }
    void reset() noexcept override {}
    nvcr::Result<void> rewind_encoder(std::size_t units) override {
        rewound = units;
        return {};
    }
    nvcr::Result<void> rewind_decoder(std::size_t units) override {
        followed = units;
        return {};
    }

    inline static std::size_t rewound{0};
    inline static std::size_t followed{0};

private:
    Payloads& encoded_;
    Payloads& decoded_;
};

// The session writes predicted units in compact form and hands the backend the
// payload it produced; a unit whose size differs from its sequence stays full.
int session_framing_test() {
    Payloads encoded;
    Payloads decoded;
    auto sessions = nvcr::dcvcrt::make_sessions(
        nvcr::RuntimeConfiguration{}, std::make_unique<RecordingBackend>(encoded, decoded));
    if (!sessions) return fail("sessions were not created");
    auto& encoder = *sessions.value().encoder;
    auto& decoder = *sessions.value().decoder;
    std::vector<nvcr::Packet> packets;
    for (const std::uint32_t height : {144U, 144U, 144U, 142U}) {
        auto frame = nvcr::Frame::create(176, height, nvcr::PixelFormat::yuv420p8);
        if (!frame || !encoder.send_frame(frame.value())) return fail("frame was not encoded");
        auto packet = encoder.receive_access_unit();
        if (!packet) return fail("no access unit was produced");
        packets.push_back(std::move(packet.value()));
    }
    for (std::size_t index = 0; index < packets.size(); ++index) {
        const bool compact = nvcr::AccessUnitIO::is_compact(packets[index].data());
        if (compact != (index == 1 || index == 2)) return fail("wrong access-unit form");
        // Marker, QP and flags replace the 20-byte payload header.
        if (compact && packets[index].size() != encoded[index].size() - 20 + 3) {
            return fail("compact access unit has unexpected overhead");
        }
        if (!decoder.send_access_unit(packets[index]) || !decoder.receive_frame()) {
            return fail("access unit was not decoded");
        }
    }
    if (decoded != encoded) return fail("backend payloads did not survive the access units");
    if (!decoder.reset() || decoder.send_access_unit(packets[1])) {
        return fail("compact access unit was accepted without its sequence");
    }
    return 0;
}

// A receiver that lost units 2 and 3 goes on with one that builds on unit 1, and the others name what they need.
int recovery_test() {
    Payloads encoded;
    Payloads decoded;
    nvcr::RuntimeConfiguration configuration;
    configuration.codec.kept_states = 3;
    auto sessions = nvcr::dcvcrt::make_sessions(configuration, std::make_unique<RecordingBackend>(encoded, decoded));
    if (!sessions) return fail("sessions were not created");
    auto& encoder = *sessions.value().encoder;
    auto& decoder = *sessions.value().decoder;
    std::vector<nvcr::Packet> packets;
    for (int index = 0; index < 7; ++index) {
        if (index == 5) {
            auto returned = encoder.return_to(nvcr::Timestamp(1000));
            if (!returned || !returned.value() || RecordingBackend::rewound != 3U) return fail("the encoder did not go back");
        }
        auto frame = nvcr::Frame::create(176, 144, nvcr::PixelFormat::yuv420p8, nvcr::Timestamp(index * 1000));
        if (!frame || !encoder.send_frame(frame.value())) return fail("frame was not encoded");
        packets.push_back(std::move(encoder.receive_access_unit().value()));
    }
    // Marker, QP, number, distance and flags replace the 20-byte payload header.
    if (packets[1].size() != encoded[1].size() - 20 + 5) return fail("a numbered unit has unexpected overhead");
    for (const auto& [index, decodes] : {std::pair{0, true}, {1, true}, {4, false}, {5, true}, {4, false}, {6, true}}) {
        auto sent = decoder.send_access_unit(packets[static_cast<std::size_t>(index)]);
        if (static_cast<bool>(sent) != decodes) return fail("a receiver took the wrong unit, or refused the right one");
        if (!decodes && sent.error().code() != nvcr::ErrorCode::missing_reference) return fail("a lost unit has no clear error");
    }
    auto player = nvcr::dcvcrt::make_sessions(configuration, std::make_unique<RecordingBackend>(encoded, decoded));
    if (!player) return fail("sessions were not created");
    for (const auto& packet : packets) {
        if (!player.value().decoder->send_access_unit(packet)) return fail("a recording of all units does not play");
    }
    if (RecordingBackend::followed != 3U) return fail("its decoder did not go back");
    if (encoder.return_to(nvcr::Timestamp(-1)).value()) return fail("the encoder went back to before its first unit");
    if (!encoder.flush() || encoder.return_to(nvcr::Timestamp(6000)).value()) return fail("a flushed encoder kept its states");
    return 0;
}

// Counts what a backend asks of its provider and gives it nothing.
class EmptySession final : public nvcr::provider::experimental::IProviderSession {
public:
    std::string_view owner_id() const noexcept override { return "test"; }
    nvcr::Result<nvcr::provider::experimental::BufferHandle> allocate(
        std::size_t, nvcr::provider::experimental::MemoryDomain) override {
        ++requests;
        return refused();
    }
    nvcr::Result<nvcr::provider::experimental::ExecutableStage> load_stage(
        nvcr::provider::experimental::ExecutableStageDescriptor) override { return refused(); }
    nvcr::Result<nvcr::provider::experimental::Completion> submit(
        const nvcr::provider::experimental::ExecutableStage&,
        std::span<const nvcr::provider::experimental::TensorView>,
        std::span<const nvcr::provider::experimental::ExecutionDependency>) override {
        ++requests;
        return refused();
    }
    nvcr::Result<void> reset() override { return {}; }

    int requests{0};

private:
    static nvcr::Error refused() {
        return nvcr::Error(nvcr::ErrorCode::resource_exhausted, "empty session", "test");
    }
};

// The exact encoder codes a size if and only if the decoder's parser takes it.
int dimension_limit_test() {
    struct Case { std::uint32_t width, height; bool supported; };
    const std::vector<std::byte> rans(8, std::byte{0x5A});
    for (const auto& [width, height, supported] : {
             Case{1920, 1080, true}, Case{64, 64, true}, Case{608, 1080, true},
             Case{1080, 1920, false}, Case{2560, 1440, false}, Case{1922, 1080, false},
             Case{1920, 1082, false}, Case{62, 64, false}, Case{64, 62, false}}) {
        if (static_cast<bool>(nvcr::dcvcrt::parse_intra_payload(
                nvcr::dcvcrt::make_intra_payload(width, height, 32, false, rans))) != supported ||
            static_cast<bool>(nvcr::dcvcrt::parse_predicted_payload(
                nvcr::dcvcrt::make_predicted_payload(width, height, 40, false, false, rans))) != supported) {
            return fail("payload parser has another size limit");
        }
        auto frame = nvcr::Frame::create(width, height, nvcr::PixelFormat::yuv420p8);
        auto session = std::make_shared<EmptySession>();
        auto backend = nvcr::dcvcrt::make_fx_backend(session);
        if (!frame || !backend) return fail("exact backend was not created");
        auto intra = backend.value()->encode(frame.value(), nvcr::FrameType::intra, {});
        if (intra) return fail("a frame was encoded without a provider");
        // A supported size gets as far as the provider; any other stops before it.
        if ((session->requests > 0) != supported ||
            (intra.error().code() == nvcr::ErrorCode::invalid_argument) == supported) {
            return fail("exact encoder and payload parser disagree on an I-frame size");
        }
        if (supported) continue;
        auto predicted = backend.value()->encode(frame.value(), nvcr::FrameType::predicted, {});
        if (predicted || predicted.error().code() != nvcr::ErrorCode::invalid_argument || session->requests > 0) {
            return fail("exact encoder took a P-frame size the payload parser refuses");
        }
    }
    return 0;
}

}  // namespace

int main() {
    if (session_framing_test() != 0) return 1;
    if (recovery_test() != 0) return 1;
    if (dimension_limit_test() != 0) return 1;

    const std::vector<std::byte> rans{
        std::byte{0x10}, std::byte{0x20}, std::byte{0x30}, std::byte{0x40}};

    auto intra_bytes = nvcr::dcvcrt::make_intra_payload(1280, 720, 32, true, rans, true);
    auto intra = nvcr::dcvcrt::parse_intra_payload(intra_bytes);
    if (!intra) return fail("valid intra payload was rejected");
    if (intra.value().width != 1280 || intra.value().height != 720 ||
        intra.value().qp != 32 || !intra.value().two_coders || !intra.value().skips_latents ||
        !bytes_equal(intra.value().rans, rans)) {
        return fail("intra payload fields did not round trip");
    }

    auto predicted_bytes =
        nvcr::dcvcrt::make_predicted_payload(640, 360, 40, false, true, rans);
    auto predicted = nvcr::dcvcrt::parse_predicted_payload(predicted_bytes);
    if (!predicted) return fail("valid predicted payload was rejected");
    if (predicted.value().width != 640 || predicted.value().height != 360 ||
        predicted.value().qp != 40 || predicted.value().two_coders || predicted.value().skips_latents ||
        !predicted.value().use_frame_reference ||
        !bytes_equal(predicted.value().rans, rans)) {
        return fail("predicted payload fields did not round trip");
    }

    auto truncated = nvcr::dcvcrt::parse_intra_payload(
        std::span<const std::byte>(intra_bytes).first(8));
    if (truncated) return fail("truncated intra payload was accepted");

    auto invalid_qp = nvcr::dcvcrt::make_predicted_payload(640, 360, 72, false, false, rans);
    if (nvcr::dcvcrt::parse_predicted_payload(invalid_qp)) {
        return fail("out-of-range predicted QP was accepted");
    }

    auto odd_dimensions = nvcr::dcvcrt::make_intra_payload(641, 360, 32, false, rans);
    if (nvcr::dcvcrt::parse_intra_payload(odd_dimensions)) {
        return fail("odd intra dimensions were accepted");
    }

    return 0;
}
