// DCVC-UF's packets without a GPU: where keyframes and memory resets fall,
// which pictures a packet holds and their times, and what flushing does. A
// stand-in engine replaces the networks. Also which pictures native TensorRT
// plans refuse.

#include "backend/tensorrt/picture_size.hpp"
#include "execution_session.hpp"

#include "nvcr/bitstream/access_unit.hpp"
#include "nvcr/dcvcuf/adapter.hpp"
#include "nvcr/runtime/runtime.hpp"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace nvcr;

int failures = 0;

void check(bool condition, const std::string& what) {
    if (!condition) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

Frame picture(std::int64_t time) {
    const std::vector<std::byte> pixels(6, std::byte{});
    return Frame::copy_from(2, 2, PixelFormat::yuv420p8, pixels, Timestamp(time)).value();
}

class StandInSession final : public dcvcuf::ExecutionSession {
public:
    std::vector<bool> resets;  // the reset flag of every encoded group,
    std::vector<std::uint32_t> qps;  // and the QP of every unit
    std::vector<std::size_t> rewound;  // how far the encoder went back each time,
    std::vector<std::size_t> followed;  // and the decoder

    Result<dcvcuf::Encoded> encode_intra(const Frame&, std::uint32_t qp) override {
        qps.push_back(qp);
        return dcvcuf::Encoded{{std::byte{1}}, 1};
    }
    Result<Frame> decode_intra(std::span<const std::byte>, std::uint8_t, std::uint32_t, std::uint32_t,
                               std::uint32_t, Timestamp timestamp) override {
        return picture(timestamp.count());
    }
    Result<dcvcuf::Encoded> encode_predicted(std::span<const Frame> frames, std::uint32_t qp, bool reset) override {
        qps.push_back(qp);
        check(frames.size() == 8U, "the engine always gets a full group");
        resets.push_back(reset);
        return dcvcuf::Encoded{{std::byte{2}}, 1};
    }
    std::size_t copied{};  // decoded pictures of groups that were handed out

    Result<std::vector<dcvcuf::Picture>> decode_predicted(
        std::span<const std::byte>, std::uint8_t, std::uint32_t, std::uint32_t, std::uint32_t,
        std::span<const Timestamp> timestamps, bool) override {
        std::vector<dcvcuf::Picture> pictures;
        for (const auto timestamp : timestamps) {
            pictures.push_back([this, timestamp]() -> Result<Frame> {
                ++copied;
                return picture(timestamp.count());
            });
        }
        return pictures;
    }
    Result<void> rewind_encoder(std::size_t units) override {
        rewound.push_back(units);
        return {};
    }
    Result<void> rewind_decoder(std::size_t units) override {
        followed.push_back(units);
        return {};
    }
    Result<void> reset_encoder_state() override { return {}; }
    Result<void> reset_decoder_state() override { return {}; }

    std::string_view owner_id() const noexcept override { return "stand-in"; }
    Result<provider::experimental::BufferHandle> allocate(
        std::size_t, provider::experimental::MemoryDomain) override { return unused(); }
    Result<provider::experimental::ExecutableStage> load_stage(
        provider::experimental::ExecutableStageDescriptor) override { return unused(); }
    Result<provider::experimental::Completion> submit(
        const provider::experimental::ExecutableStage&, std::span<const provider::experimental::TensorView>,
        std::span<const provider::experimental::ExecutionDependency>) override { return unused(); }
    Result<void> reset() override { return {}; }

private:
    static Error unused() { return Error(ErrorCode::not_implemented, "unused", "stand-in"); }
};

struct Run {
    std::vector<int> keyframes;        // first picture of every intra packet
    std::vector<int> groups;           // first picture of every predicted packet
    std::vector<bool> resets;
    std::vector<std::int64_t> times;   // decoded, in output order
    std::vector<Packet> packets;
};

codec::Sessions open(std::uint32_t gop, std::shared_ptr<StandInSession> engine, std::uint32_t kept_states = 0) {
    RuntimeConfiguration configuration;
    configuration.codec.gop_size = gop;
    configuration.codec.kept_states = kept_states;
    auto adapter = dcvcuf::make_adapter();
    return std::move(adapter.value()->create_sessions(configuration, std::move(engine)).value());
}

std::int64_t every_10_us(int index) { return index * 10; }

// Encodes pictures 0, 1, 2, ... and decodes the packets.
Run run(std::uint32_t gop, int pictures, const std::function<std::int64_t(int)>& time = every_10_us) {
    auto engine = std::make_shared<StandInSession>();
    auto sessions = open(gop, engine);
    Run result;
    auto& [encoder, decoder, statistics] = sessions;
    static_cast<void>(statistics);
    for (int index = 0; index <= pictures; ++index) {
        check(static_cast<bool>(index < pictures ? encoder->send_frame(picture(time(index))) : encoder->flush()),
              "input is accepted");
        while (auto packet = encoder->receive_access_unit()) {
            auto& first = packet.value().frame_type() == FrameType::intra ? result.keyframes : result.groups;
            first.push_back(static_cast<int>(packet.value().timestamp().count() / 10));
            check(static_cast<bool>(decoder->send_access_unit(packet.value())), "a packet decodes");
            while (auto frame = decoder->receive_frame()) result.times.push_back(frame.value().timestamp().count());
            result.packets.push_back(std::move(packet.value()));
        }
    }
    result.resets = engine->resets;
    return result;
}

std::vector<std::int64_t> times_of(int pictures, const std::function<std::int64_t(int)>& time) {
    std::vector<std::int64_t> times;
    for (int index = 0; index < pictures; ++index) times.push_back(time(index));
    return times;
}

// Predicted units state only what their intra unit does not.
void compact_units() {
    const auto even = run(32, 14);
    check(!AccessUnitIO::is_compact(even.packets[0].data()), "an intra unit is a full one");
    // Marker, QP, one byte for frames, coders and flags, the distance of the frames, and the engine's one byte.
    check(even.packets[1].size() == 5U && even.packets[2].size() == 5U, "a group adds four bytes to its stream");
    check(even.times == times_of(14, every_10_us), "evenly spaced pictures keep their times");

    // 30 pictures per second in microseconds, a pause, time running backwards, and the largest steps there are.
    const std::vector<std::function<std::int64_t(int)>> clocks{
        [](int index) { return (index * std::int64_t{1'000'000} + 15) / 30; },
        [](int index) { return index * std::int64_t{40'000} + (index > 4 ? 5'000'000 : 0); },
        [](int index) { return -index * std::int64_t{33'367}; },
        [](int index) {
            return index % 2 == 0 ? std::numeric_limits<std::int64_t>::min() : std::numeric_limits<std::int64_t>::max();
        }};
    for (const auto& clock : clocks) {
        check(run(32, 20, clock).times == times_of(20, clock), "pictures keep the times they came with");
    }

    // Every group a decoder can meet: cut short anywhere before its stream, or without its intra unit.
    const auto uneven = run(32, 9, clocks[0]);
    auto sessions = open(32, std::make_shared<StandInSession>());
    check(!sessions.decoder->send_access_unit(uneven.packets[1]), "a group needs its intra unit");
    check(static_cast<bool>(sessions.decoder->send_access_unit(uneven.packets[0])), "which decodes on its own");
    const auto whole = uneven.packets[1].data();
    for (std::size_t size = 0; size < whole.size(); ++size) {
        check(!sessions.decoder->send_access_unit(
                  Packet({whole.begin(), whole.begin() + static_cast<std::ptrdiff_t>(size)}, Timestamp(0), FrameType::predicted)),
              "a group cut short is refused");
    }
    check(static_cast<bool>(sessions.decoder->send_access_unit(uneven.packets[1])), "and leaves the decoder as it was");
    std::vector<std::byte> endless{AccessUnitIO::compact_marker, std::byte{32}, std::byte{7}};
    endless.resize(20, std::byte{0xFF});
    check(!sessions.decoder->send_access_unit(Packet(endless, Timestamp(0), FrameType::predicted)),
          "a distance of more than 64 bits is refused");

    // A group as NVCR up to 1.9.3 wrote it.
    std::vector<std::byte> payload{std::byte{'U'}, std::byte{'F'}, std::byte{'P'}, std::byte{'1'},
                                   std::byte{2}, std::byte{1}, std::byte{1}, std::byte{0}};
    for (const auto time : {std::byte{70}, std::byte{80}}) {
        payload.push_back(time);
        payload.resize(payload.size() + 7U);
    }
    payload.push_back(std::byte{2});
    const auto first = AccessUnitIO::deserialize(even.packets[0].data()).value();
    auto full = AccessUnitIO::serialize(AccessUnit{
        first.model_id, first.width, first.height, first.qp, FrameType::predicted, false, payload});
    while (sessions.decoder->receive_frame()) {}
    check(static_cast<bool>(sessions.decoder->send_access_unit(
              Packet(std::move(full.value()), Timestamp(0), FrameType::predicted))), "a full unit still decodes");
    for (const std::int64_t time : {70, 80}) {
        auto frame = sessions.decoder->receive_frame();
        check(frame && frame.value().timestamp().count() == time, "with the times it states");
    }
}

// The engine a refused picture is sent to, "exact" if there is none, or "" if the engine codes it.
std::string refused(std::uint32_t engine_width, std::uint32_t engine_height, std::uint32_t width, std::uint32_t height) {
    const auto result = dcvcuf::check_native_picture(
        dcvcuf::picture_blocks(engine_width, engine_height), width, height);
    if (result) return {};
    const auto text = result.error().describe();
    check(text.find("--numerics nvcr.fx.v1") != std::string::npos, "a refusal names exact numerics");
    const auto at = text.rfind("--profile ");
    return at == std::string::npos ? "exact" : text.substr(at + 10);
}

void native_picture_sizes() {
    check(refused(1920, 1088, 176, 144) == "qcif", "1080p engine, QCIF");
    check(refused(1920, 1088, 352, 288) == "cif", "1080p engine, CIF");
    check(refused(1280, 720, 480, 272) == "360p", "720p engine, 480x272");
    check(refused(960, 544, 426, 240) == "360p", "540p engine, 426x240");
    check(refused(640, 368, 240, 176) == "cif", "360p engine, 240x176");
    check(refused(1280, 720, 1280, 64) == "exact", "no smaller engine holds a wide strip");
    check(refused(1920, 1088, 640, 360).empty() && refused(1920, 1088, 1920, 1080).empty(), "1080p engine from 640x360");
    check(refused(640, 368, 320, 240).empty() && refused(640, 368, 426, 240).empty(), "360p engine from 320x240");
    check(refused(352, 288, 64, 64).empty() && refused(176, 144, 176, 144).empty(), "small engines take every size");
}

// A live encoder: other QPs from picture to picture, and a keyframe in the middle of a group.
void live_control() {
    RuntimeConfiguration configuration;
    configuration.codec.gop_size = 32;
    configuration.codec.intra_qp = 30;
    auto engine = std::make_shared<StandInSession>();
    auto runtime = Runtime::create(
        configuration, std::move(dcvcuf::make_adapter().value()->create_sessions(configuration, engine).value()));
    if (!runtime) return check(false, runtime.error().describe());
    auto& live = runtime.value();
    std::vector<std::pair<FrameType, std::int64_t>> units;
    std::vector<std::int64_t> times;
    for (int index = 0; index < 20; ++index) {
        if (index == 3) check(static_cast<bool>(live.set_qp(20)), "the QP can change");
        if (index == 12) check(static_cast<bool>(live.request_keyframe()), "a keyframe can be requested");
        check(static_cast<bool>(live.send_frame(picture(index * 10))), "a frame is accepted");
        while (auto unit = live.receive_access_unit()) {
            units.emplace_back(unit.value().frame_type(), unit.value().timestamp().count());
            check(static_cast<bool>(live.send_access_unit(unit.value())), "a unit decodes");
            while (auto frame = live.receive_frame()) times.push_back(frame.value().timestamp().count());
        }
    }
    using enum FrameType;
    check(units == std::vector<std::pair<FrameType, std::int64_t>>{{intra, 0}, {predicted, 10}, {predicted, 90}, {intra, 120}},
          "the open group ends before the requested keyframe");
    check(times.size() == 13U && times.back() == 120, "and no picture is lost or added");
    check(engine->qps == std::vector<std::uint32_t>{30, 20, 20, 20}, "a group has the QP of its last picture");
    check(!live.set_qp(64), "a QP beyond 63 is refused");

    // Requests from another thread, as when a receiver asks over the network, never get between a frame and its encoder.
    int refused_requests = 0, refused_frames = 0;
    std::thread receiver([&] {
        for (int request = 0; request < 2000; ++request) refused_requests += live.request_keyframe() ? 0 : 1;
    });
    for (int index = 20; index < 20000; ++index) {
        refused_frames += live.send_frame(picture(index * 10)) ? 0 : 1;
        while (live.receive_access_unit()) {}
    }
    receiver.join();
    check(refused_requests == 0 && refused_frames == 0, "requests from another thread do not disturb encoding");
}

// A receiver that lost groups: which ones it refuses, and from where the encoder goes on.
void recovery() {
    auto engine = std::make_shared<StandInSession>();
    auto sender = open(65528, engine, 3);
    auto receiver = open(65528, std::make_shared<StandInSession>());
    std::vector<Packet> sent;
    std::int64_t time = 0;
    const auto next = [&](int pictures = 8) {
        for (int index = 0; index < pictures; ++index, time += 10) {
            check(static_cast<bool>(sender.encoder->send_frame(picture(time))), "a frame is accepted");
        }
        sent.push_back(sender.encoder->receive_access_unit().value());
        return sent.back();
    };
    const auto decoded = [&](const Packet& packet) {
        auto taken = receiver.decoder->send_access_unit(packet);
        while (receiver.decoder->receive_frame()) {}
        if (!taken) check(taken.error().code() == ErrorCode::missing_reference, "a group after a lost one names the reason");
        return static_cast<bool>(taken);
    };
    check(decoded(next(1)), "the intra unit arrives");
    next();  // and the first group does not
    check(!decoded(next()) && !decoded(next()), "nothing after a lost group decodes");
    check(sender.encoder->return_to(Timestamp(5)).value() && engine->rewound == std::vector<std::size_t>{3},
          "the encoder goes back to the last picture decoded");
    const auto repair = next();
    check(decoded(repair) && !decoded(repair) && decoded(next()), "and the receiver goes on from there, with each group once");
    check(sender.encoder->return_to(Timestamp(time - 10)).value() && engine->rewound.size() == 1U,
          "with nothing lost there is nothing to do");
    const auto last = time - 10;
    for (int group = 0; group < 4; ++group) next();
    check(!sender.encoder->return_to(Timestamp(last)).value() && engine->rewound.size() == 1U,
          "a state that is too old is gone, and nothing changes");
    check(!sender.encoder->return_to(Timestamp(-1)).value(), "nor is there one from before the first picture");
    check(!decoded(next()), "so the receiver needs a keyframe");
    // A recording of all that was sent, with the groups that the receiver lost, plays with as many kept states.
    auto playing = std::make_shared<StandInSession>();
    auto player = open(65528, playing, 3);
    std::size_t pictures = 0;
    for (const auto& unit : sent) {
        check(static_cast<bool>(player.decoder->send_access_unit(unit)), "a recording plays");
        while (player.decoder->receive_frame()) ++pictures;
    }
    check(pictures == static_cast<std::size_t>(time / 10) && playing->followed == engine->rewound,
          "without a gap, and goes back where the encoder did");

    // However many groups are lost, 256 as well, the next one is not taken for the one after the last decoded.
    check(static_cast<bool>(sender.encoder->reset()), "a reset starts a new sequence");
    check(decoded(next(1)), "with an intra unit");
    next();
    bool none = true;
    for (int group = 0; group < 300; ++group) none = !decoded(next()) && none;
    check(none, "a group never passes for another one");
    // Numbers go up to 65535 and start over.
    check(static_cast<bool>(sender.encoder->reset()), "a reset starts a new sequence");
    check(decoded(next(1)), "with an intra unit");
    bool all = true;
    for (int group = 0; group < 65600; ++group) {
        all = decoded(next()) && all;
        sent.clear();
    }
    check(all, "a sequence can be longer than the numbers");
    next();
    check(!decoded(next()), "a lost group shows there as well");

    // Groups end at pictures 8, 16, ... The one that ends at 128 resets the memory. If it is lost, the next one does.
    check(static_cast<bool>(sender.encoder->reset()), "a reset starts a new sequence");
    next(1);
    engine->resets.clear();
    for (int group = 0; group < 17; ++group) next();
    check(sender.encoder->return_to(Timestamp(time - 17 * 10)).value(), "the encoder goes back two groups");
    for (int group = 0; group < 17; ++group) next();
    std::vector<bool> resets(34);
    resets[15] = resets[17] = resets[33] = true;
    check(engine->resets == resets, "and resets the memory when the receiver needs it");

    check(!open(8, engine).encoder->return_to(Timestamp(0)).value(), "an encoder that keeps no states never goes back");

    // Through the runtime a state that is gone becomes a keyframe, after the open group.
    RuntimeConfiguration configuration;
    configuration.codec.gop_size = 65528;
    configuration.codec.kept_states = 1;
    auto runtime = Runtime::create(
        configuration, std::move(dcvcuf::make_adapter().value()->create_sessions(configuration, engine).value()));
    if (!runtime) return check(false, runtime.error().describe());
    std::vector<std::pair<FrameType, std::int64_t>> units;
    for (int index = 0; index < 29; ++index) {
        if (index == 9) check(runtime.value().recover(Timestamp(0)).value(), "the runtime goes back");
        if (index == 28) check(!runtime.value().recover(Timestamp(0)).value(), "or starts over");
        check(static_cast<bool>(runtime.value().send_frame(picture(index * 10))), "a frame is accepted");
        while (auto unit = runtime.value().receive_access_unit()) {
            units.emplace_back(unit.value().frame_type(), unit.value().timestamp().count());
        }
    }
    using enum FrameType;
    check(units == std::vector<std::pair<FrameType, std::int64_t>>{
                       {intra, 0}, {predicted, 10}, {predicted, 90}, {predicted, 170}, {predicted, 250}, {intra, 280}},
          "with a keyframe only when it has to");
}

}  // namespace

// A group's pictures are copied out when they are taken, not before.
void late_copies() {
    const auto packets = run(32, 9).packets;
    auto engine = std::make_shared<StandInSession>();
    auto sessions = open(32, engine);
    check(static_cast<bool>(sessions.decoder->send_access_unit(packets.at(0))) &&
              static_cast<bool>(sessions.decoder->receive_frame()) &&
              static_cast<bool>(sessions.decoder->send_access_unit(packets.at(1))), "a keyframe and a group decode");
    check(engine->copied == 0U, "no picture of the group is copied yet");
    for (std::size_t taken = 1; taken <= 8U; ++taken) {
        const auto frame = sessions.decoder->receive_frame();
        check(frame && frame.value().timestamp().count() == static_cast<std::int64_t>(taken) * 10, "pictures come in order");
        check(engine->copied == taken, "one copy for each picture taken");
    }
}

int main() {
    native_picture_sizes();
    late_copies();
    compact_units();
    recovery();

    const auto repeated = run(32, 100);
    check(repeated.keyframes == std::vector<int>{0, 33, 66, 99}, "GOP 32 repeats: a keyframe, then 32 pictures");
    check(repeated.groups == std::vector<int>{1, 9, 17, 25, 34, 42, 50, 58, 67, 75, 83, 91},
          "groups of eight fill every GOP");
    check(repeated.resets == std::vector<bool>(12), "a short GOP needs no reset of the memory");

    const auto single = run(65528, 300);
    check(single.keyframes == std::vector<int>{0}, "a long GOP has one keyframe");
    std::vector<int> resets;  // the last picture of each group that resets
    for (std::size_t group = 0; group < single.resets.size(); ++group) {
        if (single.resets[group]) resets.push_back(single.groups[group] + 7);
    }
    check(resets == std::vector<int>{128, 256}, "and resets the memory every 128 pictures");
    const auto longer = run(256, 600);
    check(longer.keyframes == std::vector<int>{0, 257, 514} &&
              std::count(longer.resets.begin(), longer.resets.end(), true) == 4, "every GOP resets the memory alike");

    const auto partial = run(32, 12);
    check(partial.groups == std::vector<int>{1, 9}, "flushing emits the unfinished group");
    check(partial.times.size() == 12U, "without the pictures that pad it");
    for (std::size_t index = 0; index < partial.times.size(); ++index) {
        check(partial.times[index] == static_cast<std::int64_t>(index) * 10, "each picture keeps its own time");
    }
    check(run(1, 5).keyframes == std::vector<int>{0, 1, 2, 3, 4}, "GOP 1 is all intra");

    live_control();

    if (failures == 0) std::cout << "DCVC-UF adapter tests passed\n";
    return failures == 0 ? 0 : 1;
}
