// DCVC-UF's packets without a GPU: where keyframes and memory resets fall,
// which pictures a packet holds, and what flushing does. A stand-in engine
// replaces the networks. Also which pictures native TensorRT plans refuse.

#include "backend/tensorrt/picture_size.hpp"
#include "execution_session.hpp"

#include "nvcr/dcvcuf/adapter.hpp"
#include "nvcr/runtime/runtime.hpp"

#include <cstddef>
#include <iostream>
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
    Result<std::vector<Frame>> decode_predicted(
        std::span<const std::byte>, std::uint8_t, std::uint32_t, std::uint32_t, std::uint32_t,
        std::span<const Timestamp> timestamps, bool) override {
        std::vector<Frame> frames;
        for (const auto timestamp : timestamps) frames.push_back(picture(timestamp.count()));
        return frames;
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
};

// Encodes pictures 0, 1, 2, ... at 10 us each and decodes the packets.
Run run(std::uint32_t gop, int pictures) {
    RuntimeConfiguration configuration;
    configuration.codec.gop_size = gop;
    auto engine = std::make_shared<StandInSession>();
    auto adapter = dcvcuf::make_adapter();
    auto sessions = adapter.value()->create_sessions(configuration, engine);
    Run result;
    if (!sessions) {
        check(false, sessions.error().describe());
        return result;
    }
    auto& [encoder, decoder, statistics] = sessions.value();
    static_cast<void>(statistics);
    for (int index = 0; index <= pictures; ++index) {
        check(static_cast<bool>(index < pictures ? encoder->send_frame(picture(index * 10)) : encoder->flush()),
              "input is accepted");
        while (auto packet = encoder->receive_access_unit()) {
            auto& first = packet.value().frame_type() == FrameType::intra ? result.keyframes : result.groups;
            first.push_back(static_cast<int>(packet.value().timestamp().count() / 10));
            check(static_cast<bool>(decoder->send_access_unit(packet.value())), "a packet decodes");
            while (auto frame = decoder->receive_frame()) result.times.push_back(frame.value().timestamp().count());
        }
    }
    result.resets = engine->resets;
    return result;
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

}  // namespace

int main() {
    native_picture_sizes();

    const auto repeated = run(32, 100);
    check(repeated.keyframes == std::vector<int>{0, 33, 66, 99}, "GOP 32 repeats: a keyframe, then 32 pictures");
    check(repeated.groups == std::vector<int>{1, 9, 17, 25, 34, 42, 50, 58, 67, 75, 83, 91},
          "groups of eight fill every GOP");
    check(repeated.resets == std::vector<bool>{0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1}, "every GOP resets the memory alike");

    const auto single = run(65528, 100);
    check(single.keyframes == std::vector<int>{0}, "a long GOP has one keyframe");
    check(single.resets == std::vector<bool>{0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0},
          "and resets the memory every 32 pictures, as upstream");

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
