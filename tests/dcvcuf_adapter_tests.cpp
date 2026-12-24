// DCVC-UF's packets without a GPU: where keyframes and memory resets fall,
// which pictures a packet holds, and what flushing does. A stand-in engine
// replaces the networks.

#include "execution_session.hpp"

#include "nvcr/dcvcuf/adapter.hpp"

#include <cstddef>
#include <iostream>
#include <memory>
#include <span>
#include <string>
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
    std::vector<bool> resets;  // the reset flag of every encoded group

    Result<dcvcuf::Encoded> encode_intra(const Frame&, std::uint32_t) override {
        return dcvcuf::Encoded{{std::byte{1}}, 1};
    }
    Result<Frame> decode_intra(std::span<const std::byte>, std::uint8_t, std::uint32_t, std::uint32_t,
                               std::uint32_t, Timestamp timestamp) override {
        return picture(timestamp.count());
    }
    Result<dcvcuf::Encoded> encode_predicted(std::span<const Frame> frames, std::uint32_t, bool reset) override {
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

}  // namespace

int main() {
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

    if (failures == 0) std::cout << "DCVC-UF adapter tests passed\n";
    return failures == 0 ? 0 : 1;
}
