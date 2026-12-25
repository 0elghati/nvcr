// Live streams over a simulated link, in simulated time: loss, reordering, outages, a link that gets slower, a decoder
// that does not keep up, and datagrams of any bytes. A stand-in codec makes units of the sizes that the QP asks for; each
// builds on the one before, and its decoder takes only those whose state it has.

#include "codec/earlier_states.hpp"
#include "live/redundancy.hpp"
#include "live/rtp.hpp"

#include <nvcr/live.hpp>
#include <nvcr/nvcr.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace nvcr;
using namespace std::chrono_literals;
using live::Datagram;
using live::Time;

int failures = 0;

void expect(bool condition, const std::string& message) {
    if (condition) return;
    std::printf("FAIL: %s\n", message.c_str());
    ++failures;
}

// ---- a codec whose units are a number, the number they build on, and padding ----------------------------------------

struct Counts final {
    int keyframes{0};
    int wrong_state{0};  // units that the decoder had no state for
};

class Encoder final : public IEncoderSession {
public:
    Encoder(std::size_t kept, std::size_t group) : group_(group), units_(kept) {}
    Result<void> send_frame(const Frame& frame) override {
        const bool intra = starts_sequence();
        if (!intra && waiting_.empty()) first_ = frame.timestamp();
        if (!intra) waiting_.push_back(frame.timestamp());
        if (!intra && waiting_.size() < group_) return {};
        AccessUnit unit;
        const auto time = intra ? frame.timestamp() : first_;
        if (intra) units_.intra(time);
        else units_.predicted(unit, time);
        waiting_.clear();
        const auto bits = intra ? 60'000 * std::exp(0.042 * qp_) : 4'000 * std::exp(0.057 * qp_) * static_cast<double>(group_);
        std::vector<std::byte> bytes(static_cast<std::size_t>(std::max(bits / 8, 16.0)));
        const auto on = unit.dependencies.empty() ? 0 : unit.dependencies.front();
        for (std::size_t index = 0; index < 8; ++index) {
            bytes[index] = static_cast<std::byte>((index < 4 ? unit.decode_order_index : on) >> 8 * (index % 4));
        }
        started_ = true;
        out_.emplace_back(std::move(bytes), time, intra ? FrameType::intra : FrameType::predicted);
        return {};
    }
    Result<Packet> receive_access_unit() override {
        if (out_.empty()) return Error(flushed_ ? ErrorCode::end_of_stream : ErrorCode::try_again, "empty");
        auto packet = std::move(out_.front());
        out_.pop_front();
        return packet;
    }
    Result<void> flush() override { return flushed_ = true, Result<void>{}; }
    Result<void> reset() override {
        units_.reset();
        waiting_.clear();
        started_ = flushed_ = false;
        return {};
    }
    Result<void> set_qp(std::uint32_t qp) override { return qp_ = qp, Result<void>{}; }
    bool starts_sequence() const override { return !started_ && waiting_.empty(); }
    Result<bool> return_to(Timestamp time) override { return units_.go_back(time).has_value(); }

private:
    std::size_t group_;  // pictures in a predicted unit
    std::vector<Timestamp> waiting_;
    Timestamp first_{};
    codec::SentUnits units_;
    std::deque<Packet> out_;
    std::uint32_t qp_{30};
    bool started_{false}, flushed_{false};
};

class Decoder final : public IDecoderSession {
public:
    explicit Decoder(Counts& counts) : counts_(counts) {}
    Result<void> send_access_unit(const Packet& packet) override {
        const auto word = [&](std::size_t at) {
            std::uint32_t value = 0;
            for (std::size_t index = 4; index-- > 0;) value = value << 8U | std::to_integer<std::uint32_t>(packet.data()[at + index]);
            return value;
        };
        const bool intra = packet.frame_type() == FrameType::intra;
        if (!intra && (!state_ || *state_ != word(4))) {
            ++counts_.wrong_state;
            return Error(ErrorCode::missing_reference, "no such state");
        }
        counts_.keyframes += intra ? 1 : 0;
        state_ = intra ? 0 : word(0);
        out_.push_back(Frame::create(2, 2, PixelFormat::yuv420p8, packet.timestamp()).value());
        return {};
    }
    Result<Frame> receive_frame() override {
        if (out_.empty()) return Error(ErrorCode::try_again, "empty");
        auto frame = std::move(out_.front());
        out_.pop_front();
        return frame;
    }
    Result<void> flush() override { return {}; }
    Result<void> reset() override { return state_.reset(), Result<void>{}; }

private:
    Counts& counts_;
    std::optional<std::uint32_t> state_;
    std::deque<Frame> out_;
};

Runtime runtime(std::size_t kept, Counts& counts, std::size_t group = 1) {
    codec::Sessions sessions;
    sessions.encoder = std::make_unique<Encoder>(kept, group);
    sessions.decoder = std::make_unique<Decoder>(counts);
    RuntimeConfiguration configuration;
    configuration.runtime.log_level = LogLevel::off;
    return std::move(Runtime::create(configuration, std::move(sessions)).value());
}

// ---- a link in one direction ----------------------------------------------------------------------------------------

struct Link final {
    double bits_per_second{20e6};
    std::chrono::microseconds delay{10ms};
    double loss{0};
    double reordered{0};  // the share that takes 3 ms longer
    double doubled{0};
    std::chrono::microseconds queue{300ms};  // more than that is dropped
    bool down{false};

    std::multimap<Time, Datagram> flying;
    Time free;
    std::uint64_t bytes{0};

    void put(Datagram datagram, Time now, std::mt19937& random) {
        std::uniform_real_distribution<double> chance(0, 1);
        const auto start = std::max(now, free);
        if (start - now > queue) return;
        const auto size = datagram.size() + 28;
        free = start + std::chrono::duration_cast<Time::duration>(std::chrono::duration<double>(8.0 * static_cast<double>(size) / bits_per_second));
        if (down || chance(random) < loss) return;
        bytes += size;
        const auto arrival = free + delay + (chance(random) < reordered ? 3ms : 0ms);
        if (chance(random) < doubled) flying.emplace(arrival + 1ms, datagram);
        flying.emplace(arrival, std::move(datagram));
    }
    std::vector<Datagram> arrived(Time now) {
        std::vector<Datagram> result;
        while (!flying.empty() && flying.begin()->first <= now) {
            result.push_back(std::move(flying.begin()->second));
            flying.erase(flying.begin());
        }
        return result;
    }
};

// ---- a run ----------------------------------------------------------------------------------------------------------

struct Scenario final {
    std::string name;
    double seconds{20};
    Link up{};
    Link down{};
    std::size_t kept{16};
    std::size_t group{1};
    std::chrono::microseconds decode{2ms};  // for a picture
    live::SenderOptions sender{2'000'000, 200'000, 6'000'000, 1200};
    std::function<void(double second, Link& up, Link& down)> change{};
    double receiver_from{0};
    double restart{1e9};  // of the sender,
    double receiver_restart{1e9};
    double first_time{0};
};

struct Outcome final {
    int sent{0}, shown{0}, skipped{0};
    double latency{0}, latency_95{0}, freeze{0};  // ms: the median, and the longest time without a new picture
    double late_rate{0};                          // bits per second over the last quarter
    Counts counts;
    live::SenderStatistics sender;
    live::ReceiverStatistics receiver;
};

Outcome run(const Scenario& scenario) {
    Outcome outcome;
    std::mt19937 random(5);
    auto encoder = runtime(scenario.kept, outcome.counts, scenario.group);
    auto decoder = runtime(0, outcome.counts);
    live::Sender sender(scenario.sender);
    live::Receiver receiver;
    auto up = scenario.up, down = scenario.down;
    const Time zero{1000s};
    const auto end = zero + std::chrono::duration_cast<Time::duration>(std::chrono::duration<double>(scenario.seconds));
    Time decoder_free = zero, last_shown = zero;
    std::vector<double> latencies;
    std::int64_t last_time = -1;
    std::uint64_t late_bytes = 0;
    int picture = 0;
    bool restarted = false, receiver_restarted = false;
    const auto first_time = std::chrono::duration_cast<Timestamp>(std::chrono::duration<double>(scenario.first_time));
    for (auto now = zero; now < end; now += 1ms) {
        const auto second = std::chrono::duration<double>(now - zero).count();
        if (scenario.change) scenario.change(second, up, down);
        if (second >= scenario.restart && !std::exchange(restarted, true)) {
            sender = live::Sender(scenario.sender);
            encoder = runtime(scenario.kept, outcome.counts, scenario.group);
        }
        if (second >= scenario.receiver_restart && !std::exchange(receiver_restarted, true)) {
            receiver = live::Receiver();
            decoder = runtime(0, outcome.counts);
        }
        if (now >= zero + std::chrono::microseconds(picture * std::int64_t{1'000'000} / 30)) {
            const auto room = sender.steer(encoder);
            expect(room.has_value(), scenario.name + ": the encoder follows");
            if (room && room.value()) {
                const auto time = first_time + std::chrono::duration_cast<Timestamp>(now - zero);
                expect(encoder.send_frame(Frame::create(2, 2, PixelFormat::yuv420p8, time).value()).has_value(), "a picture is coded");
                while (auto unit = encoder.receive_access_unit()) sender.send(unit.value());
                ++outcome.sent;
            } else {
                ++outcome.skipped;
            }
            ++picture;
        }
        while (auto datagram = sender.next(now)) up.put(std::move(*datagram), now, random);
        for (auto& datagram : up.arrived(now)) {
            if (second >= scenario.receiver_from) receiver.receive(datagram, now);
        }
        while (now >= decoder_free) {
            const auto unit = receiver.unit(now);
            if (!unit) break;
            const auto taken = decoder.send_access_unit(*unit);
            receiver.decoded(taken.has_value(), now);
            if (!taken) continue;
            decoder_free = now + scenario.decode;
            while (auto frame = decoder.receive_frame()) {
                const auto time = (frame.value().timestamp() - first_time).count();
                expect(time > last_time, scenario.name + ": pictures come in order");
                last_time = time;
                const auto late = std::chrono::duration<double, std::milli>(decoder_free - zero).count() - static_cast<double>(time) / 1000;
                latencies.push_back(late);
                if (outcome.shown > 0) outcome.freeze = std::max(outcome.freeze, std::chrono::duration<double, std::milli>(now - last_shown).count());
                last_shown = now;
                ++outcome.shown;
            }
        }
        while (auto datagram = receiver.next(now)) down.put(std::move(*datagram), now, random);
        for (auto& datagram : down.arrived(now)) sender.receive(datagram, now);
        if (second < 0.75 * scenario.seconds) late_bytes = up.bytes;
    }
    std::sort(latencies.begin(), latencies.end());
    if (!latencies.empty()) {
        outcome.latency = latencies[latencies.size() / 2];
        outcome.latency_95 = latencies[latencies.size() * 95 / 100];
    }
    outcome.late_rate = 8.0 * static_cast<double>(up.bytes - late_bytes) / (0.25 * scenario.seconds);
    outcome.sender = sender.statistics();
    outcome.receiver = receiver.statistics();
    std::printf("%-34s %4d sent %4d shown %3d skipped | late %4.0f ms, 95%% %4.0f ms, freeze %5.0f ms | %d keyframes %2d repairs, %d wrong | %5.2f Mbit/s at the end, rtt %3.0f ms, %d of %d lost\n",
                scenario.name.c_str(), outcome.sent, outcome.shown, outcome.skipped, outcome.latency, outcome.latency_95, outcome.freeze,
                outcome.counts.keyframes, static_cast<int>(outcome.sender.repairs), outcome.counts.wrong_state, outcome.late_rate / 1e6,
                static_cast<double>(outcome.sender.round_trip.count()) / 1000, static_cast<int>(outcome.sender.packets_lost),
                static_cast<int>(outcome.sender.packets));
    return outcome;
}

Link link(double megabits, std::chrono::microseconds delay, double loss = 0) {
    Link result;
    result.bits_per_second = megabits * 1e6;
    result.delay = delay;
    result.loss = loss;
    return result;
}

// The packets: what is written is read back, and nothing is read beyond the end of any bytes.
void check_packets() {
    using namespace live::rtp;
    const std::vector<std::byte> data(5, std::byte{7});
    const auto wire = write(Media{0x1234, 0x01020304, 0xA1B2C3D4, true, true, false, true, 13, data});
    const std::vector<int> expected{0x80, 0xE0, 0x12, 0x34, 1, 2, 3, 4, 0xA1, 0xB2, 0xC3, 0xD4, 0xA0, 13, 7, 7, 7, 7, 7};
    expect(std::equal(wire.begin(), wire.end(), expected.begin(), expected.end(),
                      [](std::byte is, int wanted) { return std::to_integer<int>(is) == wanted; }),
           "a media packet has the documented bytes");
    const auto media = read_media(wire);
    expect(media && media->number == 0x1234 && media->time == 0x01020304 && media->source == 0xA1B2C3D4 && media->first &&
               media->last && !media->keyframe && media->repair && media->round_trip == 13 && media->payload.size() == 5,
           "and is read back");
    for (std::size_t size = 0; size <= media_header_bytes; ++size) {
        expect(!read_media(View(wire).first(size)), "a media packet without a payload is not one");
    }

    Feedback feedback;
    feedback.report = Report{0xA1B2C3D4, 0xFFFE, {std::uint16_t{0}, std::nullopt, std::uint16_t{0x3000}}, 0x01020304};
    feedback.request = Request{0xA1B2C3D4, std::uint16_t{0x1122}};
    const auto report = write(feedback);
    const std::vector<int> bytes{0x8B, 205, 0, 6, 0, 0, 0, 0, 0xA1, 0xB2, 0xC3, 0xD4, 0xFF, 0xFE, 0, 3,
                                 0x80, 0, 0, 0, 0x9F, 0xFE, 0, 0, 1, 2, 3, 4,
                                 0x83, 206, 0, 3, 0, 0, 0, 0, 0xA1, 0xB2, 0xC3, 0xD4, 0, 96, 0x11, 0x22};
    expect(std::equal(report.begin(), report.end(), bytes.begin(), bytes.end(),
                      [](std::byte is, int wanted) { return std::to_integer<int>(is) == wanted; }),
           "feedback has the documented bytes");
    const auto read = read_feedback(report);
    expect(read.report && read.report->first == 0xFFFE && read.report->ages.size() == 3 && read.report->ages[0] == 0 &&
               !read.report->ages[1] && read.report->ages[2] == Report::oldest && read.report->time == 0x01020304,
           "a report is read back");
    expect(read.request && read.request->decoded == 0x1122, "and a request");
    const auto keyframe = read_feedback(write(Feedback{{}, Request{1, {}}}));
    expect(!keyframe.report && keyframe.request && !keyframe.request->decoded, "without a decoded unit it asks for a keyframe");

    expect(read_goodbye(write_goodbye(0xA1B2C3D4)) == 0xA1B2C3D4U && !read_goodbye(wire) && !read_media(write_goodbye(1)),
           "a goodbye names the stream");
    live::Sender sender;
    live::Receiver receiver;
    Counts counts;
    auto encoder = runtime(0, counts);
    expect(sender.steer(encoder).has_value() && encoder.send_frame(Frame::create(2, 2, PixelFormat::yuv420p8).value()).has_value(), "a picture is coded");
    sender.send(encoder.receive_access_unit().value());
    Time now{1000s};
    receiver.receive(sender.goodbye(), now);
    expect(!receiver.ended(), "a stream that never was does not end");
    for (; const auto datagram = sender.next(now); now += 10ms) receiver.receive(*datagram, now);
    receiver.receive(sender.goodbye(), now);
    expect(receiver.unit(now).has_value() && !receiver.ended(), "the last unit still comes");
    receiver.decoded(true, now);
    expect(receiver.ended() && !receiver.unit(now), "and then the stream has ended");

    expect(extend(0x1FFFE, std::uint16_t{2}) == 0x20002 && extend(0x20002, std::uint16_t{0xFFFE}) == 0x1FFFE, "numbers wrap around");
}

// Whichever packets of a group are lost, as many redundant ones bring them back.
void check_redundancy() {
    using Bytes = std::vector<std::byte>;
    std::mt19937 random(3);
    for (int round = 0; round < 400; ++round) {
        std::vector<Bytes> packets(1 + random() % live::most_protected);
        std::size_t longest = 0;
        for (auto& packet : packets) {
            packet.resize(1 + random() % 40);
            for (auto& byte : packet) byte = static_cast<std::byte>(random());
            longest = std::max(longest, packet.size());
        }
        const auto rows = live::protect(packets, 1 + random() % 8);
        std::vector<std::optional<Bytes>> arrived(packets.begin(), packets.end());
        std::map<std::size_t, Bytes> redundant;
        for (std::size_t row = 0; row < rows.size(); ++row) {
            if (random() % 4 != 0) redundant.emplace(row, rows[row]);
        }
        std::size_t lost = 0;
        for (std::size_t count = random() % 10; count > 0; --count) {
            auto& packet = arrived[random() % arrived.size()];
            lost += packet ? 1U : 0U;
            packet.reset();
        }
        const auto kept = arrived;
        const bool enough = lost <= redundant.size();
        expect(live::restore(arrived, redundant) == enough, "a group comes back if enough of it arrived");
        for (std::size_t at = 0; at < packets.size(); ++at) {
            auto wanted = packets[at];
            if (!kept[at]) wanted.resize(longest);  // zeros after its end
            expect(!enough || arrived[at] == wanted, "with the same bytes");
        }
    }
    expect(live::redundancy_for(17, 0) == 0 && live::redundancy_for(1, 0.05) == 0 && live::redundancy_for(17, 0.05) == 4 &&
               live::redundancy_for(48, 0.01) == 3 && live::redundancy_for(4, 0.3) == 2,
           "the redundancy follows the losses");

    const Bytes ten(10, std::byte{1});
    const live::rtp::Redundant packet{7, 9, 0xFFFFFFFF, 0xFFF0, 5, 2, ten};
    const auto wire = live::rtp::write(packet);
    const auto read = live::rtp::read_redundant(wire);
    expect(read && read->number == 7 && read->time == 9 && read->source == 0xFFFFFFFF && read->first == 0xFFF0 && read->packets == 5 &&
               read->row == 2 && read->bytes.size() == 10 && !live::rtp::read_media(wire),
           "a redundant packet is read back, and is no media packet");
    live::rtp::Media media;
    media.last = media.repair = true;
    media.payload = packet.bytes;
    auto block = live::rtp::block(media);
    block.resize(40);
    const auto unpacked = live::rtp::read_block(block);
    expect(unpacked && unpacked->last && unpacked->repair && !unpacked->first && !unpacked->keyframe && unpacked->payload.size() == 10,
           "a block has the length and the flags of its packet");
    block[0] = std::byte{1};
    expect(!live::rtp::read_block(block), "and no more bytes than there are");
}

// Any bytes, and real packets with changed bits, at both ends.
void check_any_bytes() {
    Counts counts;
    auto encoder = runtime(4, counts);
    auto decoder = runtime(0, counts);
    live::Sender sender;
    live::Receiver receiver;
    std::mt19937 random(11);
    const auto change = [&](Datagram datagram) {
        for (auto flips = random() % 4; flips > 0; --flips) datagram[random() % datagram.size()] ^= static_cast<std::byte>(1U << random() % 8);
        if (random() % 8 == 0) datagram.resize(random() % (datagram.size() + 1));
        return datagram;
    };
    const auto garbage = [&] {
        Datagram datagram(random() % 80);
        for (auto& byte : datagram) byte = static_cast<std::byte>(random());
        if (datagram.size() > 1 && random() % 2 == 0) datagram[0] = std::byte{0x80}, datagram[1] = static_cast<std::byte>(random() % 2 != 0 ? 205 : 96);
        return datagram;
    };
    Time now{1000s};
    int shown = 0;
    for (int picture = 0; picture < 3000; ++picture, now += 33ms) {
        expect(sender.steer(encoder).has_value(), "the encoder follows whatever is asked");
        expect(encoder.send_frame(Frame::create(2, 2, PixelFormat::yuv420p8, Timestamp(picture * 33'000)).value()).has_value(), "a picture is coded");
        while (auto unit = encoder.receive_access_unit()) sender.send(unit.value());
        for (int step = 0; step < 30; ++step) {
            const auto at = now + std::chrono::milliseconds(step);
            while (auto datagram = sender.next(at)) receiver.receive(change(std::move(*datagram)), at);
            receiver.receive(garbage(), at);
            while (auto unit = receiver.unit(at)) {
                const bool taken = unit->size() >= 8 && decoder.send_access_unit(*unit).has_value();
                receiver.decoded(taken, at);
                while (decoder.receive_frame()) ++shown;
            }
            while (auto datagram = receiver.next(at)) sender.receive(change(std::move(*datagram)), at);
            sender.receive(garbage(), at);
        }
    }
    expect(shown > 0, "some pictures survive");
    std::printf("%-34s %d of 3000 pictures\n", "damaged and random datagrams", shown);
}

}  // namespace

int main() {
    check_packets();
    check_redundancy();
    check_any_bytes();

    // Every case: how many of the pictures sent are shown at least, how late 95 % of them are at most and how long the
    // picture stands still at most, in ms, and how many keyframes it takes.
    const auto check = [](const Scenario& scenario, double shown, double late, double freeze, int keyframes) {
        const auto outcome = run(scenario);
        expect(outcome.shown >= shown * outcome.sent, scenario.name + ": enough pictures are shown");
        expect(outcome.latency_95 <= late, scenario.name + ": they come soon");
        expect(outcome.freeze <= freeze, scenario.name + ": without a long gap");
        expect(outcome.counts.keyframes <= keyframes, scenario.name + ": and few keyframes");
        expect(outcome.counts.wrong_state == 0, scenario.name + ": a decoder gets only what it can decode");
        return outcome;
    };
    const auto clean = check({.name = "clean, 20 ms round trip"}, 1, 40, 50, 1);
    expect(clean.sender.packets_lost == 0 && clean.receiver.interruptions == 0, "nothing is lost without a reason");
    check({.name = "1 % lost, 10 ms round trip", .up = link(20, 5ms, 0.01), .down = link(20, 5ms, 0.01)}, 0.98, 80, 150, 1);
    check({.name = "1 % lost, 50 ms round trip", .up = link(20, 25ms, 0.01), .down = link(20, 25ms, 0.01)}, 0.95, 80, 250, 1);
    check({.name = "1 % lost, 120 ms round trip", .up = link(20, 60ms, 0.01), .down = link(20, 60ms, 0.01)}, 0.94, 110, 400, 1);
    check({.name = "5 % lost, 10 ms round trip", .up = link(20, 5ms, 0.05), .down = link(20, 5ms, 0.05)}, 0.95, 120, 250, 1);
    check({.name = "5 % lost, 50 ms round trip", .up = link(20, 25ms, 0.05), .down = link(20, 25ms, 0.05)}, 0.95, 80, 250, 1);
    check({.name = "5 % lost, 120 ms round trip", .up = link(20, 60ms, 0.05), .down = link(20, 60ms, 0.05)}, 0.94, 110, 450, 2);
    auto messy = link(20, 25ms, 0.01);
    messy.reordered = 0.1;
    messy.doubled = 0.05;
    check({.name = "reordered and doubled", .up = messy, .down = messy}, 0.92, 150, 500, 1);

    const auto outage = [](double length) {
        return [=](double second, Link& up, Link& down) { up.down = down.down = second >= 8 && second < 8 + length; };
    };
    const auto far = link(20, 25ms);
    check({.name = "outage of 0.1 s", .up = far, .down = far, .change = outage(0.1)}, 0.98, 60, 250, 1);
    check({.name = "outage of 0.3 s", .up = far, .down = far, .change = outage(0.3)}, 0.97, 60, 450, 1);
    check({.name = "outage of 1 s", .up = far, .down = far, .change = outage(1)}, 0.93, 60, 1300, 2);
    check({.name = "outage of 1 s, 64 kept states", .up = far, .down = far, .kept = 64, .change = outage(1)}, 0.93, 60, 1200, 1);
    check({.name = "outage of 5 s", .up = far, .down = far, .change = outage(5)}, 0.73, 120, 5300, 2);
    check({.name = "outage of 0.3 s, no kept states", .up = far, .down = far, .kept = 0, .change = outage(0.3)}, 0.97, 60, 600, 2);

    for (const double megabits : {0.5, 1.0, 3.0}) {
        const auto outcome = check({.name = "link of " + std::to_string(megabits).substr(0, 3) + " Mbit/s", .seconds = 40, .up = link(megabits, 25ms), .down = far},
                                   0.95, 150, 400, 2);
        expect(outcome.late_rate > 0.85e6 * megabits, "the rate finds what the link carries");
    }
    const auto slower = [](double megabits) {
        return [=](double second, Link& up, Link&) { up.bits_per_second = second >= 15 && second < 30 ? megabits * 1e6 : 5e6; };
    };
    check({.name = "5 Mbit/s, for 15 s 2.5", .seconds = 45, .up = link(5, 25ms), .down = far, .change = slower(2.5)}, 0.98, 150, 150, 1);
    check({.name = "5 Mbit/s, for 15 s 1", .seconds = 45, .up = link(5, 25ms), .down = far, .kept = 32, .change = slower(1)}, 0.95, 150, 900, 1);

    // Units of eight pictures, of which each is shown as one here.
    check({.name = "groups, 1 % lost", .up = link(20, 25ms, 0.01), .down = link(20, 25ms, 0.01), .kept = 6, .group = 8}, 0.11, 450, 650, 1);
    check({.name = "groups, outage of 0.4 s", .up = far, .down = far, .kept = 6, .group = 8, .change = outage(0.4)}, 0.11, 600, 900, 1);
    check({.name = "groups, 5 Mbit/s, for 15 s 1", .seconds = 45, .up = link(5, 25ms), .down = far, .kept = 6, .group = 8, .change = slower(1)}, 0.1, 700, 2000, 1);
    check({.name = "decoder at 25 pictures/s", .decode = 40ms}, 0.75, 350, 150, 1);
    const auto joined = check({.name = "receiver joins after 5 s", .receiver_from = 5}, 0.74, 60, 100, 1);
    expect(joined.sender.keyframes == 2, "a receiver that joins gets a keyframe");
    check({.name = "sender starts again after 10 s", .restart = 10}, 0.98, 250, 300, 2);
    const auto again = check({.name = "receiver starts again after 10 s", .up = link(5, 25ms), .down = far, .receiver_restart = 10}, 0.98, 250, 350, 2);
    expect(again.late_rate > 4e6, "the rate does not suffer from another clock");
    check({.name = "times wrap around", .seconds = 40, .first_time = 47'700}, 1, 40, 60, 1);
    // More packets than a number has values. A receiver that joined after that still names the unit it has.
    const auto wrapped = check({.name = "numbers wrap around", .seconds = 190, .up = link(20, 5ms, 0.001), .down = link(20, 5ms),
                                .sender = {5'000'000, 200'000, 6'000'000, 1200},
                                .change = [](double second, Link& up, Link& down) { up.down = down.down = second >= 185 && second < 185.3; },
                                .receiver_from = 165}, 0.12, 60, 400, 1);
    expect(wrapped.sender.packets > 80'000 && wrapped.sender.repairs == 1, "the numbers wrapped");
    if (failures == 0) std::printf("live tests passed\n");
    return failures == 0 ? 0 : 1;
}
