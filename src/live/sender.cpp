#include "nvcr/live.hpp"

#include "redundancy.hpp"
#include "rtp.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <mutex>
#include <random>
#include <utility>

namespace nvcr::live {
namespace {

using namespace std::chrono_literals;
using Seconds = std::chrono::duration<double>;

constexpr double pace = 2.0;            // datagrams go out at so many times the rate, to leave room for large units,
constexpr auto burst = 2ms;             // and as many at once as this takes
constexpr double media_share = 0.9;     // of the rate for units; the rest is for headers and packets sent again
constexpr double most_waiting = 0.3;    // seconds of datagrams to send, above which there is no room for a picture
constexpr double late = 0.005;          // seconds after which a packet that should have arrived is lost
constexpr auto memory = 2s;             // for how long packets can be sent again
constexpr std::size_t most_units = 256; // that a request can name

// The rate follows the time that packets take: what they take longer than usual, they wait in a queue on the way.
constexpr double usual_window = 10;     // seconds over which the shortest time is the usual one
constexpr double other_clock = 2;       // seconds that no report is late
constexpr double queue_window = 0.05;   // and those, or one unit, over which the shortest one tells the queue
constexpr double long_queue = 0.04;     // seconds
constexpr double short_queue = 0.015;
constexpr double rate_window = 0.2;     // seconds, or two units, over which arrivals tell what the encoder really makes
constexpr double loss_window = 1;       // seconds
constexpr double much_lost = 0.1;       // of the packets in it
constexpr double growth = 0.25;         // of the rate in a second,
constexpr double fast_growth = 1;       // or this up to what the link carried when it had a queue
constexpr double link_share = 0.9;      // of what the link carries, less what its queue needs to empty
constexpr double least_share = 0.5;

// Redundant packets cost bits all the time, and packets sent again cost a round trip, but only when one was lost.
constexpr double long_round_trip = 0.04;  // seconds from which redundant packets are worth it
constexpr double some_lost = 0.003;       // of the packets, likewise
constexpr double loss_average = 0.003;    // the weight of each packet in the average,
constexpr int longest_run = 4;            // but of so many lost in a row at most: redundant packets don't help in an outage
constexpr double loss_margin = 1.5;       // that the next losses can be above the average
constexpr std::size_t usual_group = 48;   // packets of a unit that redundant ones protect together

}  // namespace

struct Sender::Impl final {
    struct Waiting final {
        rtp::Bytes datagram;  // without its number
        bool last;            // of its unit
        Timestamp time;
        bool starts_over;
        std::size_t protects{0};  // for a redundant packet, how many packets before it
    };
    struct Sent final {
        rtp::Bytes datagram;
        Time at;
        int times{1};
        bool arrived{false};
        bool waits{false};  // to be sent again
    };
    struct Unit final {
        std::uint16_t last_packet;
        Timestamp time;
    };
    struct Arrival final {
        double reported;  // on the sender's clock,
        double at;        // and on the receiver's
        std::size_t bytes;
        std::optional<double> transit;  // from one clock to the other, so only differences count
    };
    struct Repair final {  // what the receiver asked for
        std::optional<std::uint16_t> decoded;
        std::optional<Timestamp> from;  // nothing: a keyframe
    };

    explicit Impl(const SenderOptions& chosen)
        : options(chosen), rate(static_cast<double>(chosen.bits_per_second)) {
        std::random_device random;
        source = random();
        next_number = random() & 0xFFFFU;
        first_number = next_number;
        options.datagram_bytes = std::clamp<std::size_t>(options.datagram_bytes, 100, 65'000);
        options.most_bits_per_second = std::max(options.most_bits_per_second, options.least_bits_per_second);
        limit();
    }

    SenderOptions options;
    mutable std::mutex mutex;
    SenderStatistics count;
    std::uint32_t source{};

    std::deque<Waiting> waiting;
    std::size_t waiting_bytes{};
    std::deque<Sent> sent;  // from first_number on
    std::uint64_t first_number{}, next_number{};
    std::deque<std::uint64_t> again;
    std::uint64_t useless{};  // packets before this one no longer help the receiver
    std::deque<Unit> units;   // the last ones that were sent whole
    Time paced;               // when the next datagram can go

    std::optional<Repair> wanted;     // of the encoder,
    std::optional<Repair> repairing;  // on its way since then,
    bool repair_coded{false};         // whether its unit has come out of the encoder,
    std::optional<Time> repair_sent;  // and when all of it was sent

    double rate;
    double encoder_rate{};
    double round_trip{};
    std::optional<Time> start;            // of this side's clock
    std::optional<std::uint32_t> report_time;  // of the last report, on the receiver's clock,
    double reported{};                    // and when it came, on this one
    double receiver_clock{};
    std::optional<double> last_transit;
    std::deque<Arrival> arrivals;         // of the last second
    std::deque<std::pair<double, double>> shortest;  // transit of each second of usual_window
    std::deque<std::pair<double, int>> losses;  // when, and 1 for a packet that arrived the first time or -1 for a lost one
    double rate_changed{}, hold_until{};
    double carried{};                     // by the link when it last had a queue, in bits per second
    double loss{};                        // the average share of packets lost
    int lost_run{};                       // in a row, up to now
    double redundant_share{};             // the average size of redundant packets, against the others
    std::uint16_t next_redundant{};       // number
    std::optional<Timestamp> last_time;   // of a unit,
    double step{};                        // and what is usual between two, in seconds

    void limit() {
        rate = std::clamp(rate, static_cast<double>(options.least_bits_per_second),
                          static_cast<double>(options.most_bits_per_second));
        count.bits_per_second = static_cast<std::uint64_t>(rate);
    }
    [[nodiscard]] double seconds(Time now) {
        if (!start) start = now;
        return Seconds(now - *start).count();
    }

    // Whether what was asked for is on its way and could not have helped yet.
    [[nodiscard]] bool still_repairing(const std::optional<std::uint16_t>& decoded, Time now) const {
        if (!repairing || repairing->decoded != decoded) return false;
        return !repair_sent || Seconds(now - *repair_sent).count() < round_trip + 0.15;
    }

    void ask(const rtp::Request& request, Time now) {
        if (request.source != source || still_repairing(request.decoded, now)) return;
        Repair repair{request.decoded, {}};
        // The newest one with this number: they wrap around.
        const auto unit = std::find_if(units.rbegin(), units.rend(),
                                       [&](const Unit& known) { return request.decoded == known.last_packet; });
        if (unit != units.rend()) repair.from = unit->time;
        wanted = repair;
        repairing = repair;
        repair_coded = false;
        repair_sent.reset();
        // Nothing sent so far helps the receiver.
        waiting.clear();
        waiting_bytes = 0;
        again.clear();
        useless = next_number;
    }

    void send(const Packet& unit) {
        const bool keyframe = unit.frame_type() == FrameType::intra;
        const bool repair = repairing && !repair_coded;
        // Neither a unit from before the encoder knew of the request helps, nor what it held back before a keyframe.
        if (wanted || (repair && !keyframe && !repairing->from)) return;
        if (repair) repair_coded = true;
        if (keyframe) ++count.keyframes;
        else if (repair) ++count.repairs;
        if (last_time && unit.timestamp() > *last_time) {
            const auto since = Seconds(unit.timestamp() - *last_time).count();
            step = step == 0 ? since : 0.9 * step + 0.1 * since;
        }
        last_time = unit.timestamp();
        const auto data = unit.data();
        // The longest redundant packet has to fit too.
        const auto most = options.datagram_bytes - rtp::redundant_header_bytes - rtp::block_header_bytes;
        const auto time = unit.timestamp().count();
        rtp::Media media;
        media.source = source;
        media.time = static_cast<std::uint32_t>((time * 9 + (time < 0 ? -50 : 50)) / 100);
        media.keyframe = keyframe;
        media.repair = repair && !keyframe;
        const auto packets = (data.size() + most - 1) / most, groups = (packets + usual_group - 1) / usual_group;
        const bool protect_it = round_trip > long_round_trip && loss > some_lost;
        std::vector<rtp::Bytes> blocks;
        std::size_t bytes = 0, redundant_bytes = 0;
        for (std::size_t packet = 0; packet < packets; ++packet) {
            media.first = packet == 0;
            media.last = packet + 1 == packets;
            media.payload = data.subspan(packet * most, std::min(most, data.size() - packet * most));
            waiting.push_back({rtp::write(media), media.last, unit.timestamp(), repair});
            bytes += waiting.back().datagram.size();
            if (!protect_it) continue;
            blocks.push_back(rtp::block(media));
            if ((packet + 1) * groups / packets == packet * groups / packets) continue;  // the group goes on
            const auto rows = protect(blocks, redundancy_for(blocks.size(), loss_margin * loss));
            for (std::size_t row = 0; row < rows.size(); ++row) {
                waiting.push_back({rtp::write(rtp::Redundant{0, media.time, source, 0, static_cast<std::uint8_t>(blocks.size()),
                                                             static_cast<std::uint8_t>(row), rows[row]}),
                                   false, unit.timestamp(), false, blocks.size()});
                redundant_bytes += waiting.back().datagram.size();
            }
            blocks.clear();
        }
        waiting_bytes += bytes + redundant_bytes;
        redundant_share += 0.1 * (static_cast<double>(redundant_bytes) / static_cast<double>(bytes) - redundant_share);
    }

    std::optional<Datagram> next(Time now) {
        if (now < paced) return std::nullopt;
        while (!again.empty()) {
            const auto number = again.front();
            again.pop_front();
            if (number < std::max(first_number, useless)) continue;
            auto& packet = sent[number - first_number];
            packet.waits = false;
            if (packet.arrived) continue;
            packet.at = now;
            ++packet.times;
            return go(packet.datagram, now);
        }
        if (waiting.empty()) return std::nullopt;
        auto packet = std::move(waiting.front());
        waiting.pop_front();
        waiting_bytes -= packet.datagram.size();
        const auto put = [&](std::size_t at, std::uint64_t value) {
            packet.datagram[at] = static_cast<std::byte>(value >> 8U);
            packet.datagram[at + 1] = static_cast<std::byte>(value);
        };
        if (packet.protects > 0) {
            put(2, next_redundant++);
            put(12, next_number - packet.protects);
            return go(packet.datagram, now);
        }
        put(2, next_number);
        packet.datagram[13] = static_cast<std::byte>(std::min(std::ceil(round_trip * 250), 255.0));
        if (packet.last) {
            units.push_back({static_cast<std::uint16_t>(next_number), packet.time});
            if (units.size() > most_units) units.pop_front();
            if (packet.starts_over) repair_sent = now;
        }
        while (!sent.empty() && now - sent.front().at > memory) {
            sent.pop_front();
            ++first_number;
        }
        ++next_number;
        ++count.packets;
        sent.push_back({packet.datagram, now});
        return go(packet.datagram, now);
    }

    Datagram go(const rtp::Bytes& datagram, Time now) {
        const Seconds takes(8.0 * static_cast<double>(datagram.size()) / (pace * rate));
        paced = std::max(paced, now - burst) + std::chrono::duration_cast<Time::duration>(takes);
        return datagram;
    }

    void read(const rtp::Report& report, Time now) {
        if (report.source != source) return;
        const auto clock = seconds(now);
        if (report_time) {
            const auto passed = static_cast<std::int32_t>(report.time - *report_time) / 65536.0;
            receiver_clock += passed;
            if (std::abs(passed - (clock - reported)) > other_clock) {  // the receiver started again
                arrivals.clear();
                shortest.clear();
                last_transit.reset();
            }
        }
        report_time = report.time;
        reported = clock;
        const auto from = rtp::extend(next_number, report.first);
        for (std::size_t index = 0; index < report.ages.size(); ++index) {
            const auto number = from + index;
            if (!report.ages[index] || number < first_number || number >= next_number) continue;
            auto& packet = sent[number - first_number];
            if (std::exchange(packet.arrived, true)) continue;
            if (*report.ages[index] == rtp::Report::restored) {
                if (packet.times == 1 && !packet.waits) lost(clock);
                continue;
            }
            const auto age = *report.ages[index] / 1024.0;
            arrivals.push_back({clock, receiver_clock - age, packet.datagram.size(), {}});
            if (packet.times > 1) continue;  // which of them arrived is not known
            losses.emplace_back(clock, 1);
            loss -= loss_average * loss;
            lost_run = 0;
            const auto transit = receiver_clock - age - seconds(packet.at);
            arrivals.back().transit = transit;
            last_transit = transit;
            if (shortest.empty() || clock - shortest.back().first >= 1) shortest.emplace_back(clock, transit);
            shortest.back().second = std::min(shortest.back().second, transit);
            const auto trip = std::max(clock - seconds(packet.at) - age, 0.0005);
            round_trip = round_trip == 0 ? trip : 0.9 * round_trip + 0.1 * trip;
        }
        count.round_trip = std::chrono::microseconds(static_cast<std::int64_t>(round_trip * 1e6));
        if (last_transit) find_lost(clock);
        follow_link(clock);
    }

    // A packet is lost if another took so long that this one would have been there too when the report was written.
    void find_lost(double clock) {
        for (auto number = std::max(first_number, useless); number < next_number; ++number) {
            auto& packet = sent[number - first_number];
            if (packet.arrived || packet.waits || seconds(packet.at) + *last_transit + late > receiver_clock) continue;
            if (packet.times == 1) lost(clock);
            packet.waits = true;
            again.push_back(number);
        }
    }

    void lost(double clock) {
        ++count.packets_lost;
        losses.emplace_back(clock, -1);
        if (++lost_run <= longest_run) loss += loss_average * (1 - loss);
    }

    // What the link carries, from the last packets that waited in its queue.
    [[nodiscard]] std::optional<double> through_queue(double usual) const {
        double bytes = 0, last = 0, first = 0;
        for (auto arrival = arrivals.rbegin(); arrival != arrivals.rend(); ++arrival) {
            if (!arrival->transit) continue;
            if (*arrival->transit - usual < short_queue || (last != 0 && last - arrival->at > rate_window)) break;
            if (last == 0) last = arrival->at;
            first = arrival->at;
            bytes += static_cast<double>(arrival->bytes);
        }
        if (last - first < 0.03) return std::nullopt;
        return 8 * bytes / (last - first) * (1 + redundant_share);
    }

    void follow_link(double clock) {
        while (!arrivals.empty() && clock - arrivals.front().reported > 1) arrivals.pop_front();
        while (!losses.empty() && clock - losses.front().first > loss_window) losses.pop_front();
        while (!shortest.empty() && clock - shortest.front().first > usual_window) shortest.pop_front();
        if (shortest.empty() || clock < hold_until) return;
        double usual = shortest.front().second, now = INFINITY, bytes = 0;
        for (const auto& [at, transit] : shortest) usual = std::min(usual, transit);
        const auto recent = std::max(queue_window, step), counted = std::min(std::max(rate_window, 2 * step), 1.0);
        for (const auto& arrival : arrivals) {
            if (clock - arrival.reported <= counted) bytes += static_cast<double>(arrival.bytes);
            if (arrival.transit && clock - arrival.reported <= recent) now = std::min(now, *arrival.transit);
        }
        const auto received = 8 * bytes / counted * (1 + redundant_share);
        const auto lost = std::count_if(losses.begin(), losses.end(), [](const auto& packet) { return packet.second < 0; });
        const auto share = losses.empty() ? 0.0 : static_cast<double>(lost) / static_cast<double>(losses.size());
        const auto since = std::min(clock - rate_changed, 0.2);
        const auto before = rate;
        if (now != INFINITY && now - usual > long_queue) {
            carried = through_queue(usual).value_or(received);
            rate = std::min(rate, carried * std::max(link_share - (now - usual), least_share));
        } else if (share > much_lost) {
            rate *= 1 - share / 2;
        } else if (now - usual < short_queue && rate < 2 * received) {
            rate *= 1 + (rate < link_share * carried ? fast_growth : growth) * since;
        }
        rate_changed = clock;
        limit();
        if (rate >= before) return;
        hold_until = clock + round_trip + recent;  // until this shows
        losses.clear();
    }
};

Sender::Sender(const SenderOptions& options) : impl_(std::make_unique<Impl>(options)) {}
Sender::~Sender() = default;
Sender::Sender(Sender&&) noexcept = default;
Sender& Sender::operator=(Sender&&) noexcept = default;

Result<bool> Sender::steer(Runtime& encoder) {
    auto& self = *impl_;
    std::optional<Impl::Repair> repair;
    std::optional<double> rate;
    bool room = true;
    {
        const std::scoped_lock lock(self.mutex);
        repair = std::exchange(self.wanted, std::nullopt);
        const auto target = self.rate * media_share / (1 + self.redundant_share);
        if (std::abs(target - self.encoder_rate) > 0.02 * self.encoder_rate) rate = self.encoder_rate = target;
        room = 8.0 * static_cast<double>(self.waiting_bytes) < most_waiting * pace * self.rate;
    }
    // Not under the lock: the encoder can be busy.
    if (rate) {
        if (auto set = encoder.set_bit_rate(static_cast<std::uint64_t>(*rate)); !set) return set.error();
    }
    if (repair) {
        bool back = false;
        if (repair->from) {
            auto recovered = encoder.recover(*repair->from);
            if (!recovered) return recovered.error();
            back = recovered.value();
        } else if (auto requested = encoder.request_keyframe(); !requested) {
            return requested.error();
        }
        const std::scoped_lock lock(self.mutex);
        if (!back && self.repairing) self.repairing->from.reset();  // it will be a keyframe
    }
    return room;
}

void Sender::send(const Packet& unit) {
    const std::scoped_lock lock(impl_->mutex);
    impl_->send(unit);
}

void Sender::receive(std::span<const std::byte> datagram, Time now) {
    const auto feedback = rtp::read_feedback(datagram);
    const std::scoped_lock lock(impl_->mutex);
    if (feedback.report) impl_->read(*feedback.report, now);
    if (feedback.request) impl_->ask(*feedback.request, now);
}

std::optional<Datagram> Sender::next(Time now) {
    const std::scoped_lock lock(impl_->mutex);
    return impl_->next(now);
}

std::optional<Time> Sender::due() const {
    const std::scoped_lock lock(impl_->mutex);
    if (impl_->waiting.empty() && impl_->again.empty()) return std::nullopt;
    return impl_->paced;
}

Datagram Sender::goodbye() const {
    const std::scoped_lock lock(impl_->mutex);
    return rtp::write_goodbye(impl_->source);
}

SenderStatistics Sender::statistics() const {
    const std::scoped_lock lock(impl_->mutex);
    return impl_->count;
}

}  // namespace nvcr::live
