#include "nvcr/live.hpp"

#include "redundancy.hpp"
#include "rtp.hpp"

#include <algorithm>
#include <cstdint>
#include <map>
#include <mutex>
#include <set>
#include <utility>

namespace nvcr::live {
namespace {

using namespace std::chrono_literals;

constexpr auto report_period = 50ms;
constexpr auto urgent_report_period = 20ms;  // while a packet is missing
constexpr auto reordering = 7ms;             // before a missing packet is reported; the sender waits a little less for it
constexpr auto silence = 2s;                 // after which a receiver stops reporting
constexpr std::size_t most_pieces = 16384;   // 20 MB of packets, against a sender that never ends a unit
constexpr std::uint64_t before_start = 64;   // packets that the first one can have overtaken
constexpr std::size_t most_groups = 64;      // with redundant packets, that wait for more
constexpr auto resending = 30ms;             // that a packet sent again takes longer than the round trip,
constexpr auto least_patience = 100ms;       // which over a short one is enough to send it several times
constexpr std::uint64_t longest_step = 900'000;  // between units, in 1/90000 s; anything else is another clock
constexpr double much_missing = 3;           // units' worth of packets, for which a repair takes fewer bits than they do

}  // namespace

struct Receiver::Impl final {
    struct Piece final {
        std::vector<std::byte> bytes;
        std::uint64_t time;  // in 1/90000 s
        bool first, last, keyframe, repair;
        [[nodiscard]] bool starts_over() const { return keyframe || repair; }
    };
    struct Group final {  // of packets that redundant ones protect
        std::size_t packets;
        std::uint64_t time;
        std::map<std::size_t, std::vector<std::byte>> redundant;
    };

    explicit Impl(const ReceiverOptions& chosen) : options(chosen) {}

    ReceiverOptions options;
    mutable std::mutex mutex;
    ReceiverStatistics count;

    std::optional<std::uint32_t> source;  // the stream, once there is one
    std::map<std::uint64_t, Piece> pieces;  // of units not handed out yet
    std::map<std::uint64_t, Group> groups;  // by the number of the first packet
    std::optional<Time> last_redundant;
    std::uint64_t begin{};    // the first packet of the next unit; while broken, only the least it can be
    std::uint64_t highest{};  // the last that arrived
    std::uint64_t time{};     // of the last unit handed out,
    std::uint64_t step{};     // and what is usual between two
    double unit_packets{};    // that a predicted unit usually has
    bool broken{true};  // only a unit that starts over helps
    bool ended{false};  // the sender said so
    std::optional<std::uint64_t> decoding;  // the last packet of the unit that the decoder has,
    std::optional<std::uint64_t> last_decoded;  // and of the last that it took
    std::optional<std::uint64_t> gap;  // the packet that holds up the next unit, although later ones are there,
    Time gap_since;                    // and since when
    std::chrono::milliseconds round_trip{};  // 0: not known yet

    std::map<std::uint64_t, Time> arrivals;  // of the packets still to report
    std::set<std::uint64_t> restored;        // those of them that never came
    std::uint64_t reported{}, reported_before{};  // the packet after the last in each of the last two reports
    std::uint64_t arrived_since{};  // the lowest number since the last report
    Time last_arrival, report_at, ask_at;
    Time clock_start;

    void start(std::uint32_t from, std::uint64_t number, std::uint32_t at, Time now) {
        source = from;
        pieces.clear();
        groups.clear();
        last_redundant.reset();
        arrivals.clear();
        restored.clear();
        begin = number - before_start;
        highest = reported = reported_before = arrived_since = number;
        time = at;
        step = 0;
        unit_packets = 0;
        broken = true;
        ended = false;
        decoding.reset();
        last_decoded.reset();
        gap.reset();
        clock_start = report_at = ask_at = now;
    }

    // Computes the packets that a group misses, once enough of it is there.
    void restore_group(std::map<std::uint64_t, Group>::iterator at, Time now) {
        const auto first = at->first;
        const auto& group = at->second;
        if (first + group.packets <= begin) return static_cast<void>(groups.erase(at));
        const auto from = pieces.lower_bound(first), to = pieces.lower_bound(first + group.packets);
        const auto there = static_cast<std::size_t>(std::distance(from, to));
        if (there == group.packets) return static_cast<void>(groups.erase(at));
        if (there + group.redundant.size() < group.packets) return;
        std::vector<std::optional<std::vector<std::byte>>> blocks(group.packets);
        for (auto piece = from; piece != to; ++piece) {
            rtp::Media media;
            media.first = piece->second.first;
            media.last = piece->second.last;
            media.keyframe = piece->second.keyframe;
            media.repair = piece->second.repair;
            media.payload = piece->second.bytes;
            blocks[piece->first - first] = rtp::block(media);
        }
        if (restore(blocks, group.redundant)) {
            for (std::size_t index = 0; index < blocks.size(); ++index) {
                const auto media = rtp::read_block(*blocks[index]);
                if (!media || pieces.contains(first + index)) continue;
                pieces.emplace(first + index, Piece{{media->payload.begin(), media->payload.end()}, group.time, media->first,
                                                    media->last, media->keyframe, media->repair});
                if (arrivals.emplace(first + index, now).second) restored.insert(first + index);
                arrived_since = std::min(arrived_since, first + index);
                highest = std::max(highest, first + index);
            }
        }
        groups.erase(at);
    }

    // Waits for a unit that starts over, and says so.
    void give_up(Time now) {
        if (!broken) ++count.interruptions;
        broken = true;
        gap.reset();
        ask_at = now;
    }

    [[nodiscard]] Time::duration patience() const {
        if (round_trip == 0ms) return options.patience;
        return std::min(options.patience, std::max(round_trip * 5 / 4 + resending, least_patience));
    }

    // Drops what there is of the unit at `begin`.
    void drop_unit() {
        auto piece = pieces.lower_bound(begin);
        while (piece != pieces.end() && (piece->first == begin || !piece->second.first)) piece = pieces.erase(piece);
        begin = piece == pieces.end() ? highest + 1 : piece->first;
    }

    // Whether the unit at `begin` is complete. `end` is the packet after its last, or else the first that is missing.
    [[nodiscard]] bool complete(std::uint64_t& end) const {
        end = begin;
        for (auto piece = pieces.find(begin); piece != pieces.end() && piece->first == end; ++piece) {
            ++end;
            if (piece->second.last) return true;
        }
        return false;
    }

    [[nodiscard]] bool wait_for(std::uint64_t number, Time now) {
        if (highest <= number) {  // nothing later has arrived: it can still be on its way
            gap.reset();
            return true;
        }
        const auto missing = highest + 1 - begin - pieces.size();
        if (!broken && unit_packets > 0 && static_cast<double>(missing) > much_missing * unit_packets) return false;
        if (gap != number) {
            gap = number;
            gap_since = now;
            // Redundant packets come after the others of a unit, which take half the time until the next one.
            const bool can_be_restored = last_redundant && now - *last_redundant < 1s;
            const auto redundant_to_come = can_be_restored ? std::chrono::milliseconds(step / 180) : 0ms;
            report_at = std::min(report_at, now + reordering + redundant_to_come);
        }
        return now - gap_since < patience();
    }

    std::optional<Packet> unit(Time now) {
        while (!decoding && !pieces.empty()) {
            if (broken) {
                pieces.erase(pieces.begin(), std::find_if(pieces.begin(), pieces.end(),
                                                          [](const auto& piece) { return piece.second.starts_over(); }));
                if (pieces.empty()) break;
                begin = pieces.begin()->first;
                if (!pieces.begin()->second.first) {  // its start is still missing
                    if (wait_for(begin - 1, now)) break;
                    drop_unit();
                    give_up(now);
                    continue;
                }
            } else if (static_cast<std::int64_t>(pieces.rbegin()->second.time - pieces.begin()->second.time) >
                       std::max<std::int64_t>(90 * options.most_behind.count(), static_cast<std::int64_t>(3 * step))) {
                give_up(now);  // the decoder does not keep up
                continue;
            }
            std::uint64_t end{};
            if (complete(end)) return take(end);
            if (wait_for(end, now)) break;
            drop_unit();
            give_up(now);
        }
        return std::nullopt;
    }

    Packet take(std::uint64_t end) {
        const auto first = pieces.find(begin), after = pieces.lower_bound(end);
        const auto since = first->second.time - time;
        if (last_decoded && since > 0 && since < longest_step) {
            step = step == 0 ? since : std::min(step + step / 8, since);
        }
        const auto packets = static_cast<double>(end - begin);
        if (!first->second.starts_over()) {
            unit_packets = unit_packets == 0 ? packets : 0.9 * unit_packets + 0.1 * packets;
        }
        time = first->second.time;
        const auto type = first->second.keyframe ? FrameType::intra : FrameType::predicted;
        std::vector<std::byte> bytes;
        for (auto piece = first; piece != after; ++piece) {
            bytes.insert(bytes.end(), piece->second.bytes.begin(), piece->second.bytes.end());
        }
        pieces.erase(pieces.begin(), after);
        decoding = end - 1;
        begin = end;
        gap.reset();
        return Packet(std::move(bytes), Timestamp(static_cast<std::int64_t>((time * 100 + 4) / 9)), type);
    }

    void receive(const rtp::Redundant& packet, Time now) {
        if (source != packet.source || packet.packets == 0 || packet.packets > most_protected ||
            packet.row >= most_redundant) {
            return;
        }
        last_redundant = last_arrival = now;
        const auto first = rtp::extend(highest, packet.first);
        if (first + packet.packets <= begin) return;  // nobody needs it any more
        const auto [group, made] = groups.try_emplace(first, Group{packet.packets, rtp::extend(time, packet.time), {}});
        if (group->second.packets != packet.packets) return;
        group->second.redundant.emplace(packet.row, std::vector<std::byte>(packet.bytes.begin(), packet.bytes.end()));
        restore_group(group, now);
        if (groups.size() > most_groups) groups.erase(groups.begin());
    }

    [[nodiscard]] bool asks() const {
        return broken && !decoding &&
            std::none_of(pieces.begin(), pieces.end(), [](const auto& piece) { return piece.second.starts_over(); });
    }

    std::optional<Datagram> next(Time now) {
        if (!source) return std::nullopt;
        if (now - last_arrival > silence) {
            report_at = ask_at = Time::max();
            return std::nullopt;
        }
        const bool request = asks() && now >= ask_at;
        if (now < report_at && !request) return std::nullopt;
        rtp::Feedback feedback;
        feedback.report = report(now);
        if (request) {
            feedback.request = rtp::Request{*source, last_decoded ? std::optional(static_cast<std::uint16_t>(*last_decoded))
                                                                  : std::nullopt};
            ask_at = now + std::max<Time::duration>(patience(), report_period);
        }
        report_at = now + (gap ? urgent_report_period : report_period);
        return rtp::write(feedback);
    }

    // Every packet is in two reports, in case one is lost, and one that holds up a unit in all of them.
    rtp::Report report(Time now) {
        auto from = std::min(reported_before, arrived_since);
        if (gap) from = std::min(from, *gap);
        from = std::max(from, highest + 1 - std::min<std::uint64_t>(highest + 1, rtp::Report::most_packets));
        rtp::Report result{*source, static_cast<std::uint16_t>(from), {}, clock(now)};
        for (auto number = from; number <= highest; ++number) {
            const auto arrival = arrivals.find(number);
            if (arrival == arrivals.end()) {
                result.ages.push_back(std::nullopt);
                continue;
            }
            if (restored.contains(number)) {
                result.ages.push_back(rtp::Report::restored);
                continue;
            }
            const auto age = std::chrono::duration<double>(now - arrival->second).count() * 1024;
            result.ages.push_back(static_cast<std::uint16_t>(std::clamp(age, 0.0, double{rtp::Report::oldest})));
        }
        arrivals.erase(arrivals.begin(), arrivals.lower_bound(from));
        restored.erase(restored.begin(), restored.lower_bound(from));
        reported_before = std::exchange(reported, highest + 1);
        arrived_since = highest + 1;
        return result;
    }

    [[nodiscard]] std::uint32_t clock(Time now) const {
        return static_cast<std::uint32_t>(
            static_cast<std::uint64_t>(std::chrono::duration<double>(now - clock_start).count() * 65536));
    }
};

Receiver::Receiver(const ReceiverOptions& options) : impl_(std::make_unique<Impl>(options)) {}
Receiver::~Receiver() = default;
Receiver::Receiver(Receiver&&) noexcept = default;
Receiver& Receiver::operator=(Receiver&&) noexcept = default;

void Receiver::receive(std::span<const std::byte> datagram, Time now) {
    const auto media = rtp::read_media(datagram);
    auto& self = *impl_;
    const std::scoped_lock lock(self.mutex);
    if (!media) {
        if (const auto leaving = rtp::read_goodbye(datagram)) self.ended = self.ended || self.source == leaving;
        else if (const auto redundant = rtp::read_redundant(datagram)) self.receive(*redundant, now);
        return;
    }
    // A sender that starts again has another source.
    if (self.source != media->source) self.start(media->source, std::uint64_t{1} << 32U | media->number, media->time, now);
    const auto number = rtp::extend(self.highest, media->number);
    self.last_arrival = now;
    if (self.report_at == Time::max()) self.report_at = self.ask_at = now;  // after a silence
    if (!self.arrivals.emplace(number, now).second) return;
    ++self.count.packets;
    self.highest = std::max(self.highest, number);
    self.round_trip = std::chrono::milliseconds(4 * media->round_trip);
    self.arrived_since = std::min(self.arrived_since, number);
    if (number < self.begin) return;  // of a unit that the decoder has, or that was given up
    self.pieces.emplace(number, Impl::Piece{{media->payload.begin(), media->payload.end()},
                                            rtp::extend(self.time, media->time), media->first, media->last,
                                            media->keyframe, media->repair});
    if (self.pieces.size() > most_pieces) {
        self.pieces.clear();
        self.give_up(now);
    }
    if (const auto after = self.groups.upper_bound(number); after != self.groups.begin()) {
        self.restore_group(std::prev(after), now);
    }
}

std::optional<Packet> Receiver::unit(Time now) {
    const std::scoped_lock lock(impl_->mutex);
    return impl_->unit(now);
}

void Receiver::decoded(bool taken, Time now) {
    auto& self = *impl_;
    const std::scoped_lock lock(self.mutex);
    if (!self.decoding) return;
    if (taken) {
        self.last_decoded = self.decoding;
        self.broken = false;
        ++self.count.units;
    } else {
        ++self.count.units_failed;
        self.give_up(now);
    }
    self.decoding.reset();
}

std::optional<Datagram> Receiver::next(Time now) {
    const std::scoped_lock lock(impl_->mutex);
    return impl_->next(now);
}

std::optional<Time> Receiver::due() const {
    const auto& self = *impl_;
    const std::scoped_lock lock(self.mutex);
    if (!self.source) return std::nullopt;
    auto at = self.report_at;
    if (self.asks()) at = std::min(at, self.ask_at);
    if (self.gap) at = std::min(at, self.gap_since + self.patience());
    return at;
}

bool Receiver::ended() const {
    const std::scoped_lock lock(impl_->mutex);
    return impl_->ended && !impl_->decoding;
}

ReceiverStatistics Receiver::statistics() const {
    const std::scoped_lock lock(impl_->mutex);
    return impl_->count;
}

}  // namespace nvcr::live
