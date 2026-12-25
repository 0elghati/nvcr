#pragma once

#include "nvcr/bitstream/access_unit.hpp"
#include "nvcr/common/error.hpp"
#include "nvcr/runtime/frame.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <utility>

// Under exact numerics a decoder that lost a unit still has the encoder's state from before it, bit for bit. An encoder
// that keeps its earlier states can go back to that one and predict from it, which costs far less than a keyframe. For
// that, a sequence's predicted units say which number they have, counted from the intra unit's 0, and which one they
// build on. A decoder of everything that was sent, such as a recording, meets units that go back too, and so keeps as
// many states as the encoder did.

namespace nvcr::codec {

// The states from before a direction's last units, the newest first.
template <class State>
class EarlierStates final {
public:
    void keep(std::size_t most) noexcept { most_ = most; }
    void clear() noexcept { states_.clear(); }
    // The state that a unit replaces.
    void add(State state) {
        if (most_ == 0) return;
        states_.push_front(std::move(state));
        if (states_.size() > most_) states_.pop_back();
    }
    // Makes the state from before the last `units` units the current one.
    [[nodiscard]] Result<void> restore(std::size_t units, State& current) {
        if (units == 0 || units > states_.size()) {
            return Error(ErrorCode::missing_reference, "that earlier state was not kept", "codec");
        }
        current = std::move(states_[units - 1]);
        states_.erase(states_.begin(), states_.begin() + static_cast<std::ptrdiff_t>(units));
        return {};
    }

private:
    std::size_t most_{0};
    std::deque<State> states_;
};

// The units whose states an encoder has: the last one, and `kept` before it. With 0, units have no numbers.
class SentUnits final {
public:
    explicit SentUnits(std::size_t kept) : kept_(kept) {}

    void reset() noexcept {
        units_.clear();
        last_ = 0;
    }
    // After an intra unit.
    void intra(Timestamp time) {
        reset();
        if (kept_ > 0) units_.push_front({0, time});
    }
    // After a predicted unit was coded: numbers it.
    void predicted(AccessUnit& unit, Timestamp time) {
        if (units_.empty()) return;
        unit.decode_order_index = ++last_;
        unit.dependencies = {units_.front().number};
        units_.push_front({last_, time});
        if (units_.size() > kept_ + 1) units_.pop_back();
    }
    // Forgets the units after the one with the picture of this time, the last that a receiver decoded, and returns how
    // many those were. Nothing if the encoder no longer has that state.
    [[nodiscard]] std::optional<std::size_t> go_back(Timestamp time) {
        const auto found = std::find_if(units_.begin(), units_.end(), [&](const Unit& unit) { return unit.time <= time; });
        if (found == units_.end() || last_ + 1 - found->number > AccessUnitIO::maximum_compact_distance) return std::nullopt;
        const auto units = static_cast<std::size_t>(found - units_.begin());
        units_.erase(units_.begin(), found);
        return units;
    }

private:
    struct Unit final {
        std::uint64_t number;
        Timestamp time;  // of its first picture
    };
    std::size_t kept_;
    std::uint64_t last_{0};
    std::deque<Unit> units_;  // the newest first
};

// The units whose states a decoder has, likewise. Their numbers are modulo 65536: more units than that would have to be
// lost, with nobody noticing, before a number could stand for another unit.
class DecodedUnits final {
public:
    explicit DecodedUnits(std::size_t kept) : kept_(kept) {}

    void reset() noexcept { numbers_.clear(); }
    // After an intra unit.
    void intra() { numbers_.assign(1, 0); }
    // Before a compact unit: how many units back the state is that it builds on. A unit without a number does not say
    // and builds on the last one.
    [[nodiscard]] Result<std::size_t> go_back(const AccessUnit& unit) {
        if (unit.dependencies.empty()) return std::size_t{0};
        const auto found = std::find(numbers_.begin(), numbers_.end(), unit.dependencies.front());
        if (found == numbers_.end()) {
            return Error(ErrorCode::missing_reference, "the unit builds on one that was not decoded", "codec");
        }
        const auto units = static_cast<std::size_t>(found - numbers_.begin());
        numbers_.erase(numbers_.begin(), found);
        return units;
    }
    // After a predicted unit: a compact one, or a full one, which has no number of this kind.
    void predicted(const AccessUnit& unit, bool compact) {
        if (!compact || unit.dependencies.empty()) return reset();
        numbers_.push_front(unit.decode_order_index);
        if (numbers_.size() > kept_ + 1) numbers_.pop_back();
    }

private:
    std::size_t kept_;
    std::deque<std::uint64_t> numbers_;  // the newest first
};

}  // namespace nvcr::codec
