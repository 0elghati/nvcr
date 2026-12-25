#pragma once

#include "nvcr/runtime/frame.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>

namespace nvcr::runtime {

// Chooses QPs so that an encoder keeps to a bit rate.
//
// A step of the QP changes the size of a unit by about the same factor for every codec here and whatever the picture,
// so what one unit cost tells what the next one will cost at another QP. What is over or under the rate is made up for
// within about a second. A keyframe gets a limited share, so that it does not hold up the link for long.
class RateControl final {
public:
    explicit RateControl(double bits_per_second) : rate_(bits_per_second) {}
    // Keeps what is known about the pictures.
    void set_rate(double bits_per_second) noexcept { rate_ = bits_per_second; }

    // Before each frame: the QP of the unit that it completes. Times are in microseconds.
    [[nodiscard]] std::uint32_t qp(Timestamp time, double pixels, bool keyframe);
    // After each unit, in order.
    void coded(std::size_t bytes, bool keyframe);

private:
    double rate_;
    double budget_{0};  // bits for the time since the last unit, and what the units before left over
    double open_{0};    // seconds of video since the last unit
    double step_{1.0 / 30};  // between frames
    std::optional<Timestamp> last_time_;
    // Bits at QP 0 of a keyframe, once there was one, and of a second of predicted frames.
    std::optional<double> keyframe_cost_;
    double predicted_cost_{0};
    std::uint32_t qp_{0};
};

}  // namespace nvcr::runtime
