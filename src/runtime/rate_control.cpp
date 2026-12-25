#include "rate_control.hpp"

#include <algorithm>
#include <cmath>

namespace nvcr::runtime {
namespace {

// Measured at 720p and 1080p: ln(size) per QP step, and bits per pixel at QP 0.
constexpr double keyframe_slope = 0.042;
constexpr double predicted_slope = 0.057;
constexpr double usual_keyframe = 0.02;
constexpr double usual_predicted = 0.0017;

constexpr double recovery = 1.0;         // seconds in which most of a surplus or deficit is made up for
constexpr double most_saved = 0.25;      // seconds of the rate that easy pictures can leave to later ones
constexpr double keyframe_share = 0.5;   // seconds of the rate that a keyframe may take
constexpr double least_share = 0.1;      // of its own time that a unit gets however large the deficit
constexpr double memory = 0.25;          // seconds of video over which the cost is averaged, as a logarithm because
                                         // single units, like the first after a keyframe, can cost several times more

double qp_for(double bits, double cost, double slope) { return std::log(bits / cost) / slope; }

}  // namespace

std::uint32_t RateControl::qp(Timestamp time, double pixels, bool keyframe) {
    if (last_time_) {
        const double step = std::chrono::duration<double>(time - *last_time_).count();
        if (step >= 0.001 && step <= 1.0) step_ = step;  // otherwise the clock jumped, or does not count microseconds
    }
    last_time_ = time;
    open_ += step_;
    budget_ = std::min(budget_ + rate_ * step_, rate_ * (open_ + most_saved));

    const double share = rate_ * open_;
    const double bits = std::max(share + (budget_ - share) * std::min(1.0, open_ / recovery), share * least_share);
    if (predicted_cost_ == 0) predicted_cost_ = usual_predicted * pixels / step_;
    double chosen = qp_for(bits / open_, predicted_cost_, predicted_slope);
    if (keyframe) {
        chosen = std::min(chosen, qp_for(rate_ * keyframe_share, keyframe_cost_.value_or(usual_keyframe * pixels),
                                         keyframe_slope));
    }
    qp_ = static_cast<std::uint32_t>(std::lround(std::clamp(chosen, 0.0, 63.0)));
    return qp_;
}

void RateControl::coded(std::size_t bytes, bool keyframe) {
    if (!last_time_) return;  // a unit from before there was a rate
    const double bits = 8.0 * static_cast<double>(bytes);
    budget_ -= bits;
    if (keyframe) {
        keyframe_cost_ = bits * std::exp(-keyframe_slope * qp_);
    } else {
        const double time = std::max(open_, step_);
        const double cost = bits / time * std::exp(-predicted_slope * qp_);
        const double weight = std::min(1.0, time / memory);
        predicted_cost_ *= std::pow(cost / predicted_cost_, weight);
    }
    open_ = 0;
}

}  // namespace nvcr::runtime
