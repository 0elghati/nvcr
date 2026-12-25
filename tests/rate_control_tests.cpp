// Rate control against a simulated codec: sizes that follow the QP, with a costly first predicted frame, a scene that
// becomes three times harder, and a link that loses two thirds of its rate.

#include "rate_control.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {

int failures = 0;
void check(bool condition, const std::string& what) {
    if (condition) return;
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
}

constexpr int fps = 30;
struct Run {
    std::vector<double> bits;  // of every frame's unit, 0 while a group fills
    std::vector<std::uint32_t> qps;
    double rate(int from, int to) const {
        double sum = 0;
        for (int frame = from; frame < to; ++frame) sum += bits[static_cast<std::size_t>(frame)];
        return sum * fps / (to - from);
    }
};

Run run(int group, double rate, double later_rate, double harder, std::int64_t tick = 1'000'000 / fps) {
    nvcr::runtime::RateControl control(rate);
    Run result;
    for (int frame = 0; frame < 300; ++frame) {
        if (frame == 200) control.set_rate(later_rate);
        const bool keyframe = frame == 0;
        const auto qp = control.qp(nvcr::Timestamp(frame * tick), 1280.0 * 720.0, keyframe);
        result.qps.push_back(qp);
        double bits = 0;
        if (keyframe) {
            bits = 25'000 * std::exp(0.040 * qp);
        } else if (frame % group == 0) {
            bits = 1'500 * group * std::exp(0.052 * qp) * (group == 1 && frame == 1 ? 4 : 1) * (frame >= 100 ? harder : 1) *
                (1 + 0.3 * std::sin(frame));
        }
        if (bits > 0) control.coded(static_cast<std::size_t>(bits / 8), keyframe);
        result.bits.push_back(bits);
    }
    return result;
}

}  // namespace

int main() {
    for (const int group : {1, 8}) {
        const auto name = " with units of " + std::to_string(group) + " frames";
        const auto near = [](double value, double goal) { return std::abs(value / goal - 1) < 0.1; };
        const auto steady = run(group, 500e3, 500e3, 1);
        check(near(steady.rate(0, 296), 500e3), "the whole keeps to the rate" + name);
        check(steady.bits[0] < 1.5 * 0.5 * 500e3, "a keyframe takes a limited share" + name);
        check(*std::min_element(steady.qps.begin() + 1, steady.qps.end()) >= 5, "one costly unit does not ruin quality" + name);
        check(near(run(group, 500e3, 500e3, 3).rate(140, 196), 500e3), "a harder scene is followed within a second" + name);
        check(near(run(group, 900e3, 300e3, 1).rate(240, 296), 300e3), "so is a slower link" + name);
    }
    const auto easy = run(1, 1e9, 1e9, 1);
    check(easy.qps.back() == 63 && easy.qps[0] == 63, "a rate out of reach gives the best quality");
    check(run(1, 500e3, 500e3, 1, 0).qps.back() == run(1, 500e3, 500e3, 1).qps.back(), "a stopped clock counts as 30 fps");
    nvcr::runtime::RateControl early(1e6);
    early.coded(1000, false);
    check(early.qp(nvcr::Timestamp(0), 1e6, false) <= 63, "a unit from before the first frame does no harm");
    if (failures == 0) std::cout << "rate control tests passed\n";
    return failures == 0 ? 0 : 1;
}
