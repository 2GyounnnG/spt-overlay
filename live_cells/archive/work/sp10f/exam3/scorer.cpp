#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {
constexpr unsigned bins = 100;
constexpr uint8_t reset = 255;

struct State {
    double p, d, off, on;
};

struct Model {
    const double* bound;
    const double* free;
    const double* free_d;
    double off, carry;
    State stationary;

    State observe(State state, unsigned index, double weight, double* totals) const {
        const double contrast = free[index] - bound[index];
        const double marginal = bound[index] + state.p * contrast;
        const double inv = 1 / marginal;
        const double conditional = state.p * free[index] * inv;
        const double posterior_d = free[index] * bound[index] * inv * inv;
        const double derivative_d = state.p * (1 - state.p) * bound[index] * free_d[index] * inv * inv;
        totals[0] += weight * std::log(marginal);
        totals[1] += weight * (state.d * contrast + state.p * free_d[index]) * inv;
        totals[2] += weight * state.off * contrast * inv;
        totals[3] += weight * state.on * contrast * inv;
        return {off + carry * conditional,
                carry * (posterior_d * state.d + derivative_d),
                1 - conditional + carry * posterior_d * state.off,
                -conditional + carry * posterior_d * state.on};
    }
};
}

// Retain all longer paths in order. Count identical one- and two-step paths.
extern "C" std::size_t pack(const uint8_t* raw, std::size_t size, uint8_t* longer,
                           int64_t* one, int64_t* two) {
    std::size_t written = 0;
    for (std::size_t start = 0; start < size;) {
        std::size_t stop = start + 1;
        while (stop < size && raw[stop] != reset) ++stop;
        const std::size_t length = stop - start - 1;
        if (length == 1) {
            ++one[raw[start+1]];
        } else if (length == 2) {
            ++two[raw[start+1] * bins + raw[start+2]];
        } else {
            std::copy(raw + start, raw + stop, longer + written);
            written += stop - start;
        }
        start = stop;
    }
    return written;
}

extern "C" void score_short(const int64_t* one, const int64_t* two,
                            const double* bound, const double* free, const double* free_d,
                            double off, double on, double weight, double* totals) {
    const double sum = off + on;
    const Model model{bound, free, free_d, off, 1-sum, {off/sum, 0, on/(sum*sum), -off/(sum*sum)}};
    for (unsigned i = 0; i < bins; ++i) {
        int64_t first_count = one[i];
        for (unsigned j = 0; j < bins; ++j) first_count += two[i * bins + j];
        if (!first_count) continue;
        const State posterior = model.observe(model.stationary, i, weight * first_count, totals);
        for (unsigned j = 0; j < bins; ++j) {
            const int64_t count = two[i * bins + j];
            if (count) model.observe(posterior, j, weight * count, totals);
        }
    }
}
