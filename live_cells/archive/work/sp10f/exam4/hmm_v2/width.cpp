#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {
constexpr unsigned bins = 100;

struct State {
    double p, d, off, on, sigma;
};

struct Model {
    const double *bound, *free, *free_d, *bound_sigma, *free_sigma;
    double off, carry;
    State stationary;

    State observe(State state, unsigned index, double weight, double* totals) const {
        const double b = bound[index], f = free[index], d = free_d[index];
        const double b_sigma = bound_sigma[index], f_sigma = free_sigma[index];
        const double contrast = f - b;
        const double marginal = b + state.p * contrast;
        const double inv = 1 / marginal;
        const double posterior = state.p * f * inv;
        const double posterior_p = f * b * inv * inv;
        const double derivative_factor = state.p * (1 - state.p) * inv * inv;
        totals[0] += weight * std::log(marginal);
        totals[1] += weight * (state.d * contrast + state.p * d) * inv;
        totals[2] += weight * state.off * contrast * inv;
        totals[3] += weight * state.on * contrast * inv;
        totals[4] += weight * (state.sigma * contrast + b_sigma
                               + state.p * (f_sigma - b_sigma)) * inv;
        return {off + carry * posterior,
                carry * (posterior_p * state.d + derivative_factor * b * d),
                1 - posterior + carry * posterior_p * state.off,
                -posterior + carry * posterior_p * state.on,
                carry * (posterior_p * state.sigma + derivative_factor * (b * f_sigma - f * b_sigma))};
    }
};

Model model(const double* b, const double* f, const double* fd, const double* bs,
            const double* fs, double off, double on) {
    const double sum = off + on;
    return {b, f, fd, bs, fs, off, 1 - sum, {off / sum, 0, on / (sum * sum), -off / (sum * sum), 0}};
}
}

extern "C" void forward_width(const uint8_t* raw, std::size_t size, const double* bound,
                               const double* free, const double* free_d, const double* bound_sigma,
                               const double* free_sigma, double off, double on, double* totals) {
    const Model hmm = model(bound, free, free_d, bound_sigma, free_sigma, off, on);
    State state = hmm.stationary;
    for (std::size_t i = 0; i < size; ++i) {
        state = raw[i] == 255 ? hmm.stationary : hmm.observe(state, raw[i], 1., totals);
    }
}

extern "C" void score_short_width(const int64_t* one, const int64_t* two, const double* bound,
                                   const double* free, const double* free_d, const double* bound_sigma,
                                   const double* free_sigma, double off, double on, double* totals) {
    const Model hmm = model(bound, free, free_d, bound_sigma, free_sigma, off, on);
    for (unsigned i = 0; i < bins; ++i) {
        int64_t first = one[i];
        for (unsigned j = 0; j < bins; ++j) first += two[i * bins + j];
        if (!first) continue;
        const State posterior = hmm.observe(hmm.stationary, i, first, totals);
        for (unsigned j = 0; j < bins; ++j) {
            const int64_t count = two[i * bins + j];
            if (count) hmm.observe(posterior, j, count, totals);
        }
    }
}
