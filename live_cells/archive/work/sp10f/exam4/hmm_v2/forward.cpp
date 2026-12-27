#include <cmath>
#include <cstddef>
#include <cstdint>

// p is the probability of the free state immediately before a step is observed.
// Each sequence starts with 255, which resets the state to the stationary law.
extern "C" void forward(const uint8_t* bins, size_t size, const double* bound,
                        const double* free, const double* free_derivative,
                        double off, double on, double* result) {
    const double rate_sum = off + on;
    const double stationary = off / rate_sum;
    const double stationary_off = on / (rate_sum * rate_sum);
    const double stationary_on = -off / (rate_sum * rate_sum);
    const double carry = 1 - rate_sum;
    double score = 0, score_d = 0, score_off = 0, score_on = 0;
    double p = stationary, p_d = 0, p_off = stationary_off, p_on = stationary_on;
    for (size_t i = 0; i < size; ++i) {
        unsigned x = bins[i];
        if (x == 255) {
            p = stationary;
            p_d = 0;
            p_off = stationary_off;
            p_on = stationary_on;
            continue;
        }
        const double contrast = free[x] - bound[x];
        const double marginal = bound[x] + p * contrast;
        const double inv = 1 / marginal;
        const double conditional = p * free[x] * inv;
        const double dd_marginal = p_d * contrast + p * free_derivative[x];
        const double dp_update = free[x] * bound[x] * inv * inv;
        const double dd_update = p * (1 - p) * bound[x] * free_derivative[x] * inv * inv;
        score += std::log(marginal);
        score_d += dd_marginal * inv;
        score_off += p_off * contrast * inv;
        score_on += p_on * contrast * inv;
        p_d = carry * (dp_update * p_d + dd_update);
        p_off = 1 - conditional + carry * dp_update * p_off;
        p_on = -conditional + carry * dp_update * p_on;
        p = off + carry * conditional;
    }
    result[0] += score;
    result[1] += score_d;
    result[2] += score_off;
    result[3] += score_on;
}
