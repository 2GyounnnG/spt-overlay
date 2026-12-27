#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

// Scaled forward recursion. Each edge bin indexes a 2x2 density or mass table.
extern "C" double forward(const uint32_t* offsets, const uint32_t* flags,
                          const uint32_t* bins, uint32_t tracks,
                          const double* kernel, const double* starts, const double* ends) {
    double likelihood = 0, roundoff = 0;
    for (uint32_t t = 0; t < tracks; ++t) {
        const double* start = starts + 2*(flags[t] & 1);
        const double* end = ends + (flags[t] & 2);
        double left = start[0], right = start[1], track_likelihood = 0;
        for (uint32_t k = offsets[t]; k < offsets[t+1]; ++k) {
            const double* edge = kernel + 4*bins[k];
            const double next_left = left*edge[0] + right*edge[2];
            const double next_right = left*edge[1] + right*edge[3];
            const double sum = next_left+next_right;
            track_likelihood += std::log(sum);
            left = next_left/sum;
            right = next_right/sum;
        }
        track_likelihood += std::log(left*end[0]+right*end[1]);
        const double contribution = track_likelihood-roundoff;
        const double next_likelihood = likelihood+contribution;
        roundoff = (next_likelihood-likelihood)-contribution;
        likelihood = next_likelihood;
    }
    return likelihood;
}

// Probability-space port of sp2p's two-pass EM, with scaling at each step.
static int fit_baseline(const uint32_t* offsets, const double* squared, uint32_t tracks,
                        double* variance, double* transition, double variance_floor,
                        int max_iterations, bool fix_free) {
    uint32_t longest = 0;
    for (uint32_t t = 0; t < tracks; ++t)
        longest = std::max(longest, offsets[t+1]-offsets[t]);
    std::vector<double> alpha(2*longest), scales(longest);
    std::vector<double> emission(2*offsets[tracks]);
    for (int iteration = 0; iteration < max_iterations; ++iteration) {
        const std::array previous{transition[0], transition[1], transition[2], transition[3]};
        for (uint32_t k = 0; k < offsets[tracks]; ++k) {
            for (int i = 0; i < 2; ++i)
                emission[2*k+i] = std::exp(-squared[k]/(2*variance[i]))/(2*variance[i]);
        }
        double updated[4]{}, weighted[2]{}, mass[2]{};
        for (int pass = 0; pass < 2; ++pass) {
            for (uint32_t t = 0; t < tracks; ++t) {
                const uint32_t begin = offsets[t], length = offsets[t+1]-begin;
                if (!length) continue;
                double left = .5, right = .5;
                for (uint32_t k = 0; k < length; ++k) {
                    const double* edge = &emission[2*(begin+k)];
                    const double next_left = edge[0]*(k ? left*transition[0]+right*transition[2] : left);
                    const double next_right = edge[1]*(k ? left*transition[1]+right*transition[3] : right);
                    scales[k] = next_left+next_right;
                    left = alpha[2*k] = next_left/scales[k];
                    right = alpha[2*k+1] = next_right/scales[k];
                }
                double beta[2]{1, 1};
                for (uint32_t step = length; step-- > 0;) {
                    if (pass == 1) {
                        for (int i = 0; i < 2; ++i) {
                            const double posterior = alpha[2*step+i]*beta[i];
                            weighted[i] += posterior*squared[begin+step]/2;
                            mass[i] += posterior;
                        }
                    }
                    if (step == 0) break;
                    const double* edge = &emission[2*(begin+step)];
                    const double next[2]{edge[0]*beta[0]/scales[step], edge[1]*beta[1]/scales[step]};
                    for (int i = 0; i < 2; ++i) {
                        beta[i] = transition[2*i]*next[0] + transition[2*i+1]*next[1];
                        if (pass == 0) {
                            for (int j = 0; j < 2; ++j)
                                updated[2*i+j] += alpha[2*(step-1)+i]*transition[2*i+j]*next[j];
                        }
                    }
                }
            }
            if (pass == 0) {
                for (int i = 0; i < 2; ++i) {
                    const double total = updated[2*i]+updated[2*i+1];
                    if (!(total > 0)) return -1;
                    for (int j = 0; j < 2; ++j) transition[2*i+j] = updated[2*i+j]/total;
                }
            }
        }
        double change = 0;
        for (int i = 0; i < 2; ++i) {
            if (fix_free && i == 1) continue;
            const double next = std::max(weighted[i]/mass[i], variance_floor);
            change = std::max(change, std::abs(next/variance[i]-1));
            variance[i] = next;
        }
        for (int i = 0; i < 4; ++i)
            change = std::max(change, std::abs(transition[i]-previous[i]));
        if (change < 1e-7) return iteration+1;
    }
    return max_iterations+1;
}

extern "C" int baseline(const uint32_t* offsets, const double* squared, uint32_t tracks,
                         double* variance, double* transition, double variance_floor,
                         int max_iterations) {
    return fit_baseline(offsets, squared, tracks, variance, transition, variance_floor, max_iterations, false);
}

extern "C" int baseline_fixed_free(const uint32_t* offsets, const double* squared, uint32_t tracks,
                                   double* variance, double* transition, double variance_floor,
                                   int max_iterations) {
    return fit_baseline(offsets, squared, tracks, variance, transition, variance_floor, max_iterations, true);
}

// The same radial emission and initial state prior used by baseline().
extern "C" double radial_nll(const uint32_t* offsets, const double* squared,
                             uint32_t tracks, const double* variance, const double* transition) {
    double nll = 0;
    for (uint32_t t = 0; t < tracks; ++t) {
        double left = .5, right = .5;
        for (uint32_t k = offsets[t]; k < offsets[t+1]; ++k) {
            const double a = (k == offsets[t] ? left : left*transition[0]+right*transition[2])
                *std::exp(-squared[k]/(2*variance[0]))/(2*variance[0]);
            const double b = (k == offsets[t] ? right : left*transition[1]+right*transition[3])
                *std::exp(-squared[k]/(2*variance[1]))/(2*variance[1]);
            const double sum = a+b;
            left = a/sum;
            right = b/sum;
            nll -= std::log(sum);
        }
    }
    return nll;
}
