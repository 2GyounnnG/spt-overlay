#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <iostream>
#include <limits>
#include <numeric>
#include <numbers>
#include <random>
#include <string>
#include <vector>
#include <unistd.h>

struct Random {
    using result_type = uint32_t;
    uint64_t state;
    double spare = 0;
    bool has_spare = false;
    static constexpr uint32_t min() { return 0; }
    static constexpr uint32_t max() { return UINT32_MAX; }
    uint32_t operator()() {
        const uint64_t previous = state;
        state = previous * UINT64_C(6364136223846793005) + UINT64_C(1442695040888963407);
        return std::rotr(uint32_t(((previous >> 18) ^ previous) >> 27), int(previous >> 59));
    }
    double uniform() { return ((*this)() + 0.5) * 0x1p-32; }
    double normal() {
        if (has_spare) {
            has_spare = false;
            return spare;
        }
        double x, y, r2;
        do {
            x = 2 * uniform() - 1;
            y = 2 * uniform() - 1;
            r2 = x*x + y*y;
        } while (r2 >= 1 || r2 == 0);
        const double factor = std::sqrt(-2 * std::log(r2) / r2);
        spare = y * factor;
        has_spare = true;
        return x * factor;
    }
};

struct Parameters {
    double dt, pulse, db, df, noise, bound, koff, rho, gate, height, depth, bleach;
    int frames, blocks;
    uint64_t seed;
    double blink = 0;
    double tail = 0, recover = 1, tail4 = 0, tail9 = 0;
    double target_depth = .7, dark_bleach = 1;
    double region_side = 0;
    int landscape = 0;
    bool image_pulse = false;
    double patch_offset = 0;
    int optical_scenario = 0, burn = 0;
    double decay_to = 1, burst_share = 0, burst_sigma = .75;
};

struct Particle {
    double x, y, z, next_switch, pending = 0;
    uint64_t id;
    int state;  // 0 is bound, 1 is free.
    int previous = -1;
    int dark = 0;
};

struct Viterbi {
    std::array<double, 2> score{};
    std::array<int64_t, 2> switches{};
    int length = 0;
    int64_t best() const { return switches[score[1] > score[0]]; }
};

struct Detection {
    double x, y;
    uint64_t id;
    int state, previous, assigned_from = -1;
    Viterbi hmm;
    std::array<double, 10> exposure{};
};

struct Position {
    double x, y;
};

using Histograms = std::array<std::array<std::array<int64_t, 100>, 4>, 3>;

double periodic_delta(double x, double length);

class JumpCounter {
    struct History {
        std::array<Position, 4> positions;
        int length = 0;
    };
    const double side, gate2;
    std::array<std::vector<History>, 3> history, next;

public:
    JumpCounter(double side, double gate) : side(side), gate2(gate*gate) {}

    void record(const std::vector<Detection>& previous, const std::vector<Detection>& current,
                Histograms* hist) {
        for (int method = 0; method < 3; ++method) {
            auto& before = history[method];
            auto& after = next[method];
            after.resize(current.size());
            for (size_t j = 0; j < current.size(); ++j) {
                const auto& spot = current[j];
                const int i = method == 2 ? spot.assigned_from : spot.previous;
                auto& track = after[j];
                track.positions[0] = {spot.x, spot.y};
                track.length = 1;
                if (i < 0 || before.empty()) continue;
                const auto& origin = previous[i];
                const double dx = periodic_delta(spot.x-origin.x, side);
                const double dy = periodic_delta(spot.y-origin.y, side);
                if (method == 1 && dx*dx + dy*dy > gate2) continue;
                const auto& old = before[i];
                for (int lag = 1; hist && lag <= old.length; ++lag) {
                    const auto& point = old.positions[lag-1];
                    const double x = periodic_delta(spot.x-point.x, side);
                    const double y = periodic_delta(spot.y-point.y, side);
                    const double distance = std::sqrt(x*x + y*y);
                    if (distance <= 1.25)
                        ++(*hist)[method][lag-1][std::min(99, int(distance*80))];
                }
                track.length = std::min(4, old.length + 1);
                for (int k = 1; k < track.length; ++k) track.positions[k] = old.positions[k-1];
            }
            before.swap(after);
        }
    }
};

using StateCounts = std::array<int64_t, 4>;  // BB, BF, FB, FF

struct Counts {
    int64_t localizations = 0, continuations = 0, bound_continuations = 0;
    int64_t ends = 0, starts = 0, bound_ends = 0, bound_starts = 0;
    int64_t true_switches = 0, false_swap = 0, false_end = 0, same_swap = 0, same_end = 0;
    int64_t end_start = 0, end_cont = 0, cont_start = 0, links = 0;
    int64_t ideal_switches = 0, true_switches_recovered = 0, hmm_switches = 0;
    int64_t detected_bound = 0, gate_rejected_true = 0, ambiguous_components = 0;
    int64_t n_frames = 0;
    StateCounts truth{}, gate_loss{}, replacement{}, kept{}, assigned{};
    StateCounts swap{}, ends_to_starts{}, ends_to_continuations{}, continuations_to_starts{};
};

double wrap(double x, double length) {
    if (x >= 0 && x < length) return x;
    return x - length * std::floor(x / length);
}

double periodic_delta(double x, double length) {
    if (x > length / 2) x -= length;
    if (x < -length / 2) x += length;
    return x;
}

double reflect(double z, double height) {
    if (z >= 0 && z <= height) return z;
    const double folded = wrap(z, 2 * height);
    return std::min(folded, 2 * height - folded);
}

struct Motion {
    double integral = 0, covariance = 0, variance = 0;

    void add(double diffusion, double begin, double end, double frame_end, double pulse) {
        const double exposure_begin = frame_end - pulse;
        const double before = std::clamp(exposure_begin - begin, 0.0, end - begin);
        const double during = end - begin - before;
        integral += diffusion * (end - begin);
        covariance += diffusion * before;
        variance += diffusion * before;
        if (during > 0) {
            const double low = (frame_end - end) / pulse;
            const double high = low + during / pulse;
            covariance += diffusion * during * (low + high) / 2;
            variance += diffusion * during * (low*low + low*high + high*high) / 3;
        }
    }
};

struct Edge {
    int target;
    double squared_distance;
};

// Rectangular Hungarian algorithm. One dummy column per source makes
// unmatched sources feasible. The component-wide penalty ranks cardinality first.
std::vector<int> hungarian(const std::vector<std::vector<double>>& cost) {
    const int n = int(cost.size()), m = int(cost.front().size());
    std::vector<double> u(n+1), v(m+1);
    std::vector<int> column_owner(m+1), predecessor(m+1);
    for (int i = 1; i <= n; ++i) {
        column_owner[0] = i;
        int j = 0;
        std::vector<double> slack(m+1, std::numeric_limits<double>::infinity());
        std::vector<bool> used(m+1);
        do {
            used[j] = true;
            const int source = column_owner[j];
            double step = std::numeric_limits<double>::infinity();
            int next = 0;
            for (int k = 1; k <= m; ++k) {
                if (used[k]) continue;
                double reduced = cost[source-1][k-1] - u[source] - v[k];
                if (reduced < slack[k]) {
                    slack[k] = reduced;
                    predecessor[k] = j;
                }
                if (slack[k] < step) {
                    step = slack[k];
                    next = k;
                }
            }
            for (int k = 0; k <= m; ++k) {
                if (used[k]) {
                    u[column_owner[k]] += step;
                    v[k] -= step;
                } else {
                    slack[k] -= step;
                }
            }
            j = next;
        } while (column_owner[j] != 0);
        do {
            int parent = predecessor[j];
            column_owner[j] = column_owner[parent];
            j = parent;
        } while (j != 0);
    }
    std::vector<int> result(n, -1);
    for (int j = 1; j <= m; ++j)
        if (column_owner[j]) result[column_owner[j]-1] = j-1;
    return result;
}

class Matcher {
    const double side, gate, gate2;
    const int bins;
    const double scale;
    const bool periodic;
    std::vector<int> heads, stamps, next;
    std::vector<std::vector<Edge>> forward;
    std::vector<std::vector<int>> backward;
    std::vector<int> seen_left, seen_right, left, right, result;
    std::vector<double> distances;
    int generation = 0;

    int cell(int x, int y) const {
        if (x < 0) x += bins;
        if (x >= bins) x -= bins;
        if (y < 0) y += bins;
        if (y >= bins) y -= bins;
        return y * bins + x;
    }

public:
    Matcher(double side, double gate, bool periodic = true) : side(side), gate(gate), gate2(gate*gate),
        bins(std::max(3, int(side/gate))), scale(bins/side), periodic(periodic),
        heads(bins*bins), stamps(bins*bins) {}

    const std::vector<int>& match(const std::vector<Detection>& previous,
                                  const std::vector<Detection>& current, Counts& count,
                                  bool laptrack = false) {
        ++generation;
        float minimum = std::numeric_limits<float>::infinity(), maximum = 0;
        next.resize(current.size());
        forward.resize(std::max(forward.size(), previous.size()));
        backward.resize(std::max(backward.size(), current.size()));
        for (int j = 0; j < int(current.size()); ++j) {
            backward[j].clear();
            const int c = cell(int(current[j].x * scale), int(current[j].y * scale));
            next[j] = stamps[c] == generation ? heads[c] : -1;
            stamps[c] = generation;
            heads[c] = j;
        }
        for (int i = 0; i < int(previous.size()); ++i) {
            forward[i].clear();
            const auto& a = previous[i];
            const int xmin = int(std::floor((a.x - gate) * scale));
            const int ymin = int(std::floor((a.y - gate) * scale));
            const int xmax = int((a.x + gate) * scale);
            const int ymax = int((a.y + gate) * scale);
            for (int y = ymin; y <= ymax; ++y) {
                for (int x = xmin; x <= xmax; ++x) {
                    if (!periodic && (x < 0 || x >= bins || y < 0 || y >= bins)) continue;
                    int c = cell(x, y);
                    if (stamps[c] != generation) continue;
                    for (int j = heads[c]; j >= 0; j = next[j]) {
                        const double dx = current[j].x - a.x;
                        const double dy = current[j].y - a.y;
                        const double rx = periodic ? periodic_delta(dx, side) : dx;
                        const double ry = periodic ? periodic_delta(dy, side) : dy;
                        const double r2 = rx*rx + ry*ry;
                         if (laptrack ? r2 < gate2 : r2 <= gate2) {
                             forward[i].push_back({j, r2});
                             backward[j].push_back(i);
                             if (laptrack) {
                                 minimum = std::min(minimum, float(r2));
                                 maximum = std::max(maximum, float(r2));
                             }
                        }
                    }
                }
            }
        }
        seen_left.assign(previous.size(), -1);
        seen_right.assign(current.size(), -1);
        result.assign(previous.size(), -1);
        distances.resize(previous.size());
        for (int i = 0; i < int(previous.size()); ++i) {
            if (seen_left[i] >= 0 || forward[i].empty()) continue;
            const Edge first = forward[i].front();
            if (forward[i].size() == 1 && backward[first.target].size() == 1) {
                result[i] = first.target;
                distances[i] = first.squared_distance;
                continue;
            }
            ++count.ambiguous_components;
            left.assign(1, i);
            right.clear();
            seen_left[i] = 0;
            for (size_t k = 0; k < left.size(); ++k) {
                for (const Edge& edge : forward[left[k]]) {
                    const int j = edge.target;
                    if (seen_right[j] >= 0) continue;
                    seen_right[j] = int(right.size());
                    right.push_back(j);
                    for (int other : backward[j]) {
                        if (seen_left[other] >= 0) continue;
                        seen_left[other] = int(left.size());
                        left.push_back(other);
                    }
                }
            }
             // LapTrack's reverse dummy edge contributes the frame minimum.
             // Any real matching admits the reversed matching in the dummy block.
             constexpr float epsilon = 1e-6f;
             const double penalty = laptrack
                 ? 2 * double(float(maximum > 0 ? maximum * 1.05 : epsilon) + epsilon)
                     - double(minimum + epsilon)
                 : (left.size() + 1) * gate2;
             std::vector cost(left.size(), std::vector<double>(left.size() + right.size(), penalty));
             for (size_t k = 0; k < left.size(); ++k) {
                 std::fill_n(cost[k].begin(), right.size(), 2 * penalty);
                 for (const Edge& edge : forward[left[k]])
                     cost[k][seen_right[edge.target]] = laptrack
                         ? float(edge.squared_distance) + epsilon : edge.squared_distance;
            }
            const auto solution = hungarian(cost);
            for (size_t k = 0; k < left.size(); ++k) {
                const int j = solution[k];
                if (j < int(right.size())) {
                    result[left[k]] = right[j];
                    distances[left[k]] = cost[k][j];
                }
            }
        }
        return result;
    }

    double squared_distance(int source) const { return distances[source]; }
};

class Simulator {
    const Parameters p;
    const double side, mean_particles, bleach_survival;
    const std::array<double, 2> diffusion, inverse_rates;
    std::array<double, 2> log_stationary, log_emission_norm, inverse_jump_mean;
    std::array<std::array<double, 2>, 2> log_transition;
    Random rng;
    Random blink_rng;
    Random landscape_rng;
    Random optics_rng;
    std::poisson_distribution<int> births;
    std::vector<Particle> particles;
    std::vector<Detection> previous, current;
    std::vector<int> true_target;
    Matcher matcher;
    uint64_t next_id = 0;

    static double visible_fraction(const Parameters& p) {
        const double s = 1-p.bleach;
        const double dark_survival = 1-p.bleach*p.dark_bleach;
        auto dark_mass = [&](int duration) {
            return dark_survival == 1 ? duration
                : (1-std::pow(dark_survival,duration))/(1-dark_survival);
        };
        const double geo = 1+dark_survival/(1-dark_survival*(1-p.recover));
        const double weighted = p.blink + p.tail*geo
            + p.tail4*dark_mass(4) + p.tail9*dark_mass(9);
        return 1/(1+s*weighted);
    }

    double holding_time(int state) { return -std::log(rng.uniform()) * inverse_rates[state]; }

    double cluster_phase = 0;

    bool dense_patch(double x, double y) const {
        constexpr std::array<Position, 4> centers{{{-.29,-.22}, {.19,-.26}, {-.13,.23}, {.32,.16}}};
        for (const auto& center : centers) {
            if (std::abs(x - side/2 - p.region_side*center.x) < .875
                && std::abs(y - side/2 - p.region_side*center.y) < .875)
                return true;
        }
        return false;
    }

    Particle new_particle(double t) {
        const double state_draw = rng.uniform();
        double x = side * rng.uniform(), y = side * rng.uniform();
        if (p.landscape) {
            while (!dense_patch(x, y) && landscape_rng.uniform() > 1./3) {
                x = side * rng.uniform();
                y = side * rng.uniform();
            }
        }
        if (p.burst_share > 0 && landscape_rng.uniform() < p.burst_share) {
            // Birth bursts drift between frames. Nearby births in one burst
            // sample the same patch, rather than a fixed spatial landscape.
            const double epoch = std::floor(t/.25);
            const double phase = cluster_phase+epoch*2.399963229728653;
            x = wrap(side/2+p.region_side*.27*std::cos(phase)+p.burst_sigma*landscape_rng.normal(), side);
            y = wrap(side/2+p.region_side*.27*std::sin(phase)+p.burst_sigma*landscape_rng.normal(), side);
        }
        const double bound = p.image_pulse ? local_bound(x, y) : p.bound;
        const int state = state_draw >= bound;
        const double z = p.height*rng.uniform();
        const double wait = p.image_pulse ? -std::log(rng.uniform())*(1-p.bound)/p.koff
                                         : holding_time(state);
        return {x, y, z, t + wait, 0, next_id++, state, -1};
    }

    double local_bound(double x, double y) const {
        if (!p.landscape) return p.bound;
        const double area = 4*1.75*1.75;
        const double dense_weight = 3*area/(side*side+2*area);
        return p.bound + p.patch_offset*(double(dense_patch(x,y))-dense_weight);
    }

    void propagate_optics(Particle& particle, double begin, double end) {
        const double rate = p.koff/(1-p.bound);
        double x = particle.x, y = particle.y;
        auto diffuse = [&](double duration) {
            if (duration <= 0) return;
            const double sd = std::sqrt(2*duration*diffusion[particle.state]);
            x += sd*optics_rng.normal();
            y += sd*optics_rng.normal();
            particle.z = reflect(particle.z + sd*optics_rng.normal(), p.height);
        };
        auto advance = [&](double first, double last) {
            if (last <= first) return;
            // Uniformization: redraw the state at events of the unchanged
            // total switching rate, using the position at each event.
            double t = first;
            while (particle.next_switch < last) {
                const double next = std::max(t, particle.next_switch);
                diffuse(next-t);
                t = next;
                particle.state = optics_rng.uniform() >= local_bound(wrap(x, side), wrap(y, side));
                particle.next_switch = t-std::log(optics_rng.uniform())/rate;
            }
            diffuse(last-t);
        };
        const double pulse_start = std::max(begin, end-p.pulse);
        double t = begin;
        Detection detection{};
        detection.id = particle.id;
        for (int j = 0; j < 5; ++j) {
            const double sample = pulse_start+(j+.5)*(end-pulse_start)/5;
            advance(t, sample);
            t = sample;
            detection.exposure[2*j] = x;
            detection.exposure[2*j+1] = y;
        }
        advance(t, end);
        particle.x = wrap(x, side);
        particle.y = wrap(y, side);
        const double sx = particle.x-x;
        const double sy = particle.y-y;
        for (int j = 0; j < 5; ++j) {
            detection.exposure[2*j] += sx;
            detection.exposure[2*j+1] += sy;
            detection.x += detection.exposure[2*j]/5;
            detection.y += detection.exposure[2*j+1]/5;
        }
        detection.state = particle.state;
        if (!particle.dark && std::abs(particle.z-p.height/2) < p.depth/2) current.push_back(detection);
    }

    Motion motion_until(Particle& particle, double start, double end, double pulse) {
        Motion motion;
        if (particle.next_switch >= end) {
            motion.integral = diffusion[particle.state] * (end - start);
            motion.covariance = motion.integral - diffusion[particle.state] * pulse / 2;
            motion.variance = motion.integral - diffusion[particle.state] * pulse * (2.0/3);
            return motion;
        }
        double begin = start;
        while (particle.next_switch < end) {
            motion.add(diffusion[particle.state], begin, particle.next_switch, end, pulse);
            begin = particle.next_switch;
            particle.state = 1 - particle.state;
            particle.next_switch = begin + holding_time(particle.state);
        }
        motion.add(diffusion[particle.state], begin, end, end, pulse);
        return motion;
    }

    void observe(Particle& particle, const Motion& motion) {
        const double end_variance = 2 * (particle.pending + motion.integral);
        const double observation_variance = 2 * (particle.pending + motion.variance) + p.noise*p.noise;
        const double end_sd = std::sqrt(end_variance);
        const double projection = end_sd > 0
            ? 2 * (particle.pending + motion.covariance) / end_sd : 0;
        const double residual_sd = std::sqrt(std::max(0.0, observation_variance - projection*projection));
        const double nx = rng.normal(), ny = rng.normal();
        const double noise_x = rng.normal(), noise_y = rng.normal();
        const double next_x = wrap(particle.x + end_sd*nx, side);
        const double next_y = wrap(particle.y + end_sd*ny, side);
        const bool accepted = !p.landscape || !dense_patch(particle.x, particle.y)
            || dense_patch(next_x, next_y) || landscape_rng.uniform() < 1./3;
        const double x = wrap(particle.x + (accepted ? projection*nx + residual_sd*noise_x
                                                     : p.noise*noise_x), side);
        const double y = wrap(particle.y + (accepted ? projection*ny + residual_sd*noise_y
                                                     : p.noise*noise_y), side);
        if (accepted) {
            particle.x = next_x;
            particle.y = next_y;
        }
        particle.pending = 0;
        current.push_back({x, y, particle.id, particle.state, particle.previous, -1, {}});
        particle.previous = int(current.size()) - 1;
    }

    void propagate_batch(double start, double end, size_t existing,
                         const std::vector<double>& activation_times) {
        constexpr size_t batch_size = 128;
        std::array<Motion, batch_size> moments;
        std::array<double, batch_size> x, variance, gaussian;
        for (size_t offset = 0; offset < particles.size(); offset += batch_size) {
            const size_t size = std::min(batch_size, particles.size() - offset);
            for (size_t k = 0; k < size; ++k) {
                const size_t i = offset + k;
                auto& particle = particles[i];
                const double begin = i < existing ? start : activation_times[i-existing];
                moments[k] = motion_until(particle, begin, end, std::min(end-begin, p.pulse));
                variance[k] = 2 * moments[k].integral;
                x[k] = particle.z;
            }
            for (size_t k = 0; k < size; ++k) gaussian[k] = rng.normal();
            for (size_t k = 0; k < size; ++k) x[k] += std::sqrt(variance[k]) * gaussian[k];
            for (size_t k = 0; k < size; ++k) {
                auto& particle = particles[offset+k];
                particle.z = reflect(x[k], p.height);
                 if (!particle.dark && std::abs(particle.z - p.height/2) < p.depth/2) {
                    observe(particle, moments[k]);
                } else {
                    particle.pending += moments[k].integral;
                    particle.previous = -1;
                }
            }
        }
    }

    Viterbi extend(const Viterbi& past, double r2) const {
        Viterbi next;
        next.length = past.length + 1;
        for (int state = 0; state < 2; ++state) {
            const double emission = log_emission_norm[state] - r2 * inverse_jump_mean[state];
            if (!past.length) {
                next.score[state] = log_stationary[state] + emission;
                continue;
            }
            const double a = past.score[0] + log_transition[0][state];
            const double b = past.score[1] + log_transition[1][state];
            const int from = b > a;
            next.score[state] = std::max(a,b) + emission;
            next.switches[state] = past.switches[from] + (from != state);
        }
        const double normalization = std::max(next.score[0], next.score[1]);
        for (double& value : next.score) value -= normalization;
        return next;
    }

public:
    explicit Simulator(Parameters p, double side, double detections) : p(p), side(side),
         mean_particles(detections*p.height/p.depth/visible_fraction(p)),
         bleach_survival(1-p.bleach),
        diffusion{p.db,p.df}, inverse_rates{1/p.koff,(1-p.bound)/(p.bound*p.koff)},
         rng{p.seed}, blink_rng{p.seed ^ UINT64_C(0xe87244da2b1c7ed1)},
         landscape_rng{p.seed ^ UINT64_C(0x11e2d914ea5954d9)},
         optics_rng{p.seed ^ UINT64_C(0xe15b29b40003a31d)},
         births(detections*p.height/p.depth*p.bleach *
             (1+p.dark_bleach*(1/visible_fraction(p)-1))), matcher(side,p.gate) {
        const std::array weights{p.bound, 1-p.bound};
        const double mixing = -std::expm1(-p.koff * p.dt / (1-p.bound));
        for (int i = 0; i < 2; ++i) {
            log_stationary[i] = std::log(weights[i]);
            const double jump_mean = 4 * (diffusion[i] * (p.dt-p.pulse/3) + p.noise*p.noise);
            inverse_jump_mean[i] = 1/jump_mean;
            log_emission_norm[i] = -std::log(jump_mean);
            for (int j = 0; j < 2; ++j)
                log_transition[i][j] = std::log((i == j ? 1-mixing : 0) + mixing*weights[j]);
        }
        const int initial = std::poisson_distribution<int>(mean_particles*bleach_survival)(rng);
        particles.reserve(int(2 * mean_particles));
        previous.reserve(int(2 * detections));
        current.reserve(int(2 * detections));
        for (int i = 0; i < initial; ++i) particles.push_back(new_particle(0));
    }

    void frame(int frame_index, Counts* count, JumpCounter* jump_counter = nullptr,
               Histograms* hist = nullptr) {
        const double start = (frame_index - 1) * p.dt;
        const double end = frame_index * p.dt;
        current.clear();
        const size_t existing = particles.size();
        int arrivals = births(rng);
        if (p.decay_to < 1 && frame_index > p.burn) {
            const double progress = double(frame_index-p.burn-1)/(p.frames-1);
            int retained = 0;
            const double keep = p.optical_scenario == 3 ? 1-2*progress/3 : 1-(1-p.decay_to)*progress;
            for (int i = 0; i < arrivals; ++i) retained += landscape_rng.uniform() < keep;
            arrivals = retained;
        }
        std::vector<double> activation_times;
        activation_times.reserve(arrivals);
        for (int i = 0; i < arrivals; ++i) {
            const double t = start + rng.uniform() * p.dt;
            activation_times.push_back(t);
            particles.push_back(new_particle(t));
        }
        if (p.image_pulse) {
            for (size_t i = 0; i < particles.size(); ++i)
                propagate_optics(particles[i], i < existing ? start : activation_times[i-existing], end);
        } else {
            propagate_batch(start, end, existing, activation_times);
        }
        size_t remaining = 0;
        for (Particle particle : particles) {
            if (rng.uniform() < (particle.dark ? 1-p.bleach*p.dark_bleach : bleach_survival)) {
                if (particle.dark > 0) {
                    --particle.dark;
                } else if (p.blink+p.tail+p.tail4+p.tail9 > 0) {
                    const double choice = blink_rng.uniform();
                    if (choice < p.blink) particle.dark = 1;
                    else if (choice < p.blink+p.tail) {
                        particle.dark = 2;
                        if (p.recover < 1)
                            particle.dark += int(std::log(blink_rng.uniform())/std::log1p(-p.recover));
                    } else if (choice < p.blink+p.tail+p.tail4) particle.dark = 4;
                    else if (choice < p.blink+p.tail+p.tail4+p.tail9) particle.dark = 9;
                }
                 particles[remaining++] = particle;
             }
        }
        particles.resize(remaining);

        if (count) {
            ++count->n_frames;
            count->localizations += previous.size();
            true_target.assign(previous.size(), -1);
            for (int j = 0; j < int(current.size()); ++j) {
                const int i = current[j].previous;
                if (i < 0) {
                    ++count->starts;
                    count->bound_starts += current[j].state == 0;
                } else {
                    true_target[i] = j;
                }
            }
            const auto& assigned = matcher.match(previous, current, *count);
            for (int i = 0; i < int(previous.size()); ++i) {
                const auto& source = previous[i];
                const bool end = true_target[i] < 0;
                const int j = assigned[i];
                count->detected_bound += source.state == 0;
                if (end) {
                    ++count->ends;
                    count->bound_ends += source.state == 0;
                } else {
                    const auto& truth = current[true_target[i]];
                    const double dx = periodic_delta(truth.x - source.x, side);
                    const double dy = periodic_delta(truth.y - source.y, side);
                    const bool outside = dx*dx + dy*dy > p.gate*p.gate;
                    const int category = 2*source.state + truth.state;
                    count->gate_rejected_true += outside;
                    ++count->truth[category];
                    count->gate_loss[category] += outside;
                    count->replacement[category] += !outside && j != true_target[i];
                    ++count->continuations;
                    count->bound_continuations += source.state == 0;
                    count->true_switches += source.state != truth.state;
                }
                if (j < 0) {
                    count->hmm_switches += source.hmm.best();
                    continue;
                }
                auto& target = current[j];
                target.assigned_from = i;
                target.hmm = extend(source.hmm, matcher.squared_distance(i));
                const bool changed = source.state != target.state;
                const int category = 2*source.state + target.state;
                ++count->links;
                ++count->assigned[category];
                count->ideal_switches += changed;
                if (target.id == source.id) {
                    ++count->kept[category];
                    count->true_switches_recovered += changed;
                    continue;
                }
                const bool start = target.previous < 0;
                if (end || start) {
                    count->ends_to_starts[category] += end && start;
                    count->ends_to_continuations[category] += end && !start;
                    count->continuations_to_starts[category] += !end && start;
                    count->false_end += changed;
                    count->same_end += !changed;
                    if (changed) {
                        count->end_start += end && start;
                        count->end_cont += end && !start;
                        count->cont_start += !end && start;
                    }
                } else {
                    ++count->swap[category];
                    count->false_swap += changed;
                    count->same_swap += !changed;
                }
            }
        }
        if (jump_counter) jump_counter->record(previous, current, hist);
        previous.swap(current);
    }

     void finish(Counts& count) const {
         for (const auto& spot : previous) count.hmm_switches += spot.hmm.best();
     }

     const std::vector<Detection>& detections() const { return previous; }
};

#ifdef SP3T_LIBRARY
struct Movie {
    std::vector<uint64_t> identity;
    std::vector<int32_t> frame_offsets{0};
    std::vector<uint8_t> state;
    std::vector<double> xy;
    std::vector<double> pulse;
};

Movie* build_movie(const double* input, int frames, int burn, uint64_t seed,
                  double region_side, int landscape, bool image = false,
                  double patch_offset = 0, int optical_scenario = 0,
                  double decay_to = 1, double burst_share = 0, double burst_sigma = .75) {
    const double side = input[7], density = input[8];
    Parameters p{input[0],input[1],input[2],input[3],input[4],input[5],input[6],
                 density,1,input[15],input[16],input[9],frames,2,seed,input[10],
                  input[11],input[12],input[13],input[14],input[16],input[17],region_side,landscape};
    p.image_pulse = image;
    p.patch_offset = patch_offset;
    p.optical_scenario = optical_scenario;
    p.burn = burn;
    p.decay_to = optical_scenario == 3 ? 1./3 : decay_to;
    p.burst_share = optical_scenario == 7 ? .25 : burst_share;
    p.burst_sigma = burst_sigma;
    Movie* output = new Movie;
    Simulator simulation(p, side, side*side*density);
    for (int f = 1; f <= burn + frames; ++f) {
        simulation.frame(f, nullptr);
        if (f <= burn) continue;
        for (const Detection& spot : simulation.detections()) {
            output->xy.push_back(spot.x);
            output->xy.push_back(spot.y);
            output->identity.push_back(spot.id);
            output->state.push_back(spot.state);
            if (image) output->pulse.insert(output->pulse.end(), spot.exposure.begin(), spot.exposure.end());
        }
        output->frame_offsets.push_back(int32_t(output->state.size()));
    }
    return output;
}

extern "C" Movie* make_optical_movie(const double* input, int frames, int burn, uint64_t seed,
                                      double region_side, double patch_offset, int scenario) {
    return build_movie(input, frames, burn, seed, region_side, region_side > 0 && scenario != 7,
                       true, patch_offset, scenario);
}

extern "C" Movie* make_condition_movie(const double* input, int frames, int burn, uint64_t seed,
                                        double region_side, double patch_offset, int patches,
                                        double decay_to, double burst_share, double burst_sigma) {
    return build_movie(input, frames, burn, seed, region_side, patches, true,
                       patch_offset, 0, decay_to, burst_share, burst_sigma);
}

extern "C" void take_optical_movie(Movie* movie, double* pulse, int32_t* offsets,
                                    uint64_t* id, uint8_t* state) {
    std::copy(movie->pulse.begin(),movie->pulse.end(),pulse);
    std::copy(movie->frame_offsets.begin(),movie->frame_offsets.end(),offsets);
    std::copy(movie->identity.begin(),movie->identity.end(),id);
    std::copy(movie->state.begin(),movie->state.end(),state);
    delete movie;
}

extern "C" Movie* make_movie(const double* input, int frames, int burn, uint64_t seed) {
    return build_movie(input, frames, burn, seed, 0, 0);
}

extern "C" Movie* make_landscape_movie(const double* input, int frames, int burn, uint64_t seed,
                                       double region_side) {
    return build_movie(input, frames, burn, seed, region_side, 1);
}

extern "C" int movie_size(const Movie* movie) { return int(movie->state.size()); }

extern "C" void take_movie(Movie* movie, double* xy, int32_t* offsets, uint64_t* id, uint8_t* state) {
    std::copy(movie->xy.begin(),movie->xy.end(),xy);
    std::copy(movie->frame_offsets.begin(),movie->frame_offsets.end(),offsets);
    std::copy(movie->identity.begin(),movie->identity.end(),id);
    std::copy(movie->state.begin(),movie->state.end(),state);
    delete movie;
}

extern "C" void link_movie(const double* xy, const int32_t* offsets, int frames,
                           double side, double gate, bool use_laptrack, int32_t* next) {
    Matcher matcher(std::abs(side), gate, side > 0);
    std::vector<Detection> left, right;
    Counts counts;
    for (int frame = 0; frame < frames; ++frame) {
        right.clear();
        for (int32_t i = offsets[frame]; i < offsets[frame+1]; ++i)
            right.push_back({xy[2*i],xy[2*i+1],0,0,-1,-1,{}});
        if (!left.empty() && !right.empty()) {
            const auto& links = matcher.match(left,right,counts,use_laptrack);
            for (int i = 0; i < int(links.size()); ++i)
                if (links[i] >= 0) next[offsets[frame-1]+i] = offsets[frame]+links[i];
        }
        left.swap(right);
    }
}

extern "C" void track_order(const int32_t* links, const int32_t* starts, int tracks,
                            int32_t* order, int32_t* offsets) {
    int32_t cursor = 0;
    for (int t = 0; t < tracks; ++t) {
        for (int i = starts[t]; i >= 0; i = links[i]) order[cursor++] = i;
        offsets[t+1] = cursor;
    }
}

extern "C" void visible_flags(const double* xy, const int32_t* offsets, int frames,
                              const int32_t* links, double gate, uint8_t* flags) {
    const double gate2 = gate*gate;
    auto competitor = [&](int origin, int except, int start, int end) {
        for (int i = start; i < end; ++i) {
            if (i == except) continue;
            const double dx = xy[2*origin]-xy[2*i], dy = xy[2*origin+1]-xy[2*i+1];
            if (dx*dx+dy*dy <= gate2) return true;
        }
        return false;
    };
    for (int frame = 0; frame < frames-1; ++frame) {
        for (int i = offsets[frame]; i < offsets[frame+1]; ++i) {
            const int j = links[i];
            if (j < 0) continue;
            const bool forward = competitor(i, j, offsets[frame+1], offsets[frame+2]);
            const bool backward = competitor(j, i, offsets[frame], offsets[frame+1]);
            flags[i] = int(forward) + 2*int(backward);
        }
    }
}

extern "C" int radial_counts(const double* xy, const int32_t* offsets, int frames, int lag,
                             const double* edges, int bins, uint64_t* counts, double* normalized) {
    std::vector<double> edge2(bins + 1);
    for (int k = 0; k <= bins; ++k) edge2[k] = edges[k]*edges[k];
    std::vector<uint64_t> frame_counts(bins);
    int eligible = 0;
    for (int frame = 0; frame < frames-lag; ++frame) {
        const int n = offsets[frame+1]-offsets[frame];
        const int m = offsets[frame+lag+1]-offsets[frame+lag];
        const double opportunities = lag ? double(n)*m : double(n)*(n-1)/2;
        if (opportunities <= 0) continue;
        ++eligible;
        std::fill(frame_counts.begin(), frame_counts.end(), 0);
        for (int i = offsets[frame]; i < offsets[frame+1]; ++i) {
            const int first = lag ? offsets[frame+lag] : i+1;
            for (int j = first; j < offsets[frame+lag+1]; ++j) {
                const double dx = xy[2*i]-xy[2*j], dy = xy[2*i+1]-xy[2*j+1];
                const double r2 = dx*dx+dy*dy;
                if (r2 < edge2.front() || r2 >= edge2.back()) continue;
                const int bin = int(std::upper_bound(edge2.begin(), edge2.end(), r2)-edge2.begin())-1;
                ++frame_counts[bin];
            }
        }
        for (int k = 0; k < bins; ++k) {
            counts[k] += frame_counts[k];
            normalized[k] += double(frame_counts[k])/opportunities;
        }
    }
    return eligible;
}

extern "C" void merge_partners(const double* xy, const int32_t* offsets, int frames,
                               const uint8_t* layers, bool cross_layer, const double* radius,
                               const double* curve, int size, uint64_t seed, int32_t* partners) {
    const double cutoff2 = radius[size-1]*radius[size-1];
    Random rng{seed};
    for (int f = 0; f < frames; ++f) {
        struct Candidate { double priority; int i, j; };
        std::vector<Candidate> candidates;
        for (int i = offsets[f]; i < offsets[f+1]; ++i) {
            for (int j = i+1; j < offsets[f+1]; ++j) {
                if (cross_layer && layers[i] == layers[j]) continue;
                const double dx = xy[2*i]-xy[2*j], dy = xy[2*i+1]-xy[2*j+1];
                const double r2 = dx*dx+dy*dy;
                if (r2 >= cutoff2) continue;
                const double r = std::sqrt(r2);
                const int k = int(std::upper_bound(radius, radius+size, r)-radius);
                const double c = k == 0 ? curve[0] : std::lerp(curve[k-1], curve[k],
                    (r-radius[k-1])/(radius[k]-radius[k-1]));
                if (rng.uniform() >= c) candidates.push_back({r2, i, j});
            }
        }
        std::sort(candidates.begin(), candidates.end(),
                  [](const Candidate& a, const Candidate& b) { return a.priority < b.priority; });
        for (const auto& edge : candidates) {
            if (partners[edge.i] >= 0 || partners[edge.j] >= 0) continue;
            partners[edge.i] = edge.j;
            partners[edge.j] = edge.i;
        }
    }
}
#else
int main(int argc, char** argv) {
    if (argc != 16 && !(argc == 17 && std::string(argv[16]) == "--hist")) return 2;
    const auto wall_start = std::chrono::steady_clock::now();
    const auto cpu_start = std::clock();
    int arg = 1;
    auto real = [&] { return std::stod(argv[arg++]); };
    Parameters p{real(), real(), real(), real(), real(), real(), real(), real(),
                 real(), real(), real(), real(), std::stoi(argv[13]), std::stoi(argv[14]),
                 std::stoull(argv[15])};
    if (!(p.pulse > 0 && p.pulse <= p.dt && p.depth > 0 && p.depth <= p.height
          && p.bleach > 0 && p.bleach < 1 && p.frames >= p.blocks && p.blocks >= 2)) return 3;
    constexpr double detections = 128;
    const double side = std::sqrt(detections / p.rho);
    Simulator simulation(p, side, detections);
    JumpCounter counter(side, p.gate);
    JumpCounter* jump_counter = argc == 17 ? &counter : nullptr;
    simulation.frame(1, nullptr, jump_counter);
    std::vector<Counts> batches(p.blocks);
    std::vector<Histograms> histograms(jump_counter ? p.blocks : 0);
    for (int k = 0; k < p.frames; ++k) {
        const int block = int64_t(k)*p.blocks/p.frames;
        simulation.frame(k+2, &batches[block], jump_counter, jump_counter ? &histograms[block] : nullptr);
    }
    simulation.finish(batches.back());

    std::cout << "frames,localizations,continuations,bound_continuations,ends,starts,bound_ends,"
                 "bound_starts,true_switches,false_swap,false_end,same_swap,same_end,end_start,"
                 "end_cont,cont_start,links,ideal_switches,true_switches_recovered,hmm_switches,"
                  "detected_bound,gate_rejected_true,ambiguous_components";
    for (const char* name : {"true", "gate_loss", "replaced", "kept", "assigned",
                             "swap", "end_start", "end_cont", "cont_start"})
        for (const char* label : {"BB", "BF", "FB", "FF"})
            std::cout << ',' << name << '_' << label;
    std::cout << '\n';
    for (const auto& c : batches) {
        std::cout << c.n_frames << ',' << c.localizations << ',' << c.continuations << ','
                  << c.bound_continuations << ',' << c.ends << ',' << c.starts << ','
                  << c.bound_ends << ',' << c.bound_starts << ',' << c.true_switches << ','
                  << c.false_swap << ',' << c.false_end << ',' << c.same_swap << ',' << c.same_end
                  << ',' << c.end_start << ',' << c.end_cont << ',' << c.cont_start << ',' << c.links
                  << ',' << c.ideal_switches << ',' << c.true_switches_recovered << ',' << c.hmm_switches
                   << ',' << c.detected_bound << ',' << c.gate_rejected_true << ',' << c.ambiguous_components;
        for (const StateCounts* states : {&c.truth, &c.gate_loss, &c.replacement, &c.kept, &c.assigned,
                                          &c.swap, &c.ends_to_starts, &c.ends_to_continuations,
                                          &c.continuations_to_starts})
            for (int64_t n : *states) std::cout << ',' << n;
        std::cout << '\n';
    }
    if (jump_counter) {
        std::cout << "method,block,lag,bin_counts\n";
        for (size_t block = 0; block < histograms.size(); ++block)
            for (int method = 0; method < 3; ++method)
                for (int lag = 0; lag < 4; ++lag) {
                    std::cout << method << ',' << block << ',' << lag+1;
                    for (int64_t n : histograms[block][method][lag]) std::cout << ',' << n;
                    std::cout << '\n';
                }
    }
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start).count();
    const double cpu = double(std::clock() - cpu_start) / CLOCKS_PER_SEC;
    std::cerr << getpid() << ',' << wall << ',' << cpu << '\n';
}
#endif
