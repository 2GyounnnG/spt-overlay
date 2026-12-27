#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <limits>
#include <numbers>
#include <vector>

namespace {
constexpr int pulse_samples = 5;
constexpr double inv_sqrt_two = std::numbers::sqrt2 / 2;

// The inputs and output are photon counts. Pixel edges are at integer
// coordinates in pixel units, including at the boundary of the image.
template<class T>
void draw(T* image, int side, double x, double y, double photons, double sigma,
          bool full) {
    const int x0 = full ? 0 : std::max(0, int(std::floor(x - 5*sigma)));
    const int y0 = full ? 0 : std::max(0, int(std::floor(y - 5*sigma)));
    const int x1 = full ? side : std::min(side, int(std::ceil(x + 5*sigma)));
    const int y1 = full ? side : std::min(side, int(std::ceil(y + 5*sigma)));
    if (x1 <= x0 || y1 <= y0) return;
    std::array<double, 256> masses{};
    const double scale = inv_sqrt_two / sigma;
    double edge = std::erf((x0-x)*scale);
    for (int col = x0; col < x1; ++col) {
        const double next = std::erf((col+1-x)*scale);
        masses[col] = (next-edge)*0.5;
        edge = next;
    }
    edge = std::erf((y0-y)*scale);
    for (int row = y0; row < y1; ++row) {
        const double next = std::erf((row+1-y)*scale);
        const double mass = photons*(next-edge)*0.5;
        for (int col = x0; col < x1; ++col) image[row*side+col] += mass*masses[col];
        edge = next;
    }
}

uint64_t mix(uint64_t x) {
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

struct Camera {
    const int side;
    const double sigma, background, read_noise;
    const float* normal_quantiles;
    std::vector<float> signal;

    void frame(float* image, const double* pulses, const double* photons,
               int first, int last, uint64_t seed, int frame_index) {
        std::fill(signal.begin(), signal.end(), 0.f);
        for (int j = first; j < last; ++j) {
            for (int k = 0; k < pulse_samples; ++k) {
                const double* xy = pulses + 2*(pulse_samples*j+k);
                draw(signal.data(), side, xy[0], xy[1], photons[j]/pulse_samples, sigma, false);
            }
        }
        // Gaussian approximation to input-referred EMCCD noise, with
        // multiplication variance equal to an additional shot variance.
        const uint64_t frame_seed = mix(seed + UINT64_C(0x9e3779b97f4a7c15)*(frame_index+1));
        const float empty_variance = 2*background + read_noise*read_noise;
        const float empty_sd = std::sqrt(empty_variance);
        for (int j = 0; j < side*side; ++j) {
            const uint64_t index = mix(frame_seed + j) & 65535;
            const float s = signal[j];
            const float sd = s == 0.f ? empty_sd : std::sqrt(empty_variance + 2*s);
            image[j] = float(background) + s + sd*normal_quantiles[index];
        }
    }
};

struct Detection {
    double x, y, bright;
};

class MttDetector {
    const int side, radius, count;
    const double sigma, threshold;
    std::vector<float> kernel, horizontal, dot, vertical_sums, vertical_squares, score;
    float kernel_mean = 0, kernel_variance = 0;

    Detection fit(const float* image, int cx, int cy) const {
        double x = 0, y = 0, amplitude = 0;
        std::array<double, 31> gx{}, gy{};
        for (int iteration = 0; iteration < 50; ++iteration) {
            for (int k = -radius; k <= radius; ++k) {
                gx[k+radius] = std::exp(-0.5*std::pow((k-x)/sigma, 2));
                gy[k+radius] = std::exp(-0.5*std::pow((k-y)/sigma, 2));
            }
            double sum_g = 0, sum_gg = 0, sum_i = 0, sum_gi = 0;
            for (int j = -radius; j <= radius; ++j) {
                for (int i = -radius; i <= radius; ++i) {
                    const double g = gx[i+radius]*gy[j+radius];
                    const double value = image[(cy+j)*side+cx+i];
                    sum_g += g;
                    sum_gg += g*g;
                    sum_i += value;
                    sum_gi += g*value;
                }
            }
            amplitude = (sum_gi-sum_g*sum_i/count)/(sum_gg-sum_g*sum_g/count);
            const double offset = (sum_i-amplitude*sum_g)/count;
            double xx = 0, yy = 0, xy = 0, dxr = 0, dyr = 0;
            for (int j = -radius; j <= radius; ++j) {
                for (int i = -radius; i <= radius; ++i) {
                    const double signal = amplitude*gx[i+radius]*gy[j+radius];
                    const double residual = image[(cy+j)*side+cx+i]-offset-signal;
                    const double dx = signal*(i-x)/(sigma*sigma);
                    const double dy = signal*(j-y)/(sigma*sigma);
                    xx += dx*dx;
                    yy += dy*dy;
                    xy += dx*dy;
                    dxr += dx*residual;
                    dyr += dy*residual;
                }
            }
            const double det = xx*yy-xy*xy;
            if (!(det > 0)) break;
            const double dx = std::clamp((yy*dxr-xy*dyr)/det, -.5, .5);
            const double dy = std::clamp((xx*dyr-xy*dxr)/det, -.5, .5);
            x += dx;
            y += dy;
            if (std::abs(x) > 1.5 || std::abs(y) > 1.5 || std::max(std::abs(dx),std::abs(dy)) < .01)
                break;
        }
        if (std::abs(x) > 1.5 || std::abs(y) > 1.5) return {0, 0, -1};
        return {cx+x+.5, cy+y+.5, amplitude*2*std::numbers::pi*sigma*sigma};
    }

public:
    MttDetector(int side, int window, double sigma, double threshold)
        : side(side), radius(window/2), count(window*window), sigma(sigma), threshold(threshold),
          kernel(window), horizontal(side*side), dot(side), vertical_sums(side),
          vertical_squares(side), score(side*side) {
        for (int k = -radius; k <= radius; ++k)
            kernel[k+radius] = std::exp(-0.5*k*k/(sigma*sigma));
        float sum = 0, squared = 0;
        for (float a : kernel) for (float b : kernel) {
            sum += a*b;
            squared += (a*b)*(a*b);
        }
        kernel_mean = sum/count;
        kernel_variance = squared-sum*kernel_mean;
    }

    void detect(const float* image, std::vector<Detection>& detections) {
        std::fill(score.begin(), score.end(), 0.f);
        std::fill(horizontal.begin(), horizontal.end(), 0.f);
        std::fill(vertical_sums.begin(), vertical_sums.end(), 0.f);
        std::fill(vertical_squares.begin(), vertical_squares.end(), 0.f);
        for (int y = 0; y < side; ++y) {
            float* row = horizontal.data()+y*side;
            for (int k = -radius; k <= radius; ++k) {
                const float* input = image+y*side;
                const float weight = kernel[k+radius];
                for (int x = radius; x < side-radius; ++x) row[x] += input[x+k]*weight;
            }
        }
        for (int y = 0; y < 2*radius+1; ++y) {
            for (int x = 0; x < side; ++x) {
                const float value = image[y*side+x];
                vertical_sums[x] += value;
                vertical_squares[x] += value*value;
            }
        }
        const float cutoff = kernel_variance*(-std::expm1(-threshold/count));
        for (int y = radius; y < side-radius; ++y) {
            std::fill(dot.begin(), dot.end(), 0.f);
            for (int k = -radius; k <= radius; ++k) {
                const float* input = horizontal.data()+(y+k)*side;
                const float weight = kernel[k+radius];
                for (int x = radius; x < side-radius; ++x) dot[x] += input[x]*weight;
            }
            float sum = 0, squared = 0;
            for (int x = 0; x <= 2*radius; ++x) {
                sum += vertical_sums[x];
                squared += vertical_squares[x];
            }
            for (int x = radius; x < side-radius; ++x) {
                const float covariance = dot[x]-kernel_mean*sum;
                const float variance = squared-sum*sum/count;
                // The GLRT is monotone in the squared correlation. Avoid
                // taking a logarithm at every window.
                if (covariance > 0 && variance > 0 && covariance*covariance > cutoff*variance)
                    score[y*side+x] = covariance*covariance/variance;
                if (x+radius+1 < side) {
                    sum += vertical_sums[x+radius+1]-vertical_sums[x-radius];
                    squared += vertical_squares[x+radius+1]-vertical_squares[x-radius];
                }
            }
            if (y+radius+1 < side) {
                for (int x = 0; x < side; ++x) {
                    const float a = image[(y+radius+1)*side+x];
                    const float b = image[(y-radius)*side+x];
                    vertical_sums[x] += a-b;
                    vertical_squares[x] += a*a-b*b;
                }
            }
        }
        detections.clear();
        for (int y = radius; y < side-radius; ++y) {
            for (int x = radius; x < side-radius; ++x) {
                const int index = y*side+x;
                const float value = score[index];
                if (value == 0) continue;
                bool peak = true;
                for (int j = -1; j <= 1; ++j) for (int i = -1; i <= 1; ++i) {
                    if ((i || j) && score[index+j*side+i] >= value) peak = false;
                }
                if (peak) {
                    const auto detection = fit(image, x, y);
                    if (detection.bright > 0) detections.push_back(detection);
                }
            }
        }
    }
};
}

extern "C" void render_reference(double* image, int side, double pixel, double sigma,
                                  double background, const double* points, int n) {
    std::fill(image, image+side*side, background);
    for (int j = 0; j < n; ++j)
        draw(image, side, points[3*j]/pixel, points[3*j+1]/pixel,
             points[3*j+2], sigma/pixel, true);
}

extern "C" int image_movie(int frames, int side, const double* config, const float* quantiles,
                            uint64_t seed, const double* pulses, const double* photons,
                            const int32_t* offsets, const int32_t* base_offsets,
                            const double* base_detections, int shift, int mode,
                            double* positions, int32_t* sources, int32_t* destinations,
                            int capacity, int32_t* out_offsets, double* times) {
    const double sigma = config[0], background = config[1], read_noise = config[2];
    const int window = int(config[3]);
    const double model_sigma = config[4], threshold = config[5];
    Camera camera{side, sigma, background, read_noise, quantiles, std::vector<float>(side*side)};
    MttDetector detector(side, window, model_sigma, threshold);
    std::vector<float> image(side*side), donor(side*side);
    std::vector<uint8_t> pasted(side*side);
    std::vector<Detection> result;
    int total = 0;
    std::clock_t render = 0, detect = 0, assign = 0, last = std::clock();
    const bool has_donor_spots = mode == 1 || mode == 2;
    out_offsets[0] = 0;
    for (int f = 0; f < frames; ++f) {
        out_offsets[f+1] = total;
        if (has_donor_spots && f == shift) continue;
        const int src = (f+frames-shift)%frames;
        const int a = offsets[f], b = offsets[f+1], c = offsets[src], d = offsets[src+1];
        last = std::clock();
        camera.frame(image.data(), pulses, photons, a, b, seed, f);
        if (mode != 0) {
            if (mode == 3)
                std::fill(donor.begin(), donor.end(), float(background));
            else
                camera.frame(donor.data(), pulses, photons, c, has_donor_spots ? d : c, has_donor_spots ? seed : seed + UINT64_C(990001), src);
            if (mode != 2) {
                for (int j = 0; j < side*side; ++j) image[j] += donor[j]-background;
            } else {
                std::fill(pasted.begin(), pasted.end(), 0);
                for (int j = base_offsets[src]; j < base_offsets[src+1]; ++j) {
                    const int x = int(base_detections[3*j]), y = int(base_detections[3*j+1]);
                    const int r = window/2;
                    for (int row = std::max(0, y-r); row <= std::min(side-1, y+r); ++row) {
                        for (int col = std::max(0, x-r); col <= std::min(side-1, x+r); ++col) {
                            const int index = row*side+col;
                            if (!pasted[index]) image[index] += donor[index]-background;
                            pasted[index] = 1;
                        }
                    }
                }
            }
        }
        render += std::clock()-last;
        last = std::clock();
        detector.detect(image.data(), result);
        detect += std::clock()-last;
        last = std::clock();
        if (total+int(result.size()) > capacity) return -1;
        // Associate each peak with nearby emitters one-to-one. If an otherwise
        // unmatched emitter contributes to an already matched peak, retain it
        // as the secondary truth identity.
        struct Candidate { double squared; int spot, emitter; };
        std::vector<Candidate> candidates;
        const int donor_count = has_donor_spots ? d-c : 0;
        const int emitters = b-a+donor_count;
        auto layer_source = [&](int k) { return k < b-a ? a+k : c+k-(b-a); };
        for (int i = 0; i < int(result.size()); ++i) {
            for (int k = 0; k < emitters; ++k) {
                const double* pulse = pulses + 2*pulse_samples*layer_source(k);
                double x = 0, y = 0;
                for (int j = 0; j < pulse_samples; ++j) {
                    x += pulse[2*j]/pulse_samples;
                    y += pulse[2*j+1]/pulse_samples;
                }
                if (mode == 2 && k >= b-a) {
                    const int xx = std::clamp(int(x), 0, side-1);
                    const int yy = std::clamp(int(y), 0, side-1);
                    if (!pasted[yy*side+xx]) continue;
                }
                const double dx = x-result[i].x, dy = y-result[i].y;
                const double squared = dx*dx+dy*dy;
                if (squared <= 6.25) candidates.push_back({squared, i, k});
            }
        }
        std::stable_sort(candidates.begin(), candidates.end(),
                         [](auto a, auto b) { return a.squared < b.squared; });
        std::vector<uint8_t> used(emitters);
        for (int i = 0; i < int(result.size()); ++i) {
            positions[3*(total+i)] = result[i].x;
            positions[3*(total+i)+1] = result[i].y;
            positions[3*(total+i)+2] = result[i].bright;
            sources[total+i] = destinations[total+i] = -1;
        }
        for (const auto& candidate : candidates) {
            const int index = total+candidate.spot, k = candidate.emitter;
            if (sources[index] >= 0 || used[k]) continue;
            sources[index] = 2*layer_source(k)+(k >= b-a);
            used[k] = 1;
        }
        for (const auto& candidate : candidates) {
            const int index = total+candidate.spot, k = candidate.emitter;
            if (used[k] || sources[index] < 0 || destinations[index] >= 0 || candidate.squared > 4.0) continue;
            destinations[index] = 2*layer_source(k)+(k >= b-a);
            used[k] = 1;
        }
        auto contribution = [&](int source, const Detection& peak) {
            const double scale = inv_sqrt_two/sigma;
            const double* pulse = pulses+2*pulse_samples*(source/2);
            double signal = 0;
            for (int j = 0; j < pulse_samples; ++j) {
                const double x = peak.x-pulse[2*j], y = peak.y-pulse[2*j+1];
                const double dx = std::erf((x+.5)*scale)-std::erf((x-.5)*scale);
                const double dy = std::erf((y+.5)*scale)-std::erf((y-.5)*scale);
                signal += dx*dy;
            }
            return signal*photons[source/2]/(4*pulse_samples);
        };
        for (int i = 0; i < int(result.size()); ++i) {
            const int k = total+i;
            if (destinations[k] >= 0 && contribution(destinations[k], result[i]) > contribution(sources[k], result[i]))
                std::swap(sources[k], destinations[k]);
        }
        total += result.size();
        out_offsets[f+1] = total;
        assign += std::clock()-last;
    }
    times[0] = double(render)/CLOCKS_PER_SEC;
    times[1] = double(detect)/CLOCKS_PER_SEC;
    times[2] = double(assign)/CLOCKS_PER_SEC;
    return total;
}
