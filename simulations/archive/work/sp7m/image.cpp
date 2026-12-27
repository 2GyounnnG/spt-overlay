#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <vector>

namespace {
constexpr int half = 6;  // TrackMate's support at 0.1295 μm/pixel.
constexpr int taps = 2*half+1;
constexpr double pixel = .1295;
constexpr float quality_min = 15;
constexpr double inv_sqrt_2 = .7071067811865475244;

uint32_t random_word(uint64_t& state) {
    const uint64_t previous = state;
    state = previous*6364136223846793005ULL + 1442695040888963407ULL;
    return std::rotr(uint32_t(((previous >> 18)^previous) >> 27), int(previous >> 59));
}

uint64_t frame_seed(uint64_t seed, uint64_t frame) {
    uint64_t x = seed + (frame+1)*0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30))*0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27))*0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

int mirror(int i, int n) {
    if (i < 0) return -i;
    if (i >= n) return 2*n-2-i;
    return i;
}

struct Spot { double x, y, bright, quality; };

class Camera {
    const int width, height, pitch;
    const double sigma;
    const float background, noise, gain;
    std::vector<float> quantiles, signal, border, gx, dx, response, weights;
    std::vector<int> mirror_x, mirror_y;
    std::array<float, taps> gauss{}, deriv{};

    void accumulate(const double* paths, const double* photons, int n, int samples) {
        std::fill(signal.begin(), signal.end(), 0);
        const int radius = int(std::ceil(5*sigma/pixel))+1;
        const float root = float(1 << 14);
        for (int i = 0; i < n; ++i) {
            const float intensity = photons[i]/samples;
            for (int j = 0; j < samples; ++j) {
                const double x = paths[2*(i*samples+j)]/pixel;
                const double y = paths[2*(i*samples+j)+1]/pixel;
                const int u = int(std::floor(x)), v = int(std::floor(y));
                const int kx = int((x-u)*root), ky = int((y-v)*root);
                const float* wx = weights.data()+kx*(2*radius+1);
                const float* wy = weights.data()+ky*(2*radius+1);
                const int x0 = std::max(0, u-radius), x1 = std::min(width-1, u+radius);
                for (int yy = std::max(0, v-radius); yy <= std::min(height-1, v+radius); ++yy) {
                    const float yflux = intensity*wy[yy-v+radius];
                    float* row = signal.data()+yy*width;
                    for (int xx = x0; xx <= x1; ++xx)
                        row[xx] += yflux*wx[xx-u+radius];
                }
            }
        }
    }

    float at(int x, int y) const {
        return response[mirror(y,height)*width+mirror(x,width)];
    }

    Spot refine(int x0, int y0, const float* image) const {
        int x = x0, y = y0;
        double sx = 0, sy = 0;
        for (int move = 0; move < 10; ++move) {
            const double c = at(x,y), l = at(x-1,y), r = at(x+1,y);
            const double u = at(x,y-1), d = at(x,y+1);
            const double xx = l+r-2*c, yy = u+d-2*c;
            const double xy = (at(x+1,y+1)-at(x-1,y+1)-at(x+1,y-1)+at(x-1,y-1))/4.;
            const double fx = (r-l)/2, fy = (d-u)/2;
            const double det = xx*yy-xy*xy;
            if (!(det > 0 && xx < 0)) break;
            sx = (xy*fy-yy*fx)/det;
            sy = (xy*fx-xx*fy)/det;
            const double tolerance = .5 + .01*move;
            if (std::abs(sx) <= tolerance && std::abs(sy) <= tolerance) break;
            x += std::abs(sx) > tolerance ? (sx > 0 ? 1 : -1) : 0;
            y += std::abs(sy) > tolerance ? (sy > 0 ? 1 : -1) : 0;
            if (x < 0 || x >= width || y < 0 || y >= height || move == 9) {
                x = x0;
                y = y0;
                sx = sy = 0;
                break;
            }
        }
        double brightness = 0;
        for (int iy = std::max(0,y-3); iy <= std::min(height-1,y+3); ++iy)
            for (int ix = std::max(0,x-3); ix <= std::min(width-1,x+3); ++ix)
                if ((iy-y)*(iy-y)+(ix-x)*(ix-x) <= 9)
                    brightness += image[iy*width+ix]-background;
        return {(x+.5+sx)*pixel,(y+.5+sy)*pixel,brightness,at(x0,y0)};
    }

public:
    Camera(int w, int h, double s, float b, float n, float gain, const float* normal)
        : width(w), height(h), pitch(w+2*half), sigma(s), background(b), noise(n),
          gain(gain),
          quantiles(normal, normal+65536), signal(w*h), border(pitch), gx(w*h),
          dx(w*h), response(w*h), mirror_x(pitch), mirror_y(h+2*half) {
        const double s2 = std::pow(.25/(std::sqrt(2.)*pixel),2);
        for (int j = -half; j <= half; ++j) {
            const double x2 = j*j/s2;
            gauss[j+half] = std::exp(-x2/2);
            deriv[j+half] = gauss[j+half]*(1-x2)/(std::numbers::pi*s2*s2);
        }
        for (int i = 0; i < pitch; ++i) mirror_x[i] = mirror(i-half,w);
        for (int i = 0; i < h+2*half; ++i) mirror_y[i] = mirror(i-half,h)*w;
        const int radius = int(std::ceil(5*sigma/pixel))+1;
        const int size = 2*radius+1;
        weights.resize((1 << 14)*size);
        for (int k = 0; k < (1 << 14); ++k) {
            const double fraction = (k+.5)/(1 << 14);
            for (int j = -radius; j <= radius; ++j) {
                const double lo = (j-fraction)*pixel*inv_sqrt_2/sigma;
                const double hi = (j+1-fraction)*pixel*inv_sqrt_2/sigma;
                weights[k*size+j+radius] = .5*(std::erf(hi)-std::erf(lo));
            }
        }
    }

    void render(const double* paths, const double* photons, int n, int samples,
                uint64_t seed, uint64_t frame, float* image) {
        accumulate(paths, photons, n, samples);
        uint64_t rng = frame_seed(seed,frame);
        const float variance = noise*noise;
        for (int j = 0; j < width*height; ++j) {
            const float flux = signal[j];
            const float sd = flux > .001f ? std::sqrt(variance+gain*flux) : noise;
            image[j] = background+flux+sd*quantiles[random_word(rng) >> 16];
        }
    }

    int detect(const float* image, double* output, int capacity) {
        for (int y = 0; y < height; ++y) {
            const int row = y*width;
            for (int i = 0; i < half; ++i) border[i] = image[row+mirror_x[i]];
            std::copy_n(image+row,width,border.begin()+half);
            for (int i = width+half; i < pitch; ++i) border[i] = image[row+mirror_x[i]];
            float* g = gx.data()+row;
            float* d = dx.data()+row;
            const float* c = border.data()+half;
            for (int x = 0; x < width; ++x) {
                float val = c[x]*gauss[half], lap = c[x]*deriv[half];
                for (int j = 1; j <= half; ++j) {
                    const float sum = c[x-j]+c[x+j];
                    val += gauss[half+j]*sum;
                    lap += deriv[half+j]*sum;
                }
                g[x] = val;
                d[x] = lap;
            }
        }
        int count = 0;
        for (int y = 0; y < height; ++y) {
            float* out = response.data()+y*width;
            const float* g = gx.data()+y*width;
            const float* d = dx.data()+y*width;
            for (int x = 0; x < width; ++x) out[x] = g[x]*deriv[half]+d[x]*gauss[half];
            for (int j = 1; j <= half; ++j) {
                const int a = mirror_y[y+half-j], b = mirror_y[y+half+j];
                const float* ga = gx.data()+a;
                const float* gb = gx.data()+b;
                const float* da = dx.data()+a;
                const float* db = dx.data()+b;
                const float gj = gauss[half+j], dj = deriv[half+j];
                for (int x = 0; x < width; ++x)
                    out[x] += (ga[x]+gb[x])*dj+(da[x]+db[x])*gj;
            }
        }
        for (int y = 0; y < height; ++y) {
            const float* row = response.data()+y*width;
            for (int x = 0; x < width; ++x) {
                const float value = row[x];
                if (value < quality_min) continue;
                bool maximal = true;
                for (int i = -1; i <= 1; ++i)
                    for (int j = -1; j <= 1; ++j) maximal &= value >= at(x+j,y+i);
                if (!maximal) continue;
                if (count >= capacity) return -1;
                const Spot p = refine(x,y,image);
                output[4*count] = p.x;
                output[4*count+1] = p.y;
                output[4*count+2] = p.bright;
                output[4*count+3] = p.quality;
                ++count;
            }
        }
        return count;
    }
};
}

extern "C" void render_exact(const double* xy, const double* photons, int n, int side,
                             double sigma, double background, double* image) {
    std::fill_n(image,side*side,background);
    const double scale = pixel*inv_sqrt_2/sigma;
    for (int i = 0; i < n; ++i) {
        for (int y = 0; y < side; ++y) {
            const double wy = (std::erf((y+1-xy[2*i+1]/pixel)*scale)
                              -std::erf((y-xy[2*i+1]/pixel)*scale))/2;
            for (int x = 0; x < side; ++x) {
                const double wx = (std::erf((x+1-xy[2*i]/pixel)*scale)
                                  -std::erf((x-xy[2*i]/pixel)*scale))/2;
                image[y*side+x] += photons[i]*wx*wy;
            }
        }
    }
}

extern "C" Camera* camera_new(int w, int h, double sigma, float background,
                               float noise, float gain, const float* normal) {
    return new Camera(w,h,sigma,background,noise,gain,normal);
}
extern "C" void camera_free(Camera* camera) { delete camera; }
extern "C" void camera_render(Camera* camera, const double* xy, const double* flux,
                               int n, int samples, uint64_t seed, uint64_t frame, float* image) {
    camera->render(xy,flux,n,samples,seed,frame,image);
}
extern "C" int camera_detect(Camera* camera, const float* image, double* output, int capacity) {
    return camera->detect(image,output,capacity);
}

extern "C" int camera_isolated(Camera* camera, const double* paths, const double* flux,
                                const double* shifts, const double* xy, const uint64_t* ids,
                                int n, int samples, uint64_t seed, uint64_t frame, float* image,
                                double* hits, int capacity, double* out, int32_t* selected) {
    int written = 0;
    const double radius2 = (2*pixel)*(2*pixel);
    for (int i = 0; i < n; ++i) {
        camera->render(paths+2*i*samples, flux+i, 1, samples, seed+ids[i], frame, image);
        const int count = camera->detect(image, hits, capacity);
        if (count < 0) return -1;
        int nearest = -1;
        double best = radius2;
        for (int j = 0; j < count; ++j) {
            const double x = hits[4*j]-shifts[2*i];
            const double y = hits[4*j+1]-shifts[2*i+1];
            const double dx = x-xy[2*i], dy = y-xy[2*i+1];
            const double squared = dx*dx+dy*dy;
            if (squared > best || (nearest >= 0 && squared == best)) continue;
            best = squared;
            nearest = j;
        }
        if (nearest < 0) continue;
        out[4*written] = hits[4*nearest]-shifts[2*i];
        out[4*written+1] = hits[4*nearest+1]-shifts[2*i+1];
        out[4*written+2] = hits[4*nearest+2];
        out[4*written+3] = hits[4*nearest+3];
        selected[written++] = i;
    }
    return written;
}
