#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

// Detect and retain ordered neighbor counts. For each anchor, only visit
// points within the surrounding nine squares of side 2 um.
extern "C" void neighbors(const double *xy, const int32_t *off, int frames,
                          int shift, int wrap, double radius, uint64_t *out) {
    const int size = off[frames];
    if (size == 0) return;
    double x0 = xy[0], x1 = xy[0], y0 = xy[1], y1 = xy[1];
    for (int i = 0; i < size; ++i) {
        x0 = std::min(x0, xy[2*i]);
        x1 = std::max(x1, xy[2*i]);
        y0 = std::min(y0, xy[2*i+1]);
        y1 = std::max(y1, xy[2*i+1]);
    }
    const int cols = int((x1-x0)/2) + 3, rows = int((y1-y0)/2) + 3;
    const int cells = cols * rows;
    std::vector<int> point_cell(size), head(size_t(frames)*cells, -1), next(size);
    for (int f = 0; f < frames; ++f) {
        for (int i = off[f]; i < off[f+1]; ++i) {
            int col = int((xy[2*i]-x0)/2)+1;
            int row = int((xy[2*i+1]-y0)/2)+1;
            point_cell[i] = row*cols+col;
            int &h = head[size_t(f)*cells+point_cell[i]];
            next[i] = h;
            h = i;
        }
    }
    uint64_t disk = 0, ring = 0, anchors = 0;
    for (int f = 0; f < frames; ++f) {
        int g = f + shift;
        if (g >= frames && !wrap) break;
        g %= frames;
        anchors += off[f+1]-off[f];
        for (int i = off[f]; i < off[f+1]; ++i) {
            const int *middle = &head[size_t(g)*cells+point_cell[i]];
            for (int r = -1; r <= 1; ++r) {
                for (int c = -1; c <= 1; ++c) {
                    for (int j = middle[r*cols+c]; j >= 0; j = next[j]) {
                        if (i == j) continue;
                        double dx = xy[2*i]-xy[2*j], dy = xy[2*i+1]-xy[2*j+1];
                        double squared = dx*dx+dy*dy;
                        disk += squared <= radius*radius;
                        ring += squared > .8*.8 && squared <= 4.;
                    }
                }
            }
        }
    }
    out[0] = disk;
    out[1] = ring;
    out[2] = anchors;
}

// Pack each linked displacement as a radial bin, with 65535 marking a new path.
extern "C" int pack(const double *xy, const int32_t *links, int size, double gate,
                    uint16_t *packed) {
    std::vector<char> has_incoming(size, 0);
    for (int i = 0; i < size; ++i)
        if (links[i] >= 0) has_incoming[links[i]] = 1;
    int n = 0;
    for (int start = 0; start < size; ++start) {
        if (has_incoming[start] || links[start] < 0) continue;
        for (int i = start, j = links[i]; j >= 0; i = j, j = links[i]) {
            double dx = xy[2*i]-xy[2*j], dy = xy[2*i+1]-xy[2*j+1];
            int index = std::min(65534, int((dx*dx+dy*dy)/(gate*gate)*65535));
            packed[n++] = index;
        }
        packed[n++] = 65535;
    }
    return n;
}

// Forward filter for a two-state radial Brownian HMM. Each packed run stops
// at the track boundary. Field end offsets allow scores to be clustered.
extern "C" void forward(const uint16_t *packed, const int64_t *ends, int fields,
                        const double *e0, const double *e1, double bound,
                        double off, double on, double *score) {
    int64_t i = 0;
    for (int f = 0; f < fields; ++f) {
        double sum = 0, a = bound, b = 1-bound;
        while (i < ends[f]) {
            unsigned bin = packed[i++];
            if (bin == 65535) {
                a = bound;
                b = 1-bound;
                continue;
            }
            double v0 = e0[bin]*a, v1 = e1[bin]*b;
            double z = v0+v1;
            sum += std::log(z);
            a = ((1-off)*v0 + on*v1)/z;
            b = (off*v0 + (1-on)*v1)/z;
        }
        score[f] = sum;
    }
}

// Algebraically the same filter, with deferred scaling. Small tracks need
// one logarithm rather than one normalization at every localization.
extern "C" void forward_deferred(const uint16_t *packed, const int64_t *ends, int fields,
                                 const double *e0, const double *e1, double bound,
                                 double off, double on, double *score) {
    int64_t i = 0;
    for (int f = 0; f < fields; ++f) {
        double sum = 0, a = bound, b = 1-bound;
        while (i < ends[f]) {
            unsigned bin = packed[i++];
            if (bin == 65535) {
                sum += std::log(a+b);
                a = bound;
                b = 1-bound;
                continue;
            }
            double v0 = e0[bin]*a, v1 = e1[bin]*b;
            double z = v0+v1;
            a = (1-off)*v0 + on*v1;
            b = off*v0 + (1-on)*v1;
            if (z < 1e-60 || z > 1e60) {
                sum += std::log(z);
                a /= z;
                b /= z;
            }
        }
        score[f] = sum;
    }
}
