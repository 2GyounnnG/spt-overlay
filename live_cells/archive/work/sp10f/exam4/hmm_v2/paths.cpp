#include <cstddef>
#include <cstdint>

// Linearized links are one-to-one, point forward, and have -1 at a track end.
// An output path is prefixed with the stationary-reset marker used by forward.cpp.
extern "C" std::size_t encode_paths(const int32_t* links, const uint8_t* bins,
                                     std::size_t size, uint8_t* incoming,
                                     uint8_t* encoded) {
    for (std::size_t i = 0; i < size; ++i) {
        if (links[i] >= 0) incoming[links[i]] = 1;
    }
    std::size_t length = 0;
    for (std::size_t i = 0; i < size; ++i) {
        if (incoming[i] || links[i] < 0) continue;
        encoded[length++] = 255;
        for (std::size_t node = i; links[node] >= 0; node = links[node]) {
            encoded[length++] = bins[node];
        }
    }
    return length;
}
