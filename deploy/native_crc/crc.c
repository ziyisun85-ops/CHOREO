#include <stdint.h>

#ifdef _WIN32
#define CHOREO_EXPORT __declspec(dllexport)
#else
#define CHOREO_EXPORT __attribute__((visibility("default")))
#endif

/* Same word-wise, non-reflected CRC contract as the pinned Unitree SDK. */
CHOREO_EXPORT uint32_t crc32_core(const uint32_t *data, uint32_t length) {
    uint32_t crc = UINT32_MAX;
    for (uint32_t i = 0; i < length; ++i) {
        uint32_t word = data[i];
        for (uint32_t bit = 0; bit < 32; ++bit) {
            uint32_t feedback = (crc >> 31) ^ (word >> 31);
            crc = (crc << 1) ^ (feedback ? 0x04c11db7u : 0u);
            word <<= 1;
        }
    }
    return crc;
}
