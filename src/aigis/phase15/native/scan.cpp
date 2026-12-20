// Portable single-threaded target-conditional ligand scan for NativeScan.
// Compute each view separately in float32, then multiply the sum by 1/5.
#include <algorithm>
#include <cstdint>

#if defined(_WIN32)
# define EXPORT __declspec(dllexport)
#else
# define EXPORT
#endif

static inline unsigned population(std::uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#else
    x -= (x >> 1) & 0x5555555555555555ULL;
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0f0f0f0f0f0f0f0fULL;
    return unsigned((x * 0x0101010101010101ULL) >> 56);
#endif
}

extern "C" EXPORT int aigis_scan_groups(
    int nq, int ng, const std::uint64_t* query, const float* count,
    const std::int32_t* ptr, const std::uint64_t* ref, const float* sizes, float* out) {
    if (nq < 1 || ng < 1 || ptr[0] != 0) return -1;
    for (int i = 0; i < nq; ++i) {
        for (int j = 0; j < ng; ++j) {
            float peak = 0.f, next = 0.f, morgan = 0.f;
            for (int l = ptr[j]; l < ptr[j + 1]; ++l) {
                float total = 0.f;
                for (int v = 0; v < 5; ++v) {
                    auto a = query + (i * 5 + v) * 32;
                    auto b = ref + (l * 5 + v) * 32;
                    unsigned bits = 0;
                    for (int k = 0; k < 32; ++k)
                        bits += population(a[k] & b[k]);
                    float denom = std::max(1.f, count[5*i + v] + sizes[5*l + v]);
                    float similarity = (2.f * bits) / denom;
                    if (!v) morgan = std::max(morgan, similarity);
                    total += similarity;
                }
                next = std::max(next, std::min(peak, total));
                peak = std::max(peak, total);
            }
            out[0] = peak * .2f;
            out[1] = next * .2f;
            out[2] = morgan;
            out += 3;
        }
    }
    return 0;
}
