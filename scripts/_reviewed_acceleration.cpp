// CPU-only kernels for the reviewed-human batch helper. No fitted data.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

namespace {
constexpr int views = 5, bytes = 256;

inline std::uint64_t read_word(const std::uint8_t* x) {
    std::uint64_t a;
    std::memcpy(&a, x, sizeof a);
    return a;
}

inline int count(const std::uint8_t* x) {
    int total = 0;
    for (int i = 0; i < bytes; i += 8)
        total += __builtin_popcountll(read_word(x + i));
    return total;
}

inline int common(const std::uint8_t* x, const std::uint8_t* y) {
    int total = 0;
    for (int i = 0; i < bytes; i += 8)
        total += __builtin_popcountll(read_word(x + i) & read_word(y + i));
    return total;
}
} // namespace

// For each view, |A union B| = |A| + |B| - |A intersection B|.
// Optional expected[] pins the precomputed library population counts.
extern "C" int reviewed_counts(int n, int m, int threads, const std::uint8_t* query,
                               const std::uint8_t* library, float* output, const float* expected) {
    if (n < 1 || n > 16 || m < 1 || m > 1000000 || threads < 1 || threads > 8) return -1;
    alignas(64) int sizes[16 * views];
    for (int i = 0; i < n * views; ++i) sizes[i] = count(query + i * bytes);

    int issues = 0;
    #pragma omp parallel for num_threads(threads) schedule(static) reduction(+:issues)
    for (int u = 0; u < m * views; ++u) {
        const auto x = library + u * bytes;
        int pop = count(x);
        if (expected && expected[u] != float(pop)) ++issues;
        for (int i = 0; i < n; ++i) {
            int row = i * views + u % views;
            int intersection = common(x, query + row * bytes);
            int combined = pop + sizes[row] - intersection;
            output[i * m * views + u] = float(intersection) / float(std::max(1, combined));
        }
    }
    return issues;
}

// For this fixed parent the Torch 2.9.1 CPU path accumulates products in
// four float lanes before rounding once to binary16. Preserve the ABSOLUTE
// row index when skipping zero weights, including the last donor in lane 0.
// Reference: https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/cpu/BlasKernel.cpp#L74-L94
extern "C" int reviewed_graph(int batch, int threads, const std::uint16_t* mass,
                              const std::uint16_t* edges, std::uint16_t* output) {
    constexpr int heads = 8, rows = 1593, cols = 18836, maximum = 64;
    if (batch < 1 || batch > 16 || threads < 1 || threads > 8) return -1;
    int issues = 0;
    #pragma omp parallel for num_threads(threads) schedule(static) reduction(+:issues)
    for (int slot = 0; slot < heads * batch; ++slot) {
        const auto x = mass + slot * rows;
        const auto bank = edges + (slot / batch) * rows * cols;
        auto y = output + slot * cols;
        int n = 0;
        int offsets[maximum], lanes[maximum];
        float weights[maximum];
        for (int k = 0; k < rows; ++k) {
            if (!(x[k] & 0x7fff)) continue;
            if (n < maximum) {
                offsets[n] = k * cols;
                lanes[n] = k & 3;
                weights[n] = _cvtsh_ss(x[k]);
            }
            ++n;
        }
        if (n < 1 || n > maximum) {
            ++issues;
            continue;
        }
        int j = 0;
        for (; j + 16 <= cols; j += 16) {
            __m256 first[4] = {}, next[4] = {};
            for (int k = 0; k < n; ++k) {
                const auto w = _mm256_set1_ps(weights[k]);
                const auto p = bank + offsets[k] + j;
                int lane = lanes[k];
                auto a = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
                auto b = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 8)));
                first[lane] = _mm256_add_ps(first[lane], _mm256_mul_ps(a, w));
                next[lane] = _mm256_add_ps(next[lane], _mm256_mul_ps(b, w));
            }
            for (int u = 1; u < 4; ++u) {
                first[0] = _mm256_add_ps(first[0], first[u]);
                next[0] = _mm256_add_ps(next[0], next[u]);
            }
            _mm_storeu_si128(reinterpret_cast<__m128i*>(y + j), _mm256_cvtps_ph(first[0], 0));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(y + j + 8), _mm256_cvtps_ph(next[0], 0));
        }
        for (; j < cols; ++j) {
            float f[4] = {};
            for (int k = 0; k < n; ++k)
                f[lanes[k]] += _cvtsh_ss(bank[offsets[k] + j]) * weights[k];
            y[j] = _cvtss_sh(((f[0] + f[1]) + f[2]) + f[3], 0);
        }
    }
    return issues;
}
