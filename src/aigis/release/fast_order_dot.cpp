// Exact products of the already quantized design and projection coefficients.
// The signed release uses an integer dot accumulated in binary64. Its proven
// absolute sum bound is below 2^53, so an int64 accumulator is also exact.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cstddef>
#if defined(__AVX512F__) && defined(__AVX512BW__)
#include <immintrin.h>
#endif
#if defined(_WIN32)
#define PUBLIC extern "C" __declspec(dllexport)
#else
#define PUBLIC extern "C"
#endif

static inline void block(const std::uint16_t *x, const std::uint8_t *q,
                         int width, int size, double *out, int cols) {
    std::int64_t accum[4] = {};
    int i = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    __m512i lanes[4] = {};
    for (; i+16 <= width; i+=16) {
        const auto b = _mm512_loadu_si512(q+4*i);
        const auto hi = _mm512_srli_epi64(b,32);
        for (int r=0; r<size; ++r) {
            auto a = _mm512_cvtepu16_epi32(_mm256_loadu_si256(
                reinterpret_cast<const __m256i *>(x+r*width+i)));
            const auto even = _mm512_mul_epi32(a,b);
            const auto odd = _mm512_mul_epi32(_mm512_srli_epi64(a,32),hi);
            lanes[r] = _mm512_add_epi64(lanes[r], _mm512_add_epi64(even,odd));
        }
    }
    for (int r=0;r<size;++r) accum[r] = _mm512_reduce_add_epi64(lanes[r]);
#endif
    for (;i<width;++i) {
        std::int32_t value;
        std::memcpy(&value,q+4*i,sizeof(value));
        for (int r=0;r<size;++r)
            accum[r] += static_cast<std::int64_t>(x[r*width+i])*value;
    }
    for (int r=0;r<size;++r) out[r*cols] = static_cast<double>(accum[r]);
}

PUBLIC int project(int n, int width, int cols, int threads,
                   const std::uint16_t *x, const std::uint8_t *q, double *out) {
    if (n<1 || n>16 || width<1 || width>32768 || cols<1 || cols>2117 ||
        threads<1 || threads>12 || !x || !q || !out) return 1;
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int c=0;c<cols;++c)
        for (int r=0;r<n;r+=4)
            block(x+r*width,q+4*c*width,width,std::min(4,n-r),out+r*cols+c,cols);
    return 0;
}
