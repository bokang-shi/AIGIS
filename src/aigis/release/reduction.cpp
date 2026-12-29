// Exact integral reduction for the sealed 16-bit molecular ridge coefficients.
// Each coefficient must be in [-32767,32767]. This makes a signed pairwise
// multiply-add safe even at centered affinity -32768. Individual int32 pair
// sums are widened immediately. With <=10000 terms, all sums, shifts, and
// offset-corrected totals fit in int64 as well as exact binary64 integers.
#include <cstdint>
#include <cstddef>
#include <algorithm>
#if defined(__AVX2__) || defined(__AVX512BW__)
#include <immintrin.h>
#endif
using i16=std::int16_t;
using u16=std::uint16_t;
using i64=std::int64_t;
using idx=std::size_t;

extern "C" int vector_bits() {
#if defined(__AVX512BW__)
    return 512;
#elif defined(__AVX2__)
    return 256;
#else
    return 0;
#endif
}

template<int BATCH>
static inline void block(const u16 *matrix,const i16 *coeff,int m,i64 offset,
                         double *dest,int stride){
    i64 total[BATCH]={};
    int i=0;
#if defined(__AVX512BW__)
    __m512i acc[BATCH];
    for(int j=0;j<BATCH;j++)acc[j]=_mm512_setzero_si512();
    const auto flip=_mm512_set1_epi16(-32768);
    for(;i+31<m;i+=32){
        const auto w=_mm512_loadu_si512(coeff+i);
        for(int j=0;j<BATCH;j++){
            const auto a=_mm512_xor_si512(flip,_mm512_loadu_si512(matrix+idx(m)*j+i));
            const auto pairs=_mm512_madd_epi16(a,w);
            const auto lo=_mm512_srai_epi64(_mm512_slli_epi64(pairs,32),32);
            const auto hi=_mm512_srai_epi64(pairs,32);
            acc[j]=_mm512_add_epi64(acc[j],_mm512_add_epi64(lo,hi));
        }
    }
    for(int j=0;j<BATCH;j++)total[j]=_mm512_reduce_add_epi64(acc[j]);
#elif defined(__AVX2__)
    __m256i acc[BATCH];
    for(int j=0;j<BATCH;j++)acc[j]=_mm256_setzero_si256();
    const auto flip=_mm256_set1_epi16(-32768);
    for(;i+15<m;i+=16){
        const auto w=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(coeff+i));
        for(int j=0;j<BATCH;j++){
            auto raw=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(matrix+idx(m)*j+i));
            auto pairs=_mm256_madd_epi16(_mm256_xor_si256(flip,raw),w);
            auto lo=_mm256_cvtepi32_epi64(_mm256_castsi256_si128(pairs));
            auto hi=_mm256_cvtepi32_epi64(_mm256_extracti128_si256(pairs,1));
            acc[j]=_mm256_add_epi64(acc[j],_mm256_add_epi64(lo,hi));
        }
    }
    for(int j=0;j<BATCH;j++){
        alignas(32)i64 part[4];
        _mm256_store_si256(reinterpret_cast<__m256i*>(part),acc[j]);
        total[j]=part[0]+part[1]+part[2]+part[3];
    }
#endif
    for(;i<m;i++){
        for(int j=0;j<BATCH;j++)
            total[j]+=(static_cast<i64>(matrix[idx(m)*j+i])-32768)*coeff[i];
    }
    for(int j=0;j<BATCH;j++)dest[idx(j)*stride]=double(total[j]+offset);
}

extern "C" int reduce_exact(int n,int m,int width,const u16 *matrix,const i16 *coeff,
                          const i64 *offset,double *cross,int threads,int blocksize) {
    if(n<1||n>1024||m<1||m>10000||width<1||width>100000||
       threads<1||threads>32||blocksize<1||blocksize>12)return 1;
    #pragma omp parallel for schedule(static) num_threads(threads)
    for(int k=0;k<width;k++){
        int q=0;
#define STEP(B) while(blocksize>=B && q+B<=n) { block<B>(matrix+idx(q)*m,coeff+idx(k)*m,m,offset[k],cross+idx(q)*width+k,width);q+=B; }
        STEP(12)
        STEP(8)
        STEP(6)
        STEP(4)
        STEP(2)
        STEP(1)
#undef STEP
    }
    return 0;
}
