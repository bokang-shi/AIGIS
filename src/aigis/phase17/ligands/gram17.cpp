// Exact binary Dice Gram matrix for the local kernel model.
// x[B,m,5,256] packed bytes. Output G[B,m,m]. No global state.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#if defined(__AVX512VPOPCNTDQ__)
#include <immintrin.h>
#endif
#if defined(_WIN32)
#define GP_EXPORT __declspec(dllexport)
#else
#define GP_EXPORT
#endif
using Word=std::uint64_t;
static inline int intersect(const Word* __restrict a,const Word* __restrict b){
#if defined(__AVX512VPOPCNTDQ__)
    __m512i sum=_mm512_setzero_si512();
    for(int j=0;j<32;j+=8) {
        __m512i bits=_mm512_and_si512(_mm512_loadu_si512(a+j),_mm512_loadu_si512(b+j));
        sum=_mm512_add_epi64(sum,_mm512_popcnt_epi64(bits));
    }
    return int(_mm512_reduce_add_epi64(sum));
#else
    int tally=0;
    for(int j=0;j<32;++j) tally+=__builtin_popcountll(a[j]&b[j]);
    return tally;
#endif
}
extern "C" GP_EXPORT int gram17(const Word* x,float* result,int batch,int m,int threads){
    if(batch<=0 || m<=0 || m>512 || threads<1) return -1;
#pragma omp parallel for schedule(static) num_threads(threads)
    for(int n=0;n<batch;n++){
        const Word* a=x+std::int64_t(n)*m*160;
        float* out=result+std::int64_t(n)*m*m;
        int size[512*5];
        for(int i=0;i<5*m;i++) size[i]=intersect(a+32*i,a+32*i);
        for(int i=0;i<m;++i) {
            for(int j=0;j<=i;++j){
                float total=0;
                for(int v=0;v<5;++v) {
                    int weight=size[5*i+v]+size[5*j+v];
                    if(weight) total+=2.f*intersect(a+160*i+32*v,a+160*j+32*v)/float(weight);
                }
                out[i*m+j]=out[j*m+i]=total*.2f;
            }
        }
    }
    return 0;
}
