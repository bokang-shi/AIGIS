// Exact five-fingerprint reference search. Uses packed unsigned bytes, no labels.
#include <cstdint>
#include <cstddef>
#include <algorithm>
#include <cmath>
extern "C" int full_study(int nq,int nref,int rows,int workers,
        const uint64_t *queries,const uint64_t *pool,const int64_t *ix,
        const float *factor,float *out) {
    if(nq<1||nref<1||rows<1||workers<1)return 1;
    for(int j=0;j<nref;++j)if(ix[j]<0||ix[j]>=rows)return 2;
    #pragma omp parallel for schedule(static) num_threads(workers)
    for(int j=0;j<nref;++j){
        const uint64_t *b=pool+(size_t)ix[j]*160;
        for(int i=0;i<nq;++i) {
            const uint64_t *a=queries+(size_t)i*160;
            float accum=0.f;
            for(int k=0;k<5;++k) {
                int intersect=0, count=0;
                for(int t=k*32;t<(k+1)*32;++t){
                    intersect+=__builtin_popcountll(a[t]&b[t]);
                    count+=__builtin_popcountll(a[t]|b[t]);
                }
                accum+=factor[k]*(float(intersect)/float(std::max(1,count)));
            }
            out[(size_t)i*nref+j]=accum;
        }
    }
    return 0;
}
