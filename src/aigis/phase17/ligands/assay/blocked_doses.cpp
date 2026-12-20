// Exact molecular response profiles over every measured donor of each candidate.
// A single target query can be scored without knowing any other candidates.
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstdint>
#if defined(__AVX512VPOPCNTDQ__)
#include <immintrin.h>
#endif
#if defined(_WIN32)
#define DOSE_EXPORT __declspec(dllexport)
#else
#define DOSE_EXPORT
#endif

using DoseWord=std::uint64_t;
static inline int overlap(const DoseWord* a,const DoseWord* b) {
#if defined(__AVX512VPOPCNTDQ__)
    __m512i sum=_mm512_setzero_si512();
    for(int j=0;j<32;j+=8) {
        __m512i x=_mm512_and_si512(_mm512_loadu_si512(a+j),_mm512_loadu_si512(b+j));
        sum=_mm512_add_epi64(sum,_mm512_popcnt_epi64(x));
    }
    return static_cast<int>(_mm512_reduce_add_epi64(sum));
#else
    int count=0;
    for(int j=0;j<32;++j)count+=__builtin_popcountll(a[j]&b[j]);
    return count;
#endif
}

extern "C" DOSE_EXPORT int blocked_doses(int n,int classes,int workers,int nref,
    const DoseWord* reference,const std::uint16_t* length,const std::int32_t* pointer,
    const std::uint32_t* owner,const std::uint16_t* bits,
    const DoseWord* query,const std::int32_t* molecules,const std::int32_t* targets,
    const std::int32_t* ban_offset,const std::int32_t* ban_id,float* out) {
    if(n<0 || classes<=0 || classes>15 || workers<1 || !out)return 1;
    if(nref<0 || (nref>0 && (!ban_offset || !ban_id)))return 2;
    const int depth=6*classes*3;
#pragma omp parallel num_threads(workers)
    {
    std::vector<int> marker(nref,-1);
    int previous=-1;
#pragma omp for schedule(dynamic,64)
    for(int cell=0;cell<n;++cell) {
        int row_id=molecules[cell];
        if(nref && row_id!=previous){
            for(int b=ban_offset[row_id];b<ban_offset[row_id+1];++b){
                marker[ban_id[b]]=row_id;
            }
            previous=row_id;
        }
        auto q=query+160LL*row_id;
        int target=targets[cell];
        int lengths[5];
        for(int v=0;v<5;++v)lengths[v]=overlap(q+32*v,q+32*v);
        double block[6*15*3]={};
        for(int j=pointer[target];j<pointer[target+1];++j){
            const unsigned d=owner[j];
            if(nref && marker[d]==row_id)continue;
            const auto p=reference+160LL*d;
            const auto count=length+5LL*d;
            double dice[6]={};
            for(int v=0;v<5;v++){
                const int total=count[v]+lengths[v];
                dice[v]=total?2.*overlap(q+32*v,p+32*v)/total:0.;
                dice[5]+=dice[v]*.2;
            }
            for(int v=0;v<6;++v){
                const double s=dice[v];
                const double fourth=s*s*s*s;
                const double eighth=fourth*fourth;
                const double deep=eighth*eighth*eighth;
                for(unsigned m=bits[j];m;m&=m-1){
                    const auto idx=(v*classes+__builtin_ctz(m))*3;
                    block[idx]=std::max(block[idx],s);
                    block[idx+1]+=eighth;
                    block[idx+2]+=deep;
                }
            }
        }
        auto row=out+static_cast<std::int64_t>(cell)*depth;
        for(int i=0;i<depth;++i)row[i]=static_cast<float>(block[i]);
    }
    }
    return 0;
}

extern "C" DOSE_EXPORT int all_doses(int n,int classes,int workers,
    const DoseWord* reference,const std::uint16_t* length,const std::int32_t* pointer,
    const std::uint32_t* owner,const std::uint16_t* bits,
    const DoseWord* query,const std::int32_t* molecules,const std::int32_t* targets,
    float* out){
    return blocked_doses(n,classes,workers,0,reference,length,pointer,owner,bits,
                         query,molecules,targets,nullptr,nullptr,out);
}
