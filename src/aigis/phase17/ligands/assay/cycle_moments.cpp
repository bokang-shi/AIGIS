// Weighted response transfer from historical study blocks.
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

extern "C" DOSE_EXPORT int dose_moments(int n,int width,int workers,int nblocks,
    const DoseWord* reference,const std::uint16_t* length,const std::int32_t* pointer,
    const std::uint32_t* owner,const std::uint32_t* group,const float* values,
    const DoseWord* query,const std::int32_t* molecules,const std::int32_t* targets,
    const std::int32_t* ban_offset,const std::int32_t* ban_id,float* out) {
    if(n<0 || width<=0 || width>64 || workers<1 || !out)return 1;
    if(nblocks<0 || (nblocks>0 && (!ban_offset || !ban_id)))return 2;
    const int depth=width*2;
#pragma omp parallel num_threads(workers)
    {
    std::vector<int> marker(nblocks,-1);
    int previous=-1;
#pragma omp for schedule(dynamic,32)
    for(int cell=0;cell<n;++cell) {
        int row_id=molecules[cell];
        if(nblocks && row_id!=previous){
            for(int b=ban_offset[row_id];b<ban_offset[row_id+1];++b)marker[ban_id[b]]=row_id;
            previous=row_id;
        }
        auto q=query+160LL*row_id;
        int target=targets[cell];
        int lengths[5];
        for(int v=0;v<5;++v)lengths[v]=overlap(q+32*v,q+32*v);
        double block[2*64]={};
        std::uint32_t old=~std::uint32_t(0);
        double shallow=0.,deep=0.;
        for(int j=pointer[target];j<pointer[target+1];++j){
            if(nblocks && marker[group[j]]==row_id)continue;
            const auto d=owner[j];
            if(d!=old){
                const auto p=reference+160LL*d;
                const auto count=length+5LL*d;
                double dice=0.;
                for(int v=0;v<5;v++){
                    const int total=count[v]+lengths[v];
                    if(total)dice+=.4*overlap(q+32*v,p+32*v)/total;
                }
                const double fourth=dice*dice*dice*dice;
                shallow=fourth*fourth;
                deep=shallow*shallow*shallow;
                old=d;
            }
            const auto x=values+static_cast<std::int64_t>(j)*width;
            for(int k=0;k<width;k++){
                block[k]+=shallow*x[k];
                block[k+width]+=deep*x[k];
            }
        }
        auto row=out+static_cast<std::int64_t>(cell)*depth;
        for(int i=0;i<depth;++i)row[i]=static_cast<float>(block[i]);
    }
    }
    return 0;
}
