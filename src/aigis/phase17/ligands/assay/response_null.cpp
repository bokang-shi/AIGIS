// Conditional moments under random attachment of response labels to eligible ligands.
#include <functional>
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

static inline void maximum(const double* sorted,int n,int m,double &mean,double &variance) {
    if(m==n){mean=sorted[0];variance=0.;return;}
    double tail=1.,a=0.,b=0.;
    for(int j=0;j<=n-m && tail>1.e-14;++j){
        const double p=tail*m/(n-j);
        const double x=sorted[j];
        a+=p*x;b+=p*x*x;
        tail-=p;
    }
    mean=a;variance=std::max(b-a*a,0.);
}

static inline void subset(double sum,double square,int n,int m,double& mean,double& variance){
    double mu=sum/n;
    mean=m*mu;
    variance=m==n?0.:m*(double(n-m)/(n-1))*std::max(0.,square/n-mu*mu);
}

extern "C" DOSE_EXPORT int response_null(int n,int labels,int workers,int nref,
    const DoseWord* reference,const std::uint16_t* length,const std::int32_t* pointer,
    const std::uint32_t* owner,const std::uint16_t* bits,
    const DoseWord* query,const std::int32_t* molecules,const std::int32_t* targets,
    const std::int32_t* ban_offset,const std::int32_t* ban_id,double* out) {
    if(n<0 || labels<=0 || labels>15 || workers<1 || !out)return 1;
    if(nref<=0 || !ban_offset || !ban_id)return 2;
    const int depth=6*labels*3;
#pragma omp parallel num_threads(workers)
    {
    std::vector<int> marker(nref,-1);
    std::vector<double> sims;
    int previous=-1;
#pragma omp for schedule(dynamic,32)
    for(int cell=0;cell<n;++cell) {
        int row_id=molecules[cell];
        if(row_id!=previous){
            for(int b=ban_offset[row_id];b<ban_offset[row_id+1];++b)marker[ban_id[b]]=row_id;
            previous=row_id;
        }
        auto q=query+160LL*row_id;
        int target=targets[cell];
        int lengths[5];
        for(int v=0;v<5;++v)lengths[v]=overlap(q+32*v,q+32*v);
        auto mean=out+static_cast<std::int64_t>(cell)*(2*depth+labels);
        auto variance=mean+depth;
        auto counts=variance+depth;
        std::fill(mean,counts+labels,0.);
        int width=pointer[target+1]-pointer[target];
        if(width<=0)continue;
        int used=0;
        bool intermediate=false;
        sims.resize(6LL*width);
        for(int j=pointer[target];j<pointer[target+1];++j){
            const unsigned d=owner[j];
            if(marker[d]==row_id)continue;
            for(unsigned m=bits[j];m;m&=m-1)counts[__builtin_ctz(m)]+=1.;
            const auto p=reference+160LL*d;
            const auto count=length+5LL*d;
            double combined=0.;
            for(int v=0;v<5;v++){
                const int total=count[v]+lengths[v];
                const double s=total?2.*overlap(q+32*v,p+32*v)/total:0.;
                sims[v*width+used]=s;
                combined+=.2*s;
            }
            sims[5*width+used]=combined;
            ++used;
        }
        if(!used)continue;
        for(int c=0;c<labels;c++)intermediate|=(counts[c]>.0 && counts[c]<used);
        for(int v=0;v<6;++v){
            auto vals=sims.data()+static_cast<std::int64_t>(v)*width;
            double sum=0.,ss=0.,total24=0.,square24=0.;
            for(int j=0;j<used;++j){
                const double z=vals[j];
                const double fourth=z*z*z*z;
                const double x=fourth*fourth;
                const double y=x*x*x;
                sum+=x;ss+=x*x;total24+=y;square24+=y*y;
            }
            if(intermediate)std::sort(vals,vals+used,std::greater<double>());
            else std::iter_swap(vals,std::max_element(vals,vals+used));
            for(int c=0;c<labels;c++){
                const int m=static_cast<int>(counts[c]);
                if(!m)continue;
                const int i=(v*labels+c)*3;
                maximum(vals,used,m,mean[i],variance[i]);
                subset(sum,ss,used,m,mean[i+1],variance[i+1]);
                subset(total24,square24,used,m,mean[i+2],variance[i+2]);
            }
        }
    }
    }
    return 0;
}
