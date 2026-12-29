// Channel zero is the full first 24. Channel one is the closest 24 below
// .50. Channel two stores ranks 25-48. Three identity controls draw 24
// distinct peers below .50 while retaining the exact channel-one weights.
// The final two channels change only the affinity cutoff.
#include <random>
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>
#include <cmath>
#include <omp.h>
namespace {
using u64=uint64_t;
constexpr int H=32,V=5,K=24;
using edge=std::pair<float,int>;
inline int count(const u64* a,const u64* b){
    int z=0;
    for(int k=0;k<H;k++)z+=__builtin_popcountll(a[k]&b[k]);
    return z;
}
}
extern "C" int contexts(int n,int size,int threads,const u64* fp,const int32_t* groups,int32_t* out,float* weight){
    std::vector<std::array<int,V>> number(n);
    for(int i=0;i<n;i++)for(int j=0;j<V;j++){
        const u64* a=fp+(size_t(i)*V+j)*H;
        number[i][j]=count(a,a);
    }
    int invalid=0;
    #pragma omp parallel num_threads(threads) reduction(+:invalid)
    {
        std::vector<std::vector<edge>> candidate(size);
        for(int v=0;v<size;v++)candidate[v].reserve(n);
        #pragma omp for schedule(static)
        for(int i=0;i<n;i++){
            for(int v=0;v<size;v++)candidate[v].clear();
            const u64* a=fp+size_t(i)*V*H;
            for(int k=0;k<n;k++)if(k!=i){
                const u64* b=fp+size_t(k)*V*H;
                float total=0.f,lo=1.f,hi=0.f;
                for(int j=0;j<V;j++){
                    int hit=count(a+j*H,b+j*H);
                    float v=float(hit)/std::max(1,number[i][j]+number[k][j]-hit);
                    total+=v;lo=std::min(lo,v);hi=std::max(hi,v);
                }
                float value=.15f*total+.10f*lo+.15f*hi;
                candidate[0].emplace_back(-value,k);
                if(value<.50f)candidate[1].emplace_back(-value,k);
                if(value<.40f)candidate[6].emplace_back(-value,k);
                if(value<.60f)candidate[7].emplace_back(-value,k);
            }
            if(size!=8 || candidate[0].size()<2*K || candidate[6].size()<K){invalid++;continue;}
            for(int v : {0,1,6,7}){
                auto& r=candidate[v];
                std::partial_sort(r.begin(),r.begin()+(v==0?2*K:K),r.end());
                for(int j=0;j<K;j++){
                    size_t p=(size_t(v)*n+i)*K+j;
                    out[p]=r[j].second;weight[p]=-r[j].first;
                    if(v==0){
                        size_t u=(size_t(2)*n+i)*K+j;
                        out[u]=r[j+K].second;weight[u]=-r[j+K].first;
                    }
                }
            }
            for(int v=3;v<=5;v++){
                auto r=candidate[1];
                std::mt19937 rng(3097313u+i*19121u+n*133u+v*337u);
                for(int j=0;j<K;j++){
                    std::uniform_int_distribution<int> draw(j,static_cast<int>(r.size()-1));
                    int selected=draw(rng);
                    std::swap(r[j],r[selected]);
                    size_t p=(size_t(v)*n+i)*K+j;
                    out[p]=r[j].second;weight[p]=-candidate[1][j].first;
                }
            }
        }
    }
    return invalid;
}
