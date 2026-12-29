// Exact five-channel unlabelled neighbourhoods with owner exclusion.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
#include <utility>
namespace {
constexpr int V=5, B=32, K=32;
using word=uint64_t;
using Pair=std::pair<float,int>;
inline int hits(const word* a,const word* b){
    int total=0;
    for(int i=0;i<B;i++)total+=__builtin_popcountll(a[i]&b[i]);
    return total;
}
}
extern "C" int neighbours(int n,const word* codes,const int* owner,const int* group,
                          int* neighbour,float* affinity){
    if(n<K+1)return 1;
    std::vector<std::array<int,V>> bits(n);
    for(int i=0;i<n;i++)for(int j=0;j<V;j++){
        auto p=codes+(size_t(i)*V+j)*B;
        bits[i][j]=hits(p,p);
    }
    int invalid=0;
    #pragma omp parallel reduction(+:invalid)
    {
        std::array<std::vector<Pair>,3> heap;
        for(auto &v:heap)v.reserve(n);
        #pragma omp for schedule(static)
        for(int i=0;i<n;i++){
            for(auto &v:heap)v.clear();
            const word* p=codes+size_t(i)*V*B;
            for(int t=0;t<n;t++){
                if(owner[i]==owner[t])continue;
                const word* z=codes+size_t(t)*V*B;
                float mean=0,low=1,high=0,first=0;
                for(int j=0;j<V;j++){
                    const int h=hits(p+j*B,z+j*B);
                    const float sim=float(h)/std::max(1,bits[i][j]+bits[t][j]-h);
                    mean+=sim*.2f;low=std::min(low,sim);high=std::max(high,sim);
                    if(!j)first=sim;
                }
                float s=.70f*mean+.16f*low+.14f*high;
                heap[0].emplace_back(-s,t);
                heap[1].emplace_back(-first,t);
                if(group[i]==group[t])heap[2].emplace_back(-s,t);
            }
            for(int j=0;j<3;j++){
                auto &v=heap[j];
                if(int(v.size())<K){invalid++;continue;}
                std::partial_sort(v.begin(),v.begin()+K,v.end());
                for(int k=0;k<K;k++){
                    const size_t ix=(size_t(i)*3+j)*K+k;
                    neighbour[ix]=v[k].second;affinity[ix]=-v[k].first;
                }
            }
        }
    }
    return invalid;
}
