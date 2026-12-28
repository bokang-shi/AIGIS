// Per-target top twelve on the approved historical registry.
#include "excess20.cpp"
namespace {
constexpr int DEPTH=12;
struct Appearance {
    int j;uint16_t score;uint16_t bits;
    bool operator<(const Appearance&w)const{
        return score>w.score || (score==w.score && j>w.j);
    }
};
inline uint8_t group20(uint16_t x){
    // C/P active, C/P weak, W positive, W weak, registration only, unresolved.
    for(int i=4;i<9;++i) if(x&(1u<<i))return uint8_t(i-3);
    return 6;
}
}
extern "C" int incidence(int n,int m,int width,int threads,
        const uint64_t* query,const uint64_t* bank,const int16_t* cnt,
        const int32_t* at,const int32_t* addr,const uint16_t* role,
        const int32_t* ptr,const int16_t* target,int32_t* profile,uint8_t* features){
    int errors=0;
    #pragma omp parallel num_threads(threads) reduction(+:errors)
    {
        std::vector<int> checked(m,-1);
        std::vector<uint16_t> rank(m);
        std::vector<Appearance> seen;
        #pragma omp for schedule(dynamic,2)
        for(int i=0;i<n;++i){
            const auto* q=query+size_t(i)*160;
            int16_t qc[5];
            for(int v=0;v<5;++v)qc[v]=pop(q+32*v);
            for(int h=ptr[i];h<ptr[i+1];++h){
                int t=target[h];
                if(t<0||t>=width){errors++;continue;}
                seen.clear();
                for(int u=at[t];u<at[t+1];++u){
                    int j=addr[u];
                    if(checked[j]!=i){
                        rank[j]=sim(q,bank+size_t(j)*160,qc,cnt+5*j);
                        checked[j]=i;
                    }
                    seen.push_back({j,rank[j],role[u]});
                }
                int k=std::min(int(seen.size()),DEPTH);
                std::partial_sort(seen.begin(),seen.begin()+k,seen.end());
                for(int t=0;t<k;++t){
                    int j=seen[t].j;
                    size_t r=size_t(h)*DEPTH+t;
                    profile[r]=j;
                    auto* out=features+r*6;
                    out[0]=group20(seen[t].bits);
                    for(int v=0;v<5;++v){
                        int matches=0;
                        const auto* z=bank+size_t(j)*160+v*32;
                        for(int d=0;d<32;++d)matches+=__builtin_popcountll(q[32*v+d]&z[d]);
                        int total=qc[v]+cnt[5*j+v]-matches;
                        out[v+1]=uint8_t(total?(255*matches+total/2)/total:0);
                    }
                }
            }
        }
    }
    return errors;
}

