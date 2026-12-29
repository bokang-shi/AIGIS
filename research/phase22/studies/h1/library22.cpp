// Exact five-view Jaccard search. Each connection / primary fingerprint group
// may supply one speaker. Group identifiers and layouts are response-free.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <numeric>
#include <omp.h>
namespace {
constexpr int V=5, WORDS=32, D=32, L=10;
constexpr float w[V]={.46f,.18f,.14f,.12f,.10f};
struct List {
    int n=0;
    int who[D];
    float score[D];
    inline void add(int p,float z) {
        // Candidates stream in row order. Equal scores prefer a smaller row.
        if(n==D&&z<=score[D-1])return;
        int j=std::min(D-1,n);
        while(j>0 && score[j-1]<z){
            who[j]=who[j-1];score[j]=score[j-1];--j;
        }
        who[j]=p;score[j]=z;n=std::min(D,n+1);
    }
};
inline float sim(const uint64_t* __restrict__ buffer,const int32_t* count,int i,int j) {
    const uint64_t *a=buffer+size_t(i)*V*WORDS,*b=buffer+size_t(j)*V*WORDS;
    float ans=0;
    for(int v=0;v<V;v++){
        int total=0;
        #pragma omp simd reduction(+:total)
        for(int k=0;k<WORDS;k++)total+=__builtin_popcountll(a[WORDS*v+k]&b[WORDS*v+k]);
        int denom=std::max(1,count[i*V+v]+count[j*V+v]-total);
        ans+=w[v]*float(total)/denom;
    }
    return ans;
}
}
extern "C" void cluster(int n,int m,int nt,const uint64_t* buffer,const int32_t* count,
    const int32_t* pivots,int32_t* labels,float* top) {
    #pragma omp parallel for num_threads(nt) schedule(dynamic,32)
    for(int q=0;q<n;q++){
        List l;
        for(int i=0;i<m;i++)l.add(i,sim(buffer,count,q,pivots[i]));
        for(int k=0;k<3;k++){labels[q*3+k]=l.who[k];top[q*3+k]=l.score[k];}
    }
}
extern "C" void build(int n,int m,int nt,const uint64_t* buffer,const int32_t* count,
    const int32_t* speakers,const int32_t* eligible,const int32_t* owner,const int32_t* group,
    int32_t* positions,float* similarity) {
    #pragma omp parallel for num_threads(nt) schedule(dynamic,12)
    for(int q=0;q<n;q++){
        if(!eligible[q])continue;
        List lists[L];
        int a=group[q*4],b=group[q*4+1],c=group[q*4+2],d=group[q*4+3];
        for(int t=0;t<m;t++){
            int p=speakers[t];
            if(owner[q]==owner[p])continue;
            float z=sim(buffer,count,q,p);
            lists[0].add(p,z);
            if(group[p*4]!=a)lists[1].add(p,z);
            if((group[p*4+1]>>10)==(b>>10)){
                lists[4].add(p,z);
                if((group[p*4+1]>>7)==(b>>7)){
                    lists[3].add(p,z);
                    if((group[p*4+1]>>4)==(b>>4))lists[2].add(p,z);
                }
            }
            if((group[p*4+2]>>10)==(c>>10)){
                lists[7].add(p,z);
                if((group[p*4+2]>>7)==(c>>7)){
                    lists[6].add(p,z);
                    if((group[p*4+2]>>4)==(c>>4))lists[5].add(p,z);
                }
            }
            if((group[p*4+3]>>6)==(d>>6)){
                lists[9].add(p,z);
                if((group[p*4+3]>>3)==(d>>3))lists[8].add(p,z);
            }
        }
        for(int l=0;l<L;l++)for(int j=0;j<lists[l].n;j++){
            auto idx=(q*L+l)*D+j;
            positions[idx]=lists[l].who[j];
            similarity[idx]=lists[l].score[j];
        }
    }
}
