// Finite-set expected average precision optimizer with immutable slots.
// The recurrence charges each co-active edge once at its later endpoint.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#include <omp.h>
namespace {
constexpr int K=10;
constexpr int MAX=14;
constexpr int LIMIT=(1<<(MAX-1));
struct Workspace {
    std::vector<double> value,edge;
    std::vector<unsigned char> back,changes;
    Workspace(): value(LIMIT),edge(LIMIT*(MAX-1)),back(LIMIT),changes(LIMIT) {}
};

bool better(double x,int shifts,double best,int moves) {
    return (x>best+1.e-13) || (std::abs(x-best)<=1.e-13 && shifts<moves);
}
int optimize(Workspace& w,int width,const uint8_t* lock,const float* utility,
             const float* together,const float* penalty,uint8_t* selected,double* delta) {
    int id[MAX],positions[K],slots=0;
    for(int t=0;t<K;++t){
        selected[t]=(uint8_t)t;
        if(!lock[t]){id[slots]=t;positions[slots]=t;++slots;}
    }
    if(!slots){*delta=0.;return 0;}
    int m=slots;
    for(int t=K;t<width;++t)id[m++]=t;
    if(m>=MAX || !lock[0])return 1;
    const int states=1<<m;
    double cost[K][MAX],pairs[MAX][MAX];
    for(int j=0;j<m;++j){
        for(int k=0;k<m;++k)pairs[j][k]=together[id[j]*width+id[k]];
        w.edge[j]=0.;
        for(int s=0;s<slots;++s){
            const int t=positions[s];
            double part=utility[id[j]]/(t+1.)-penalty[t*width+id[j]];
            for(int k=0;k<K;++k)if(lock[k]){
                part+=together[id[j]*width+k]/(std::max(k,t)+1.);
            }
            cost[s][j]=part;
        }
    }
    w.value[0]=0.;w.changes[0]=0;
    double optimum=-std::numeric_limits<double>::infinity(),identity=0.;
    int final_state=-1,min_changes=K+1;
    for(int mask=1;mask<states;++mask){
        int b=__builtin_popcount((unsigned)mask);
        if(b>slots)continue;
        const int prev=mask&(mask-1),bit=__builtin_ctz((unsigned)mask);
        const int t=positions[b-1];
        if(b<slots){
            double* out=&w.edge[mask*m];
            const double* base=&w.edge[prev*m];
            for(int j=0;j<m;++j)out[j]=base[j]+pairs[bit][j];
        }
        int moves=K+1,last=-1;
        double best=-std::numeric_limits<double>::infinity();
        for(int remaining=mask;remaining;remaining&=remaining-1){
            const int j=__builtin_ctz((unsigned)remaining);
            const int left=mask^(1<<j);
            const double amount=cost[b-1][j]+w.edge[left*m+j]/(t+1.);
            const double score=w.value[left]+amount;
            const int swaps=w.changes[left]+(id[j]!=t);
            if(better(score,swaps,best,moves)){
                best=score;moves=swaps;last=j;
            }
            if(mask==(1<<b)-1 && j==b-1)identity+=amount;
        }
        if(last<0 || !std::isfinite(best))return 2;
        w.value[mask]=best;w.changes[mask]=(uint8_t)moves;w.back[mask]=(uint8_t)last;
        if(b==slots && better(best,moves,optimum,min_changes)){
            optimum=best;final_state=mask;min_changes=moves;
        }
    }
    if(final_state<0 || optimum+1.e-10<identity)return 3;
    for(int b=slots;b>0;--b){
        int last=w.back[final_state];
        if(!(final_state&(1<<last)))return 4;
        selected[positions[b-1]]=(uint8_t)id[last];
        final_state^=1<<last;
    }
    if(final_state)return 5;
    *delta=optimum-identity;
    return 0;
}
}
extern "C" int ap_seal(int n,int width,int workers,const uint8_t* fixed,
   const float* unary,const float* both,const float* toll,uint8_t* order,double* gain){
    if(n<=0 || width<10 || width>14 || workers<1)return 6;
    int failure=0;
    #pragma omp parallel num_threads(workers) reduction(max:failure)
    {
        Workspace w;
        #pragma omp for schedule(dynamic,16)
        for(int i=0;i<n;++i){
            const int rc=optimize(w,width,fixed+K*i,unary+width*i,both+width*width*i,
                toll+K*width*i,order+K*i,gain+i);
            failure=std::max(failure,rc);
        }
    }
    return failure;
}
