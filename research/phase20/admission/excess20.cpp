// Full profile order. Each query occupies its own row and scratch memory.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <stdint.h>
#include <vector>
#include <omp.h>
namespace {
constexpr int D=11, R=12, F=5, B=65536;
inline int pop(const uint64_t* p){
    int n=0;
    for(int j=0;j<32;j++)n+=__builtin_popcountll(p[j]);
    return n;
}
inline uint16_t sim(const uint64_t* x,const uint64_t* z,const int16_t* xc,const int16_t* zc){
    double score=0;
    for(int k=0;k<F;k++){
        int hits=0;
        for(int j=0;j<32;j++)
            hits+=__builtin_popcountll(x[k*32+j]&z[k*32+j]);
        int total=xc[k]+zc[k]-hits;
        if(total>0)score+=(k==0?2.:1.)*hits/total;
    }
    return uint16_t(std::floor((score*((B-1)/6.))+.5));
}
struct State {
    int count=0;
    int high=0;
    int rank=0;
    int near=0;
    int first[3]={0};
    int nearest[3]={0};
    float peak=0;
};
inline void add(State &s,int p,int m,int rank,int bin){
    int k=++s.count;
    if(k<=3){s.first[k-1]=rank;s.nearest[k-1]=bin;}
    if(rank<=m/100)s.near=k;
    // Ignore expected/excess in the full-width end bin. Compute expected in double.
    double e=p*(double(rank)/m);
    if(k<=e)return;
    float x=float((k-e)*(k-e)/(k+e+1));
    if(x>s.peak){s.peak=x;s.high=k;s.rank=rank;}
}
}
extern "C" void pop20(int n,int threads,const uint64_t* bank,int16_t* out){
    #pragma omp parallel for num_threads(threads) schedule(static)
    for(int i=0;i<n*F;i++)out[i]=pop(bank+32L*i);
}
extern "C" int scan20(int m,int n,int t,int threads,
   const uint64_t* x,const uint64_t* z,const int16_t* zc,
   const int32_t* ptr,const int16_t* tgt,const uint16_t* code,
   const int32_t* decoy,const int32_t* support,float* out){
    int errors=0;
    #pragma omp parallel num_threads(threads) reduction(+:errors)
    {
        std::vector<int> bound(B+1),sorted(m);
        std::vector<uint16_t> idx(m);
        std::vector<State> cell(size_t(t)*R);
        #pragma omp for schedule(static)
        for(int i=0;i<n;i++){
            const uint64_t* q=x+size_t(i)*F*32;
            int16_t xc[F]; for(int k=0;k<F;k++)xc[k]=pop(q+32*k);
            std::fill(bound.begin(),bound.end(),0);
            for(int j=0;j<m;j++){
                uint16_t b=sim(q,z+size_t(j)*F*32,xc,zc+j*F);
                idx[j]=b;
                bound[b]++;
            }
            for(int b=B-1;b>=0;b--)bound[b]+=bound[b+1];
            for(int j=0;j<m;j++)sorted[--bound[idx[j]]]=j;
            std::fill(cell.begin(),cell.end(),State{});
            int end=0;
            for(int b=B-1;b>=0;b--){
                int beg=bound[b];
                end=b?bound[b-1]:m;
                for(int a=beg;a<end;a++){
                    int id=sorted[a];
                    for(int z=ptr[id];z<ptr[id+1];z++){
                        int target=tgt[z];
                        unsigned int bits=code[z];
                        while(bits){
                            int j=__builtin_ctz(bits)*t+target;
                            add(cell[j],support[j],m,end,b);
                            bits&=bits-1;
                        }
                    }
                    int p=decoy[id];
                    for(int z=ptr[p];z<ptr[p+1];z++){
                        int j=(R-1)*t+tgt[z];
                        add(cell[j],support[j],m,end,b);
                    }
                }
            }
            for(int j=0;j<t*R;j++){
                const State &s=cell[j];
                if(s.count!=support[j])errors++;
                float* a=out+(size_t(i)*t*R+j)*D;
                a[0]=float(std::log1p(s.count));
                for(int k=0;k<3;k++){
                    a[1+k]=float(std::log(s.first[k]?s.first[k]:m+1));
                    a[4+k]=float(s.nearest[k]/double(B-1));
                }
                a[7]=std::sqrt(s.peak);
                a[8]=float(std::log1p(s.high));
                a[9]=float(std::log(s.rank?s.rank:m+1));
                a[10]=float(std::log1p(s.near));
            }
        }
    }
    return errors;
}
