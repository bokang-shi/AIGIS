// Exact historical transfer to the pair of competing receptors.
// Inputs ordered by scoring (donor) receptor, each candidate in one row.
// Per-shard donors exclude linked scaffolds and all receiver study aliases.
// A historical chemical reported active at *both* recipients cannot enter
// that pair's competition. It can calibrate its own receptor typicality.
#include <cstdint>
#include <algorithm>
#include <vector>
#include <cmath>
#include <omp.h>
#ifdef _WIN32
#define RUNNER extern "C" __declspec(dllexport)
#else
#define RUNNER extern "C"
#endif
using u64=uint64_t;
using u16=uint16_t;
using u8=uint8_t;
struct F {u64 v[64];};
struct M {int a,b;};
static inline int count(const u64 *x) {
 int out=0;
 for(int j=0;j<32;++j) out+=__builtin_popcountll(x[j]);
 return out;
}
static inline int intersect(const u64 *a,const u64 *b) {
 int out=0;
 for(int j=0;j<32;++j) out+=__builtin_popcountll(a[j]&b[j]);
 return out;
}
static inline M norm(const F &x){return {count(x.v),count(x.v+32)};}
static inline float measure(const F &a,const F &b,M m,M n) {
 const int x=intersect(a.v,b.v),y=intersect(a.v+32,b.v+32);
 return 0.5f*(float(x)/std::max(1,m.a+n.a-x)+float(y)/std::max(1,m.b+n.b-y));
}
static inline u16 compress(float x){
 return u16(1.f+floorf(65534.f*x+.5f)); // zero reserved for absent
}
RUNNER int contest(int targets,int K,int total,int n_queries,
 const F* history,const u8* mask,const int* ptr,const int* donors,const int* samples,
 const int* cptr,const int* source, const F* queries,const int* qptr,
 const int* projected, u16 *rivals,u16 *scored,int64_t* cells){
 if(total<=0 || K<=0|| n_queries<=0 || targets<=0 || K%4)return 1;
 std::vector<M> m(total);
 for(int i=0;i<total;i++)m[i]=norm(history[i]);
 #pragma omp parallel for schedule(dynamic,1) num_threads(2)
 for(int t=0;t<targets;++t){
  int64_t hc=0,qc=0;
  const int lo=ptr[t],hi=ptr[t+1],num=hi-lo;
  if(!num)continue;
  std::vector<F> local(num);
  std::vector<M> sizes(num);
  std::vector<u8> exists(num);
  std::vector<int> recipients[4];
  for(int i=0;i<num;++i) {
   int j=donors[i+lo];local[i]=history[j];sizes[i]=m[j];exists[i]=mask[j];
   for(int k=0;k<4;++k)if(mask[j]&(1u<<k))recipients[k].push_back(i);
  }
  for(int b=cptr[t];b<cptr[t+1];++b){
   const int s=source[b];
   for(int r=0;r<K;++r){
    const int j=samples[s*K+r];if(j<0)continue;
    int k=r%4;
    if(recipients[k].empty())continue;
    if(s!=t && std::binary_search(donors+lo,donors+hi,j))continue;
    auto& fp=history[j];auto sz=m[j];float best=0.f;
    for(int i:recipients[k])best=std::max(best,measure(fp,local[i],sz,sizes[i]));
    hc+=recipients[k].size();
    rivals[b*K+r]=compress(best);
   }
  }
  for(int r=qptr[t];r<qptr[t+1];++r){
   int j=projected[r];
   auto &fp=queries[j];auto sz=norm(fp);
   float best[4]={0,0,0,0};
   for(int i=0;i<num;++i){
    if(!exists[i])continue;
    float s=measure(fp,local[i],sz,sizes[i]);
    for(int k=0;k<4;++k)
     if((exists[i]&(1u<<k)) && best[k]<s)best[k]=s;
   }
   for(int k=0;k<4;++k)if(!recipients[k].empty())scored[r*4+k]=compress(best[k]);
   qc+=num;
  }
  cells[t*2]=hc;
  cells[t*2+1]=qc;
 }
 return 0;
}
