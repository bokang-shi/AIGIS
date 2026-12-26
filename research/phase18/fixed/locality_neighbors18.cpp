// Exact mean Tanimoto over the five frozen 2048-bit views.
// Chemistry and source groups are the only inputs. No scores or labels.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>
#include <omp.h>
#if defined(_WIN32)
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
namespace {
inline int bits(uint64_t x){return __builtin_popcountll(x);}
constexpr int V=5,W=32;
struct Item{int score,idx;};
inline bool before(const Item& a,const Item& b){
 return a.score>b.score || (a.score==b.score&&a.idx<b.idx);
}
}
extern "C" EXPORT int locality(int n,int a,int b,int k,int cap,int threads,
 const uint8_t* raw,const int32_t* group,const int32_t* donors,const int32_t* negative,
 const int32_t* query,int16_t* out,uint16_t* weight){
 if(n<1||n>32767||a<=k||b<=0||k<1||cap<1||threads<1)return 1;
 for(int i=0;i<a;i++){
  if(donors[i]<0||donors[i]>=n||negative[i]<0||negative[i]>=n)return 2;
 }
 for(int i=0;i<b;i++)if(query[i]<0||query[i]>=n)return 3;
 std::vector<uint64_t> packed(size_t(n)*V*W);
 std::memcpy(packed.data(),raw,packed.size()*8);
 std::vector<int> count(size_t(n)*V,0);
 for(int i=0;i<n*V;i++)for(int j=0;j<W;j++)count[i]+=bits(packed[i*W+j]);
 int failures=0;
 #pragma omp parallel num_threads(threads) reduction(+:failures)
 {
  std::vector<Item> pool;pool.reserve(a);
  std::vector<int> used(k);
  #pragma omp for schedule(dynamic,16)
  for(int i=0;i<b;i++){
   int q=query[i];const uint64_t* x=packed.data()+q*V*W;
   pool.clear();
   for(int t=0;t<a;t++){
    int d=donors[t];
    if(group[d]==group[q]||group[negative[t]]==group[q])continue;
    const uint64_t* y=packed.data()+d*V*W;
    double sim=0.;
    for(int v=0;v<V;v++){
     int both=0;
     for(int j=0;j<W;j++)both+=bits(x[v*W+j]&y[v*W+j]);
     int available=count[q*V+v]+count[d*V+v]-both;
     if(available)sim+=double(both)/available;
    }
    pool.push_back({int(std::floor(sim*(65535./V)+.5)),d});
   }
   int end=std::min(int(pool.size()),4*k),admitted=0,at=0;
   while(admitted<k&&at<int(pool.size())){
    std::partial_sort(pool.begin()+at,pool.begin()+end,pool.end(),before);
    for(;at<end&&admitted<k;at++){
     auto p=pool[at];int g=group[p.idx],seen=0;
     for(int j=0;j<admitted;j++)seen+=used[j]==g;
     if(seen>=cap)continue;
     used[admitted]=g;
     out[i*k+admitted]=int16_t(p.idx);
     weight[i*k+admitted]=uint16_t(p.score);
     admitted++;
    }
    end=std::min(int(pool.size()),end+4*k);
   }
   failures+=admitted!=k;
  }
 }
 return failures?4:0;
}
