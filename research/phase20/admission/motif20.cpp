// Count three-point patterns at heavy-atom graph distances 2..18.
// Distances 2..6 individually and 7-8, 9-10, 11-13, 14-18 together.
#include <algorithm>
#include <array>
#include <cstdint>
#include <utility>
#include <vector>
using namespace std;
namespace {
inline uint64_t mix(uint64_t x){
  x ^= x>>30; x *= UINT64_C(0xbf58476d1ce4e5b9);
  x ^= x>>27; x *= UINT64_C(0x94d049bb133111eb);
  return x^(x>>31);
}
inline int bin(int d){
  if(d<2 || d>18) return 0;
  if(d<=6) return d;
  return 7+(d>8)+(d>10)+(d>13);
}
inline int triplet(uint32_t i,uint32_t j,uint32_t k){
  if(i>j)swap(i,j);
  if(j>k)swap(j,k);
  if(i>j)swap(i,j);
  return int(mix(uint64_t(i)|(uint64_t(j)<<21)|(uint64_t(k)<<42))&65535);
}
constexpr int M=65536;
struct Bag{
  vector<uint32_t> count;
  vector<int> touched;
  Bag():count(M,0){}
  void add(int t){if(++count[t]==1)touched.push_back(t);}
  int put(int width,uint32_t* dest){
    int m=int(touched.size());
    auto first=[&](int a,int b){
      if(count[a]!=count[b])return count[a]>count[b];
      return mix(a+131072)<mix(b+131072);
    };
    if(m>width){
      nth_element(touched.begin(),touched.begin()+width,touched.end(),first);
    }
    int size=min(width,m);
    sort(touched.begin(),touched.begin()+size);
    for(int j=0;j<size;++j){
      const int t=touched[j];
      dest[j]=(min(65535u,count[t])<<16)|uint32_t(t);
    }
    for(int t:touched)count[t]=0;
    touched.clear();
    return m;
  }
};
thread_local Bag bags[3];
}
extern "C" int encode(int n,const uint8_t* dist,const uint16_t* type,int width,uint32_t* out,int32_t* info){
  if(n<1 || n>1024 || width<1 || width>4096)return -1;
  int terms=0;fill(out,out+3*width,0);
  for(int i=0;i<n;++i)for(int j=i+1;j<n;++j){
    const int c=bin(dist[i*n+j]);if(!c)continue;
    for(int k=j+1;k<n;++k){
      const int b=bin(dist[i*n+k]);if(!b)continue;
      const int a=bin(dist[j*n+k]);if(!a)continue;
      ++terms;
      for(int t=0;t<3;++t){
        const uint16_t* v=type+t*n;
        bags[t].add(triplet((v[i]<<4)|a,(v[j]<<4)|b,(v[k]<<4)|c));
      }
    }
  }
  for(int t=0;t<3;++t)info[t]=bags[t].put(width,out+t*width);
  info[3]=terms;
  return 0;
}
