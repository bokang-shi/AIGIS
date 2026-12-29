// Fix analogue opportunities for every atom, ring, geometry and connectivity treatment.
#include <algorithm>
#include <vector>
#include <cstdint>
#include <cmath>
#include <omp.h>

namespace {
using U = uint64_t;
using J = int16_t;

inline int sim(const U *x,const J *nx,const U *y,const J *ny){
  double sum=0.;
  for(int v=0;v<5;++v) {
    int common=0;
    for(int j=32*v;j<32*(v+1);++j)common+=__builtin_popcountll(x[j]&y[j]);
    int either=std::max(1,nx[v]+ny[v]-common);
    sum+=(v?11.:56.)*common/either;
  }
  return int(std::floor(sum*655.35+.5));
}
struct Best {
  int s=-1,id=-1;
  bool greater(Best b)const{return s>b.s||(s==b.s&&id<b.id);}
};
}
extern "C" int tree_retrieve(int n,int nq,int t,int threads,
  const U* x,const J* nx,const int* ptr,const int* who,const int* alias,
  const U* y,const J* ny,const int* start,const J* target,int *indices,uint16_t* strength){
  if(n<=0||nq<=0||t<=0||threads<1||ptr[0]!=0||start[0]!=0)return 10;
  for(int j=0;j<ptr[2*t];++j)if(who[j]<0||who[j]>=n)return 11;
  for(int j=0;j<start[nq];++j)if(target[j]<0||target[j]>=t)return 12;
  #pragma omp parallel num_threads(threads)
  {
    std::vector<int> memo(n),stamp(n,-1);
    #pragma omp for schedule(dynamic,8)
    for(int q=0;q<nq;++q){
      for(int k=start[q];k<start[q+1];++k){
        for(int sign=0;sign<2;++sign){
          const int role=target[k]*2+sign;
          Best a,b;
          int cursor=ptr[role],stop=ptr[role+1];
          while(cursor<stop){
            Best c;
            const int key=alias[cursor];
            do {
              int id=who[cursor++];
              if(stamp[id]!=q){
                stamp[id]=q;
                memo[id]=sim(x+160*id,nx+5*id,y+160*q,ny+5*q);
              }
              Best d{memo[id],id};
              if(d.greater(c))c=d;
            }while(cursor<stop&&alias[cursor]==key);
            if(c.greater(a)){b=a;a=c;}
            else if(c.greater(b))b=c;
          }
          int off=k*4+2*sign;
          indices[off]=a.id;indices[off+1]=b.id;
          strength[off]=std::max(0,a.s);strength[off+1]=std::max(0,b.s);
        }
      }
    }
  }
  return 0;
}
