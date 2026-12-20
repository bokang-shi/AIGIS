#include <functional>
#include <cstddef>
#ifdef _WIN32
#define CATALOGUE_API __declspec(dllexport)
#else
#define CATALOGUE_API __attribute__((visibility("default")))
#endif
// Multi-view Dice nearest-neighbour and full-catalogue scan.
// Outside the vectorised kernel compile the same interface with a scalar fallback.
#include <algorithm>
#include <vector>
#include <utility>
#include <cmath>
#include <cstdint>
#ifdef __AVX512VPOPCNTDQ__
#include <immintrin.h>
#endif
using U = uint64_t;
using Pair = std::pair<float,int>;
static constexpr int Q=32, R=256;
#ifdef __AVX512VPOPCNTDQ__
static inline __m512 sum16(__m512i a,__m512i b) {
 return _mm512_cvtepi32_ps(_mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi64_epi32(a)),_mm512_cvtepi64_epi32(b),1));
}
#endif
static inline void sub(int n,const U *v,const U *y,const float *c,int f,int m,int stride,float *buf,int dice){
 // Reference rows are arranged in groups of 16, each of 32 words by 16 lanes.
 const int dn=m*32;
 for(int q=0;q<Q;q+=4){
  const U *p=v+q*dn;
  for(int j=0;j<n;j+=16){
   const U *a=y+j*32;
#ifdef __AVX512VPOPCNTDQ__
   __m512i lo[4],hi[4];
   for(int w=0;w<4;w++)lo[w]=hi[w]=_mm512_setzero_si512();
   for(int k=0;k<32;k++){
    __m512i u=_mm512_loadu_si512(a+k*16),b=_mm512_loadu_si512(a+k*16+8);
    for(int h=0;h<4;h++){
     __m512i z=_mm512_set1_epi64(p[h*dn+k]);
     lo[h]=_mm512_add_epi64(lo[h],_mm512_popcnt_epi64(_mm512_and_si512(z,u)));
     hi[h]=_mm512_add_epi64(hi[h],_mm512_popcnt_epi64(_mm512_and_si512(z,b)));
    }
   }
   for(int h=0;h<4;h++){
    __m512 num=sum16(lo[h],hi[h]);
    __m512 den=_mm512_loadu_ps(c+j);
    float *r=buf+(q+h)*stride+j;
    __m512 tot=_mm512_add_ps(den,_mm512_set1_ps(r[R-j]));
    if(!dice)tot=_mm512_sub_ps(tot,num);else num=_mm512_add_ps(num,num);
    __m512 t=_mm512_div_ps(num,_mm512_max_ps(tot,_mm512_set1_ps(1.f)));
    _mm512_storeu_ps(r,t);
   }
#else
   for(int h=0;h<4;h++){
    float *r=buf+(q+h)*stride+j;
    for(int t=0;t<16;t++){
     int num=0;
     for(int k=0;k<32;k++)num+=__builtin_popcountll(a[k*16+t]&p[h*dn+k]);
     r[t]=(dice?2*num:num)/std::max(1.f,c[j+t]+r[R-j]-(dice?0.f:(float)num));
    }
   }
#endif
  }
 }
}
static void collect(int n,const float *s,int j, Pair *heap,int k,int &used){
 float threshold=used==k?heap[0].first:-1.f;
 for(int r=0;r<n;r++)if(s[r]>threshold){
  if(used==k){std::pop_heap(heap,heap+k,std::greater<Pair>());--used;}
  heap[used++]={s[r],-(j+r)};
  std::push_heap(heap,heap+used,std::greater<Pair>());
  if(used==k)threshold=heap[0].first;
 }
}
extern "C" CATALOGUE_API int neighbours(const U *query,const U *ref,const float *qc,const float *rc,
 int nq,int nr,int m,int k,int nt,int each,int dice,int *ix,float *scores) {
 if(nr<k||!k||nt<1||!m)return 1;
 const int stride=R+16;
 const int count=(nr+15)/16*16;
 const int planes=each?m+1:1;
 #pragma omp parallel for schedule(static) num_threads(nt)
 for(int g=0;g<nq;g+=Q){
  int nq0=std::min(Q,nq-g);
  std::vector<float> b(Q*stride),total(Q*R);
  std::vector<Pair> heap(Q*planes*k);
  std::vector<int> seen(Q*planes,0);
  for(int j=0;j<nr;j+=R){
   int n=std::min(R,nr-j);
   for(int f=0;f<m;f++){
    for(int q=0;q<Q;q++)b[q*stride+R]=qc[(g+q)*m+f];
    sub(n,query+g*m*32+f*32,ref+((size_t)f*count+j)*32,rc+(size_t)f*count+j,f,m,stride,b.data(),dice);
    for(int q=0;q<nq0;q++){
     float *p=b.data()+q*stride;
     if(each && (each==1 || f==0)){
      int loc=q*planes+f;
      collect(n,p,j,heap.data()+loc*k,k,seen[loc]);
     }
     float *t=total.data()+q*R;
     if(f==0)std::copy(p,p+n,t);else for(int x=0;x<n;x++)t[x]+=p[x];
    }
   }
   for(int q=0;q<nq0;q++){
    int loc=q*planes+planes-1;
    collect(n,total.data()+q*R,j,heap.data()+loc*k,k,seen[loc]);
   }
  }
  for(int a=0;a<nq0*planes;a++){
   Pair *l=heap.data()+a*k;
   std::sort(l,l+k,std::greater<Pair>());
   for(int z=0;z<k;z++){
    size_t pos=((size_t)g*planes+a)*k+z;
    ix[pos]=-l[z].second;
    scores[pos]=a%planes!=planes-1?l[z].first:(dice?l[z].first*(1.f/m):l[z].first/m);
   }
  }
 }
 return 0;
}



// One complete scan, grouped by compound for speed, retaining evidence at every target.
extern "C" CATALOGUE_API int catalogue(const U *query,const U *ref,const float *qc,const float *rc,
 int nq,int nr,int m,int targets,int nt,const int *ptr,const int *label,float *result) {
 if(nr<1||nq<1||nt<1||m!=5)return 1;
 const int stride=R+16;
 const int count=(nr+15)/16*16;
 constexpr int A=16;
 #pragma omp parallel for schedule(static) num_threads(nt)
 for(int g=0;g<nq;g+=Q){
  int nq0=std::min(Q,nq-g);
  std::vector<float> b(Q*stride),total(Q*R),mg(Q*R);
  for(int j=0;j<nr;j+=R){
   int n=std::min(R,nr-j);
   for(int f=0;f<m;f++){
    for(int q=0;q<Q;q++)b[q*stride+R]=qc[(g+q)*m+f];
    sub(n,query+g*m*32+f*32,ref+((size_t)f*count+j)*32,rc+(size_t)f*count+j,f,m,stride,b.data(),1);
    for(int q=0;q<nq0;q++){
     float *p=b.data()+q*stride,*t=total.data()+q*R;
     if(f==0){std::copy(p,p+n,t);std::copy(p,p+n,mg.data()+q*R);}
     else for(int x=0;x<n;x++)t[x]+=p[x];
    }
   }
   for(int q=0;q<nq0;q++){
    float *row=result+size_t(g+q)*targets*A;
    for(int x=0;x<n;x++){
     int i=j+x,d=ptr[i+1]-ptr[i];
     if(!d)continue;
     float a=total[q*R+x]*.2f,mor=mg[q*R+x],a2=a*a,a4=a2*a2,a8=a4*a4,a16=a8*a8,m4=mor*mor*mor*mor;
     float g16=a16/d,soft=a8/d,m8=m4*m4;
     for(int l=ptr[i];l<ptr[i+1];l++){
      float *o=row+A*label[l];
      if(a>o[0]){o[1]=o[0];o[0]=a;o[12]=float(d);o[13]=float(i+1);}
      else if(a>o[1])o[1]=a;
      o[2]=std::max(o[2],mor);
      o[3]=std::max(o[3],(5*a-mor)*.25f);
      if(d>=5)o[4]=std::max(o[4],a);
      if(d<=2)o[5]=std::max(o[5],a);
      o[6]+=a8;o[7]+=a16;o[8]+=a16*a16;o[9]+=g16;
      o[10]+=soft;
      if(d>=5)o[11]+=a16;
      o[14]+=m8;
      o[15]+=m8*m8;
     }
    }
   }
  }
 }
 return 0;
}
