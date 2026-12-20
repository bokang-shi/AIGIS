// Streaming development objective for 96 nominees and the independently measured pairs.
// Never used to generate published metrics. The final policy is a length-36 parameter vector.
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstdint>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
constexpr int K=10,M=96,F=16;
static inline float dot(const float* x,const float*w){
 float d=0;
 #pragma omp simd reduction(+:d)
 for(int j=0;j<F;++j)d+=x[j]*w[j];
 return d;
}
API int measure(int m,int n,int views,int nthreads,const float *policy,const float* gate,
 const float* X,const int* off,const int *cls,const float* wt,const signed char* yc,
 const int *poff,const int* pc,const float *pw,const float* pair,double *result){
 if(n<1||m<1||nthreads<1||views<1)return -1;
 #pragma omp parallel for schedule(dynamic,1) num_threads(nthreads)
 for(int i=0;i<m;++i){
  const float* arg=policy+i*(2*F+4);
  double* out=result+i*views*5;
  for(int r=0;r<n;++r){
   float g=1.f/(1.f+std::exp(-arg[0]-gate[3*r]*arg[1]-gate[3*r+1]*arg[2]-gate[3*r+2]*arg[3]));
   float w[F],scores[M];
   for(int j=0;j<F;++j)w[j]=arg[4+j]*(1.f-g)+g*arg[4+j+F];
   for(int p=poff[r];p<poff[r+1];++p){
    float dx=dot(pair+p*F,w);
    out[pc[p]*5+3]+=pw[p]*(dx>0.f?1.:dx==0.f?.5:0.);
   }
   if(off[r]==off[r+1])continue;
   const float *src=X+r*M*F;
   for(int j=0;j<M;++j)scores[j]=dot(src+j*F,w);
   int ord[M];for(int j=0;j<M;++j)ord[j]=j;
   std::partial_sort(ord,ord+K,ord+M,[&](int k,int l){
    return scores[k]>scores[l]||(scores[k]==scores[l]&&k<l);
   });
   for(int p=off[r];p<off[r+1];++p){
    const signed char* v=yc+p*M;
    const float* z=wt+3*p;double ap=0;int npos=0,weak=0;
    for(int k=0;k<K;++k){
     int h=v[ord[k]];
     if(h==1){++npos;ap+=double(npos)/(k+1);}
     if(h<0)++weak;
    }
    double* q=out+5*cls[p];
    q[0]+=ap*z[0];q[1]+=int(v[ord[0]]>0)*z[1];q[2]+=weak*z[2];q[4]+=int(npos>0)*z[1];
   }
  }
 }
 return 0;
}
