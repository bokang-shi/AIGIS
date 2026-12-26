// Exact marginal utility over up to twelve offered addresses.
// For a prefix S, W(S) is the total singleton and unordered pair mass.
// The score at an editable rank r is [W(S+j)-W(S)]/r.
// Summation by parts gives [1/r_j-1/r_(j+1)] W(S_j), using 1/r_last last.
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <limits>
#include <omp.h>
extern "C" int prefix_order(int n,int stride,int out_width,int threads,
 const int32_t* count,const int32_t* target,const double* singleton,
 const double* pair,const int32_t* locations,int32_t* choice,double* utility){
 if(n<=0 || stride<1 || stride>12 || out_width<1 || out_width>10 || threads<1)return 1;
 int bad=0;
 #pragma omp parallel num_threads(threads) reduction(+:bad)
 {
  double value[4096],score[4096],weight[11];int incoming[4096];
  #pragma omp for schedule(static)
  for(int r=0;r<n;++r){
   const int l=count[r],width=target[r];
   if(width>l || width>out_width || l>stride || width<0){++bad;continue;}
   const auto* a=singleton+stride*r;
   const auto* b=pair+stride*stride*r;
   auto* result=choice+out_width*r;
   const auto* slots=locations+out_width*r;
   std::fill_n(result,out_width,-1);
   utility[r]=0.;
   if(!width)continue;
   for(int j=0;j<width;++j){
    if(slots[j]<1 || slots[j]>10 || (j>0 && slots[j]<=slots[j-1])) ++bad;
    weight[j+1]=1./slots[j]-(j+1==width?0.:1./slots[j+1]);
   }
   value[0]=score[0]=0.;incoming[0]=-1;
   int best=0;
   double optimum=-std::numeric_limits<double>::infinity();
   for(unsigned mask=1;mask<(1u<<l);++mask){
    const auto length=__builtin_popcount(mask);
    if(length>width)continue;
    unsigned tail=mask&(mask-1);
    const int h=__builtin_ctz(mask);
    double gain=a[h];
    for(unsigned bits=tail;bits;bits&=bits-1)gain+=b[h*stride+__builtin_ctz(bits)];
    value[mask]=value[tail]+gain;
    double high=-std::numeric_limits<double>::infinity();int member=-1;
    for(unsigned bits=mask;bits;bits&=bits-1){
     const int j=__builtin_ctz(bits);
     const double prev=score[mask^(1u<<j)];
     // Preserve original list order under an exact tie.
     if(prev>=high){high=prev;member=j;}
    }
    score[mask]=high+weight[length]*value[mask];incoming[mask]=member;
    if(length==width && score[mask]>optimum){
     optimum=score[mask];best=static_cast<int>(mask);
    }
   }
   if(!std::isfinite(optimum)||best==0){++bad;continue;}
   utility[r]=optimum;
   for(int i=width-1;i>=0;--i){
    const int j=incoming[best];
    if(j<0 || j>=l){++bad;break;}
    result[i]=j;best^=1<<j;
   }
  }
 }
 return bad;
}
