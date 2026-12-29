// Exact conditional assignment of mutually exclusive report categories.
// No molecule identity or chemistry is used here. For each slate the
// coefficient [u^a v^w] of product_i(1 + h_i u + k_i v) normalizes
// choices with a recorded active and w recorded weak events. Forward
// polynomial coefficients and reverse-mode adjoints yield every marginal.
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstdint>
#include <omp.h>
#ifdef _WIN32
#define OUT extern "C" __declspec(dllexport)
#else
#define OUT extern "C"
#endif
namespace {
using Real = double;
struct Scratch {
 std::vector<Real> f,b1,b2;
 Real alpha[72],beta[72];
};
int conditional(int n,int a,int w,const double *x,double *p,double &logz,Scratch &s) {
 const int stride=w+1,dim=(a+1)*stride,kmax=dim-1;
 if(n<1||n>72||a<0||w<0||a+w>n||a+w>32)return 1;
 if(a+w==0){logz=0.;std::fill(p,p+2*n,0.);return 0;}
 Real ma=x[0],mb=x[1];
 for(int i=0;i<n;i++){
  ma=std::max(ma,x[2*i]);mb=std::max(mb,x[2*i+1]);
 }
 Real za=0.,zb=0.;
 for(int i=0;i<n;i++){
  za+=(s.alpha[i]=a?std::exp(x[2*i]-ma):0.);
  zb+=(s.beta[i]=w?std::exp(x[2*i+1]-mb):0.);
 }
 // Removing a constant per class cannot alter a conditional probability.
 // Scale class weights to sum to their respective observed cardinalities.
 const Real ha=a?a/za:0.,hb=w?w/zb:0.;
 for(int i=0;i<n;i++){s.alpha[i]*=ha;s.beta[i]*=hb;}
 s.f.assign((n+1)*dim,0.);s.b1.assign(dim,0.);s.b2.assign(dim,0.);
 s.f[0]=1.;
 for(int i=0;i<n;i++){
  const Real *prev=s.f.data()+i*dim;
  Real *out=s.f.data()+(i+1)*dim;
  for(int j=0;j<=a;j++)for(int t=0;t<=w;t++){
   const int r=j*stride+t;
   out[r]=prev[r]+(j?s.alpha[i]*prev[r-stride]:0.)+(t?s.beta[i]*prev[r-1]:0.);
  }
 }
 const Real z=s.f[n*dim+kmax];
 if(z<1.e-240||!std::isfinite(z))return 2;
 logz=std::log(z)+(a?a*(ma-std::log(ha)):0.)+(w?w*(mb-std::log(hb)):0.);
 s.b1[kmax]=1.;
 Real ca=0.,cw=0.;
 for(int i=n-1;i>=0;i--){
  const Real *prev=s.f.data()+i*dim;
  Real u=0.,v=0.;
  for(int j=0;j<=a;j++)for(int t=0;t<=w;t++){
   const int r=j*stride+t;
   const Real la=(j<a?s.alpha[i]*s.b1[r+stride]:0.);
   const Real lb=(t<w?s.beta[i]*s.b1[r+1]:0.);
   s.b2[r]=s.b1[r]+la+lb;
   u+=prev[r]*la;
   v+=prev[r]*lb;
  }
  u/=z;v/=z;
  if(!std::isfinite(u+v)||u<-1.e-10||v<-1.e-10||u+v>1.+1.e-9)return 3;
  p[2*i]=std::min(1.,u);p[2*i+1]=std::min(1.,v);
  ca+=u;cw+=v;
  s.b1.swap(s.b2);
 }
 if(std::abs(ca-a)>1.e-8||std::abs(cw-w)>1.e-8||std::abs(s.b1[0]/z-1.)>1.e-8)return 4;
 return 0;
}
}
OUT int observed_sets(int n,int rows,int threads,const int32_t *start,const int32_t *cases,
   const double *scores,double *marginals,double *logZ) {
 if(n<=0||threads<=0||threads>96||start[0]!=0||start[n]!=rows)return 6;
 int status=0;
 #pragma omp parallel num_threads(threads) reduction(max:status)
 {
  Scratch scratch;
  #pragma omp for schedule(static)
  for(int q=0;q<n;q++){
   const int i=start[q],m=start[q+1]-i;
   if(i<0||i+m>rows||m<1||m>72){status=7;continue;}
   int flag=conditional(m,cases[2*q],cases[2*q+1],scores+2*i,marginals+2*i,logZ[q],scratch);
   status=std::max(status,flag);
  }
 }
 return status;
}
