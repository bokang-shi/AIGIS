// Receptor-level sufficient statistics for one eligible reference panel.
// The two views of a query are transformed without access to any other query.
#include <vector>
#include <algorithm>
#include <cmath>
#include <omp.h>
struct agg {
 double s=0, hit=0, square=0, high=-12, low=-12;
 void add(double w, double z,int y) {
  s+=w; hit+=y*w; square+=w*w;
  if(y) high=std::max(high,z); else low=std::max(low,z);
 }
};
extern "C" int conditional(int thr,int nd,int nt,int n,int b,int u,int l,int m,int arms,
 const float *chem,const float *receptors,const int *ql,const int *qt,
 const int *rl,const int *rt,const int *y,const int *count,const int *pos,
 const int *donor,const int *swaps,float *out) {
 if(u<2||n<2||arms<1||arms>2)return 1;
 constexpr int k=11;
 int fail=0;
 #pragma omp parallel for num_threads(thr) reduction(+:fail) schedule(dynamic,8)
 for(int i=0;i<b;i++) {
  std::vector<double> v(l*u*k,0.);
  for(int j=0;j<l;j++) {
   auto src=chem+((long long)j*nd+ql[i])*nd;
   double sm=0,sq=0;
   for(int a=0;a<n;a++){double x=src[rl[a]];sm+=x;sq+=x*x;}
   sm/=n;
   double inv=1/std::sqrt(std::max(1e-8,sq/n-sm*sm));
   std::vector<agg> vec(u);
   for(int a=0;a<n;a++) {
    double z=std::max(-5.,std::min(7.,(src[rl[a]]-sm)*inv));
    vec[rt[a]].add(std::exp(z*.79),z,y[a]);
   }
   for(int h=0;h<u;h++) {
    const auto &a=vec[h];
    double f=pos[h],t=count[h],g=t-f;
    double mu=f/t, prior=(f+.5)/(t+1.);
    double w=a.s/t, ne=a.s*a.s/a.square, delta=a.hit/a.s-mu;
    double *z=&v[(j*u+h)*k];
    z[0]=prior;z[1]=a.hit/a.s;z[2]=delta;
    z[3]=std::log1p(w);z[4]=std::log1p(ne);
    z[5]=delta*std::sqrt(ne+1.);
    // Mixed only. Keep a separate confidence measure to distinguish unavailable contrasts.
    z[6]=(g*f>0)?1.:0.;
    z[7]=(g*f>0)?std::log((a.hit+.7)/(f+.7))-std::log((a.s-a.hit+.7)/(g+.7)):0.;
    z[8]=(g*f>0)?a.high-a.low:0.;
    z[9]=std::log1p(t);
    z[10]=std::log1p(a.s);
   }
  }
  for(int branch=0;branch<arms;branch++)for(int view=0;view<m;view++) {
   auto src=receptors+((long long)view*nt+qt[i])*nt;
   auto refs=branch?swaps:donor;
   double mu=0,sq=0;
   for(int h=0;h<u;h++){double a=src[refs[h]];mu+=a;sq+=a*a;}
   mu/=u;
   double sd=std::sqrt(std::max(1.e-8,sq/u-mu*mu));
   std::vector<double> sum(l*(k+5),0.);
   double total=0,eff=0,maxz=-8.;
   for(int h=0;h<u;h++) {
    double a=std::max(-5.,std::min(7.,(src[refs[h]]-mu)/sd));
    double w=std::exp(a*.935);
    total+=w;eff+=w*w;maxz=std::max(maxz,a);
    for(int j=0;j<l;j++) {
     auto dest=&sum[j*(k+5)];
     const double *z=&v[(j*u+h)*k];
     for(int t=0;t<k;t++)dest[t]+=w*z[t];
     double local=w*std::expm1(z[3]);
     dest[k]+=local;dest[k+1]+=local*z[1];dest[k+2]+=local*z[2];
     dest[k+3]+=local*z[0];dest[k+4]+=local*z[7];
    }
   }
   int cols=3+l*(k+5);
   float *dest=out+((i*arms+branch)*m+view)*cols;
   dest[0]=mu;dest[1]=std::log(total*total/eff);dest[2]=maxz;
   for(int j=0;j<l;j++){
    double *e=&sum[j*(k+5)];float *d=dest+3+j*(k+5);
    for(int t=0;t<k;t++)d[t]=e[t]/total;
    d[k]=std::log(e[k]/total);
    for(int t=k+1;t<k+5;t++)d[t]=e[t]/e[k];
   }
   for(int t=0;t<cols;t++)if(!std::isfinite(dest[t]))fail++;
  }
 }
 return fail;
}
