// Weighted votes over pairs measured in an eligible reference set.
// Every query is transformed independently. No statistics of other queries are read.
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstdint>
#include <omp.h>
extern "C" int fp(int n,int views,int bytes,int thr,const uint8_t *buf,float *out){
 std::vector<int> size(n*views);
 for(int i=0;i<n*views;i++)for(int k=0;k<bytes;k++)size[i]+=__builtin_popcount((unsigned)buf[i*bytes+k]);
 #pragma omp parallel for schedule(dynamic,8) num_threads(thr)
 for(int i=0;i<n;i++){
  for(int j=0;j<=i;j++){
   double u=0;
   for(int t=0;t<views;t++){
    int a=i*views+t,b=j*views+t,s=0;
    auto x=(const uint64_t*)(buf+a*bytes);auto y=(const uint64_t*)(buf+b*bytes);
    for(int k=0;k<bytes/8;k++)s+=__builtin_popcountll(x[k]&y[k]);
    u+=double(s)/std::max(1,size[a]+size[b]-s);
   }
   out[i*n+j]=out[j*n+i]=u/views;
  }
 }
 return 0;
}
struct Stats {
 double w=0,s=0,y=0,d=0,t=0,r=0,a=0;
 void step(double h,const float *row){
  w+=h;s+=h*h;y+=h*row[0];d+=h*row[1];t+=h*row[2];r+=h*row[3];a+=h*row[4];
 }
};
extern "C" int evidence(int batch,int n,int d,int p,int columns,int thr,
 const float *buf,const float *refs,const int *swaps,float *out){
 int bad=0;
 #pragma omp parallel for schedule(static) num_threads(thr) reduction(+:bad)
 for(int b=0;b<batch;b++){
  std::vector<float> a((d+2*p)*n);
  float* row=out+b*columns;int col=0;
  auto put=[&](double v){if(col<columns)row[col++]=float(v);else bad++;};
  // Partner-only attention is compared to an identity-permuted protein control.
  for(int j=0;j<d+2*p;j++){
   const float* h=buf+(b*(d+p)+(j<d+p?j:j-p))*n;
   float* y=a.data()+j*n;
   double s=0,sq=0;
   for(int k=0;k<n;k++){
    double z=h[k];s+=z;sq+=z*z;
   }
   double mean=s/n,inv=1./std::sqrt(std::max(1.e-8,sq/n-mean*mean));
   double hi=-1.e8,lo=-1.e8;
   Stats pool;
   for(int k=0;k<n;k++){
    double z=(h[j<d+p?k:swaps[k]]-mean)*inv;
    if(refs[6*k]>0.5)hi=std::max(hi,z);else lo=std::max(lo,z);
    y[k]=std::exp(float(std::min(6.5,std::max(-6.,z))*.79));
    pool.step(y[k]*refs[k*6+5],refs+6*k);
   }
   put(pool.y/pool.w);put(pool.d/pool.w);put(pool.t/pool.w);put(pool.r/pool.w);
   put(pool.a/pool.w);put(std::log(pool.w*pool.w/pool.s));put(hi-lo);
  }
  for(int t=0;t<2*p;t++){
   const float *v=a.data()+n*(d+t);
   for(int j=0;j<d;j++){
    const float *u=a.data()+n*j;
    Stats s,top;
    double md[2]={0},mp[2]={0},mv[2]={0},m[2]={0},hi[2]={0};
    for(int k=0;k<n;k++){
     const float *r=refs+k*6;
     int z=r[0]>.5;
     double w=r[5],joint=u[k]*v[k];
     s.step(w*joint,r);
     top.step(w*joint*joint,r);
     m[z]+=w;md[z]+=w*u[k];mp[z]+=w*v[k];mv[z]+=w*joint;hi[z]=std::max(hi[z],joint);
    }
    double pos=std::log(m[1]*mv[1]/(md[1]*mp[1]));
    double neg=std::log(m[0]*mv[0]/(md[0]*mp[0]));
    put(s.y/s.w);put(s.d/s.w);put(s.t/s.w);put(s.r/s.w);put(s.a/s.w);
    put(top.y/top.w);put(top.r/top.w);put(top.a/top.w);
    put(pos);put(neg);put(pos-neg);put(std::log(hi[1]/hi[0]));put(std::log(top.w*top.w/top.s));
    put(std::log((m[0]+m[1])*s.w/((md[0]+md[1])*(mp[0]+mp[1]))));
   }
  }
  if(col!=columns)bad++;
 }
 return bad;
}
