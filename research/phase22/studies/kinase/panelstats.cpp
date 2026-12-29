// Exact mean under a random ordering inside every tied block. Unknown measurements have -1.
#include <array>
#include <vector>
#include <utility>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <omp.h>
#ifdef _WIN32
#define EXTERN extern "C" __declspec(dllexport)
#else
#define EXTERN extern "C"
#endif
EXTERN int scores8(int n,int p,int nth,const float *z,const int8_t *y,double *a){
 int invalid=0;
 #pragma omp parallel for schedule(static) num_threads(nth) reduction(+:invalid)
 for (int i=0;i<n;i++){
  std::vector<std::pair<float,int>> r; r.reserve(p);
  for(int j=0;j<p;j++){
   int ix=i*p+j;
   if(!std::isfinite(z[ix]))invalid++;
   if(y[ix]>=0)r.emplace_back(-z[ix],y[ix]);
  }
  std::sort(r.begin(),r.end());
  int seen=0,N=int(r.size());double ap=0,part=0,h=0,mrr=0,h1=0,h10=0,auc=0;
  for (int b=0,m;b<N;b+=m) {
   int t=r[b].second;m=1;
   while(b+m<N&&r[b+m].first==r[b].first)t+=r[b+m++].second;
   if(!t)continue;
   double q=(double)t/m,miss=1.;
   if(!b)h1=q;
   // A positive item wins vs all lower-scoring negatives. Ties count half.
   auc+=double(t)*(b-seen+.5*(m-t));
   for(int k=0;k<m;k++){
    double v=q*(seen+1+k*(t-1.)/std::max(1,m-1))/(b+k+1);
    ap+=v;
    if(b+k<10){part+=v;h+=q;}
    if(!seen&&miss>0.) {
     double first=miss*t/(m-k);
     mrr+=first/(b+k+1);if(b+k<10)h10+=first;
     miss*=double(m-t-k)/(m-k);
    }
   }
   seen+=t;
  }
  int w=N-seen,c=std::min(10,N);
  double dv=std::sqrt(double(seen)*w*c*(N-c));
  double v[]={double(N),double(seen),part/std::max(1,seen),part/std::max(1,std::min(10,seen)),
       h1,h10,h,h/std::max(1,c),h/std::max(1,seen),mrr,ap/std::max(1,seen),
       seen&&w?1.-auc/(seen*w):0.,dv>0.?(N*h-seen*c)/dv:0.};
  std::copy_n(v,13,a+13*i);
 }
 return invalid;
}
