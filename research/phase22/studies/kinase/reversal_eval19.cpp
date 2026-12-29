#include <algorithm>
#include <vector>
#include <omp.h>
#include <cmath>
// x contains sealed scores in the original continuous scale. An exact tie gets half credit.
extern "C" int reversals(int n,int p,int m,int threads,const signed char *y,const double *x,
                         const int *pairs,int np,int *count,double *out){
 #pragma omp parallel for schedule(dynamic,64) num_threads(threads)
 for(int r=0;r<np;++r){
  int u=pairs[r*2],v=pairs[r*2+1];
  std::vector<int>a,b;
  std::vector<double>diff;
  for(int k=0;k<p;k++){
   auto l=y[u*p+k],h=y[v*p+k];
   if(l==1&&h==0)a.push_back(k);
   if(l==0&&h==1)b.push_back(k);
  }
  count[r]=a.size()*b.size();
  if(a.empty()||b.empty())continue;
  if(a.size()<b.size()){a.swap(b);std::swap(u,v);}
  diff.resize(b.size());
  for(int j=0;j<m;j++){
   const double *xu=x+(j*n+u)*p,*xv=x+(j*n+v)*p;
   for(size_t t=0;t<b.size();t++)diff[t]=xu[b[t]]-xv[b[t]];
   std::sort(diff.begin(),diff.end());
   long z=0;
   for(auto k:a){
    double target=xu[k]-xv[k];
    auto z1=std::lower_bound(diff.begin(),diff.end(),target);
    auto z2=std::upper_bound(z1,diff.end(),target);
    z+=int(z1-diff.begin())+int(z2-diff.begin());
   }
   out[r*m+j]=z/(2.*count[r]);
  }
 }
 return 0;
}
