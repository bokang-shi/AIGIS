// Exact swap costs for AP@K, Hit@1 and recall. The link derivative is
// evaluated at the current score difference as in LambdaRank.
#include <cmath>
#include <algorithm>
#include <numeric>
#include <cstdint>
extern "C" double gain22(int r,int s,double fr,double fs,int k) {
    const double ir=(r<=k?1./r:0.),is=(s<=k?1./s:0.);
    return r<s ? fr-fs : fs-fr+is-ir;
}
extern "C" void derivatives22(int n,int m,int k,int nt,const double* f,const int8_t* y,
 const double* denom,const double* weights,double ace,double aw,double hit,double budget,
 double* grad,double* hess) {
 if(m>512 || k>m || k<1) return;
 #pragma omp parallel for num_threads(nt) schedule(static)
 for(int h=0;h<n;h++){
    int order[512], inv[512];
    double phi[513],running=0.;
    int b=h*m,count=0;
    std::iota(order,order+m,0);
    for(int i=0;i<m;i++){
        if(y[b+i]>0)count++;
        double a=1./(1.+std::exp(-f[b+i]));
        double weight=weights[h]*ace;
        grad[b+i]=weight*(a-((y[b+i]>0)?1./denom[h]:0.));
        hess[b+i]=weight*a*(1.-a)+1.e-5;
    }
    if(!count)continue;
    std::partial_sort(order,order+k,order+m,[&](int i,int j){
      return f[b+i]>f[b+j]||(f[b+i]==f[b+j]&&i<j);});
    int c=0;
    std::fill(inv,inv+m,k+1);phi[k+1]=0.;
    for(int t=1;t<=k;t++){
      int p=order[t-1];inv[p]=t;
      if(y[b+p]>0)c++;
      phi[t]=double(c)/t;
    }
    for(int t=k;t>0;t--){
      phi[t]+=running;
      if(y[b+order[t-1]]>0)running+=1./t;
    }
    for(int x=0;x<m;x++)if(y[b+x]>0){
        int r=inv[x];
        for(int z=0;z<m;z++)if(y[b+z]<=0){
            int s=inv[z];
            if(r>k&&s>k)continue;
            double cost=gain22(r,s,phi[r],phi[s],k)/denom[h];
            if((r<=k)!=(s<=k))cost+=budget/denom[h];
            if((r==1)!=(s==1))cost+=hit;
            if(y[b+z]<0)cost*=aw;
            cost*=weights[h];
            double prob=1./(1.+std::exp(f[b+x]-f[b+z]));
            double u=cost*prob,v=cost*prob*(1.-prob);
            grad[b+x]-=u;grad[b+z]+=u;
            hess[b+x]+=v;hess[b+z]+=v;
        }
    }
 }
}
