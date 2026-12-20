// Fast local block evidence on a list of candidate witness supports.
// Input orientation: K[d,d], inverse[d,d] C-style, mask[k,d] packed bytes.
// The principal-block solve computes ||L^{-1} v||^2, log(det(A)) given LL'=A.
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstdint>
#ifdef _WIN32
#define EXPORT_INTERP __declspec(dllexport)
#else
#define EXPORT_INTERP
#endif
struct Result{ double quadratic,ldet; };
static Result block(const float* A,const float* v,int d,const int* ix,int n,double* buf,double* acc){
    double q=0.,ld=0.;
    for(int i=0;i<n;i++){
        double* row=buf+i*n;
        double y=v[ix[i]];
        for(int j=0;j<=i;j++){
            double r=A[d*ix[i]+ix[j]];
            const double* previous=buf+j*n;
            for(int l=0;l<j;l++)r-=row[l]*previous[l];
            if(j<i){
                row[j]=r/previous[j];
                y-=row[j]*acc[j];
            }else{
                if(!(r>0.))return {-1.,0.};
                ld+=std::log(r); row[i]=std::sqrt(r);
            }
        }
        acc[i]=y/row[i];q+=acc[i]*acc[i];
    }
    return {q,ld};
}
extern "C" EXPORT_INTERP int projection17(const float* G,const float* H,
    const float* k,const float* a, const std::uint8_t* support, int d,int t,float* out){
    if(d<1 || d>512 || t<1 || t>4096)return -2;
    std::vector<int> idx(d);
    std::vector<double> factors(d*d),acc(d);
    for(int j=0;j<t;j++){
        int n=0;double strongest=0.,marginal=0.;
        for(int i=0;i<d;i++)if(support[j*d+i]){
            idx[n++]=i;
            strongest=std::max(strongest,double(k[i])*k[i]/G[d*i+i]);
            marginal+=double(a[i])*a[i]/H[d*i+i];
        }
        auto direct=block(G,k,d,idx.data(),n,factors.data(),acc.data());
        auto removed=block(H,a,d,idx.data(),n,factors.data(),acc.data());
        if(direct.quadratic<0. || removed.quadratic<0.)return -1;
        float* y=out+5*j;
        y[0]=direct.quadratic;
        y[1]=removed.quadratic;
        y[2]=direct.quadratic-strongest;
        y[3]=direct.ldet+removed.ldet;
        y[4]=marginal;
    }
    return 0;
}
