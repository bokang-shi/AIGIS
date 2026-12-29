// Target-wise evidence pooling for previously reviewed development panels.
// All indexes refer to the historical reference. No query outcomes are accepted.
#include <array>
#include <cmath>
#include <cstddef>
#include <algorithm>
#include <cstdint>
#include <omp.h>
namespace {
struct Layer {
    double weight=0, positive=0, negative=0, dose=0, specific=0, mixed=0, entropy=0, peak=0;
    void observe(double w, const float *z) {
        weight+=w;
        if(z[0]>0) positive+=w;
        else negative+=w;
        dose+=w*z[1];
        specific+=w*z[2];
        mixed+=w*z[3];
        entropy+=w*w;
        peak=std::max(peak,w);
    }
    void issue(float *f, const Layer& prior,double radius) const {
        double n=prior.weight,base=n>0?1./n:0;
        double priorDose=prior.dose*base, pPos=(prior.positive+1)/(n+2), pNeg=1-pPos;
        double shrink=2.+.001*std::sqrt(n);
        double gain=(weight+shrink);
        f[0]=float((dose+shrink*priorDose)/gain);
        f[1]=float((dose-weight*priorDose)/gain);
        f[2]=float(std::log1p(positive/(1.+prior.positive*.3))-
                   std::log1p(negative/(1.+prior.negative*.3)));
        f[3]=float(std::log((positive+shrink*pPos)/(negative+shrink*pNeg))-
                   std::log(pPos/pNeg));
        f[4]=float(std::log1p(positive)/(1.+radius));
        f[5]=float(std::log1p(negative)/(1.+radius));
        f[6]=float((specific+2.*prior.specific/(prior.mixed+1.))/(mixed+2.));
        f[7]=float((specific-mixed*prior.specific/(prior.mixed+1.))/(mixed+2.));
        f[8]=float(peak/(weight+.000001));
        f[9]=float(std::log1p(weight*weight/(entropy+.000001)));
    }
};
struct Bin {
    float hi[2]={-4,-4};
    Layer prior, broad, shortRange;
    void add(const float sim, const float* h) {
        auto sign=h[0]>0?1:0;
        hi[sign]=std::max(hi[sign],sim);
        double z=std::min(double(sim),9.);
        prior.observe(1.,h);
        // Gaussian tilt with unit expectation on standard normal history.
        broad.observe(std::exp(1.70*z-1.445),h);
        shortRange.observe(std::exp(4.00*z-8.00),h);
    }
    void issue(float *f) const {
        f[0]=std::max(hi[1],0.f);
        f[1]=std::max(hi[0],0.f);
        f[2]=f[0]-f[1];
        f[3]=std::log1p(prior.weight);
        broad.issue(f+4,prior,1.70);
        shortRange.issue(f+14,prior,4.00);
    }
};
}
extern "C" int apply22(int threads, int n, int m, int t, int elements, int events,
                       const int32_t* ptr,const int32_t* at,const float* h,
                       const float* values,float* result) {
    if(n<=0||threads<1||elements!=24||m<=0||t<=0||ptr[0]!=0||ptr[t]!=events)return 1;
    for(int j=0;j<events;j++)
        if(at[j]<0||at[j]>=m||std::abs(h[4*j])!=1)return 2;
    for(int j=0;j<t;j++) if(ptr[j]>ptr[j+1])return 3;
    #pragma omp parallel for schedule(dynamic,1) num_threads(threads)
    for(int i=0;i<n;i++) {
        auto s=values+std::size_t(i)*m;
        auto z=result+std::size_t(i)*t*elements;
        for(int a=0;a<t;a++) {
            Bin u;
            for(int j=ptr[a];j<ptr[a+1];j++)
                u.add(s[at[j]],h+std::size_t(j)*4);
            u.issue(z+std::size_t(a)*elements);
        }
    }
    return 0;
}
