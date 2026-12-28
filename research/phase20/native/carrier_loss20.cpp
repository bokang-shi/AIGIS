// Diagonal Hessian of the exact multinomial exposure or active likelihood.
// Only molecules with at least one specified report are weighted. The
// complete receptor axis is present within every group.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <omp.h>

extern "C" int multinomial(int n,int targets,int threads,
                            const double* score,const float* y,const float* w,
                            float* g,float* h,double* loss) {
    int bad=0;
    #pragma omp parallel num_threads(threads) reduction(+: bad)
    {
        std::vector<double> m(targets);
        #pragma omp for schedule(static)
        for(int i=0;i<n;i++){
            const std::size_t base=std::size_t(i)*targets;
            double peak=*std::max_element(score+base,score+base+targets);
            double sum=0., truth=0., norm=0.;
            for(int t=0;t<targets;t++){
                const auto j=base+t;
                double s=score[j]-peak;
                m[t]=std::exp(s);
                sum+=m[t];
                truth+=s*y[j];
                norm+=y[j];
            }
            if(!(sum>=1.)||!std::isfinite(truth)||!std::isfinite(sum)||!std::isfinite(w[i])||w[i]<0.
               ||(w[i]>0.&&std::abs(norm-1.)>1e-5))bad++;
            loss[i]=w[i]*(std::log(sum)-truth);
            for(int t=0;t<targets;t++){
                const auto j=base+t;
                const double p=m[t]/sum;
                g[j]=float(w[i]*(p-y[j]));
                h[j]=float(w[i]*p*(1.-p));
            }
        }
    }
    return bad;
}
