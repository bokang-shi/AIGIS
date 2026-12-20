// Fast moment sums for donor reassignment. No model parameters or row identities.
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#if defined(_WIN32)
#define API __declspec(dllexport)
#else
#define API
#endif

namespace {
constexpr int F=4, W=8;
struct Basis { float x[W]; };

// Standardise relative to distinct training entities, without response labels.
void prepare(const float* sim, const int* rows, int n, int nref, int size,
             int width, const int* donors, Basis* out, int threads) {
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int i=0;i<n;i++) {
        auto base=sim+int64_t(rows[i])*size*F;
        double m[F]={}, q[F]={};
        for (int j=0;j<nref;j++) {
            auto x=base+F*donors[j];
            for(int k=0;k<F;k++){m[k]+=x[k];q[k]+=double(x[k])*x[k];}
        }
        float mean[F],scale[F];
        for(int k=0;k<F;k++) {
            m[k]/=nref;
            mean[k]=float(m[k]);
            scale[k]=1.f/std::sqrt(float(std::max(1.e-8,q[k]/nref-m[k]*m[k])));
        }
        for (int j=0;j<nref;j++) {
            auto x=base+F*donors[j];
            auto v=out[int64_t(i)*width+j].x;
            for(int k=0;k<F;k++) {
                float z=std::clamp((x[k]-mean[k])*scale[k],-4.f,4.f);
                float d=std::exp(.62f*z);v[k]=d;v[k+F]=d*d*d;
            }
        }
    }
}
}

extern "C" API void joint_moments(
    const float* chem, const float* prot, int nchem, int nprot,
    const int* qd, const int* qp, int nd, int np, const int* rd, const int* rp,
    int ns, int nt, const int* queries, int nq, const int* ref_pair, int nr,
    const float* weights, float* out, int threads) {
    std::vector<Basis> D(int64_t(nd)*ns), T(int64_t(np)*nt);
    prepare(chem,qd,nd,ns,nchem,ns,rd,D.data(),threads);
    prepare(prot,qp,np,nt,nprot,nt,rp,T.data(),threads);
    // For each channel include the first moments of both axes as well as
    // joint moments. Floating point error varies with row order.
    #pragma omp parallel for schedule(static) num_threads(threads)
    for(int h=0;h<nq;++h) {
        auto d=D.data()+int64_t(queries[2*h])*ns;
        auto p=T.data()+int64_t(queries[2*h+1])*nt;
        float a[W*W+2*W]={};
        for(int j=0;j<nr;++j) {
            auto f=d[ref_pair[2*j]].x;
            auto g=p[ref_pair[2*j+1]].x;
            const float w=weights[j];
            for(int b=0;b<W;b++) a[W*W+W+b]+=g[b]*w;
            for(int b=0;b<W;b++) {
                const float u=f[b]*w;
                a[W*W+b]+=u;
                for(int c=0;c<W;c++) a[W*b+c]+=g[c]*u;
            }
        }
        std::copy(a,a+W*W+2*W,out+int64_t(h)*(W*W+2*W));
    }
}
