// Target-conditional local interpolation. A measured weak is explicit;
// an unknown donor-target pair has no row in the Cholesky factor.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#ifdef _WIN32
#define RE_EXPORT __declspec(dllexport)
#else
#define RE_EXPORT
#endif

template <int P> static inline double ipower(double z){
    double y=z*z;
    if constexpr(P==2)return y;
    y*=y;
    return y*y;
}
template <int P> static bool response(const float* g,const int* ix,const int* positive,int n,int D,
    double regularise,double freq,double *L,double *x,double *h,double *v,float* y){
    double latent=0.,risk=0.,record=0.,variance=0.,independent=0.,support=0.;
    for(int j=0;j<n;j++){
        int a=ix[j]+1;
        double* row=L+j*n;
        double obs=1.,active=double(positive[j]),test=ipower<P>(g[a]);
        for(int k=0;k<=j;k++){
            double r=ipower<P>(g[a*D+ix[k]+1]);
            const double* prev=L+k*n;
            for(int l=0;l<k;l++)r-=row[l]*prev[l];
            if(k==j){
                r+=regularise;if(!(r>0.))return false;
                row[j]=std::sqrt(r);
            }else{
                row[k]=r/prev[k];
                obs-=row[k]*h[k];active-=row[k]*x[k];test-=row[k]*v[k];
            }
        }
        x[j]=active/row[j];h[j]=obs/row[j];v[j]=test/row[j];
        latent+=x[j]*v[j];
        record+=h[j]*v[j];
        variance+=v[j]*v[j];
        independent+=h[j]*h[j];
        support+=x[j]*h[j];
    }
    double resid=latent-freq*record;
    double uncertainty=std::sqrt(std::max(regularise,1.+regularise-variance));
    y[0]=float(latent);y[1]=float(record-latent);
    y[2]=float(variance);y[3]=float(resid/uncertainty);
    y[4]=float(std::log1p(independent));
    y[5]=float((support+freq)/(1.+independent)-freq);
    return true;
}

// g[Q,D+1,D+1] query in row 0, y[Q,T,D] codes: 0 unknown, 1 active, 2 weak.
// Prior is the active fraction among measured eligible references for that
// target, provided per query-candidate. No evaluation outcome is needed.
extern "C" RE_EXPORT int response17(const float* g, const std::uint8_t* labels,
    const float* prior,int Q,int D,int T,float* out){
    if(Q<1||T<1||T>4096||D<1||D>512)return -1;
    std::vector<double> work(D*(D+3));
    std::vector<int> idx(D),sign(D);
    double* L=work.data();double* x=L+D*D;double* h=x+D;double* v=h+D;
    for(int i=0;i<Q;i++){
        const auto* gram=g+i*(D+1)*(D+1);
        for(int t=0;t<T;t++){
            int n=0,o=i*T+t;
            float* y=out+12*o;
            for(int j=0;j<D;j++){
                int code=labels[o*D+j];
                if(code>2)return -2;
                if(code){idx[n]=j;sign[n]=(code==1);n++;}
            }
            if(!n){std::fill(y,y+12,0.f);continue;}
            if(!response<2>(gram,idx.data(),sign.data(),n,D+1,.12,prior[o],L,x,h,v,y))return -3;
            if(!response<8>(gram,idx.data(),sign.data(),n,D+1,.08,prior[o],L,x,h,v,y+6))return -3;
        }
    }
    return 0;
}
