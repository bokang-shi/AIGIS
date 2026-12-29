// Query-specific comparison against every earlier donor of a receptor.
// Requests are sorted by receptor outside this API for locality. No other
// request, neighbour assignment or query sign affects the returned values.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <array>
#include <omp.h>
using U=uint64_t;
namespace {
constexpr int V=5,W=32,K=8, F=46;
inline int dots(const U *a,const U *b){
    int v=0;
    for(int i=0;i<W;++i)v+=__builtin_popcountll(a[i]&b[i]);
    return v;
}
struct Views{
    float best[V]{},second[V]{},contained[V]{},substitute[V]{};
    float power[3]{},bulk{},portfolio{},p12{},coverage{},precision{},last{};
    float peak[K]{};
    int id[K]{};
    int seen=0;
    inline void apply(int event,const float *sim,const float *smaller,const float *larger,const float *aux){
        float total=0.,upper=0.,lower=1.;
        for(int v=0;v<V;++v){
            const float a=sim[v];
            total+=a;upper=std::max(upper,a);lower=std::min(lower,a);
            second[v]=std::max(second[v],std::min(a,best[v]));
            best[v]=std::max(best[v],a);
            contained[v]=std::max(contained[v],smaller[v]);
            substitute[v]=std::max(substitute[v],larger[v]);
        }
        ++seen;
        float avg=.15f*total+.1f*lower+.15f*upper;
        float cube=avg*avg*avg;
        float a=cube*cube,b=a*a,c=b*b;
        power[0]+=a;power[1]+=b;power[2]+=c;
        bulk+=a*aux[0];
        portfolio+=b*aux[1];
        p12+=b*aux[2]*aux[3];
        coverage+=b*aux[3];
        precision+=b*aux[4];
        last=std::max(last,avg*aux[0]);
        if(seen<=K||avg>peak[K-1]){
            int pos=std::min(seen,K)-1;
            while(pos>0&&avg>peak[pos-1]){
                peak[pos]=peak[pos-1];id[pos]=id[pos-1];--pos;
            }
            peak[pos]=avg;id[pos]=event;
        }
    }
    void write(float *out,const float *aux) const{
        // Output order is shared with the independent Python checks.
        for(int v=0;v<V;++v){
            out[v]=best[v];out[v+5]=second[v];out[v+10]=contained[v];out[v+15]=substitute[v];
        }
        out[20]=peak[0];out[21]=peak[1];out[22]=peak[2];out[23]=peak[4];out[24]=peak[7];
        out[25]=std::log1p(float(seen));
        out[26]=std::log(power[0]+1.e-9f);out[27]=std::log(power[1]+1.e-9f);
        out[28]=std::log(power[2]+1.e-14f);
        out[29]=bulk/(power[0]+1.e-9f);out[30]=portfolio/(power[1]+1.e-9f);
        out[31]=p12/(coverage+1.e-9f);out[32]=coverage/(power[1]+1.e-9f);
        out[33]=precision/(power[1]+1.e-9f);out[34]=last;
        if(seen==0)return;
        const float *first=aux+8*id[0];
        for(int v=0;v<8;++v)out[35+v]=first[v];
        float x=0.,y=0.,w=0.;
        for(int j=0;j<std::min(seen,K);++j){
            const float *v=aux+8*id[j];
            float u=1.f/(1.f+30.f*(peak[0]-peak[j]));
            x+=u*v[5];y+=u*peak[j];w+=u;
        }
        out[43]=x/w;out[44]=y/w;out[45]=w;
    }
};
}
extern "C" void density(int count,const U *bank,int32_t *n,int threads){
    #pragma omp parallel for schedule(static) num_threads(threads)
    for(int r=0;r<count*V;r++){
        const U *p=bank+size_t(r)*W;
        n[r]=dots(p,p);
    }
}
extern "C" void scan(int n,const U *bank,const int32_t *mass,
    const int32_t *q,const int32_t *t,const int32_t *offset,const int32_t *donor,
    const int8_t *sign,const float *extra,float *out,int threads){
    #pragma omp parallel for schedule(dynamic,64) num_threads(threads)
    for(int r=0;r<n;r++){
        Views counts[2];
        const U *left=bank+size_t(q[r])*V*W;
        const int32_t *first=mass+q[r]*V;
        for(int j=offset[t[r]];j<offset[t[r]+1];j++){
            int row=donor[j];
            const U *right=bank+size_t(row)*V*W;
            const int32_t *next=mass+row*V;
            float sim[V],smaller[V],larger[V];
            for(int k=0;k<V;k++){
                int hit=dots(left+k*W,right+k*W);
                sim[k]=float(hit)/std::max(1,first[k]+next[k]-hit);
                smaller[k]=float(hit)/std::max(.01f,.27f*first[k]+.73f*next[k]);
                larger[k]=float(hit)/std::max(.01f,.73f*first[k]+.27f*next[k]);
            }
            counts[sign[j]<0].apply(j,sim,smaller,larger,extra+8*j);
        }
        counts[0].write(out+size_t(r)*2*F,extra);
        counts[1].write(out+size_t(r)*2*F+F,extra);
    }
}
