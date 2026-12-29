// Local, receptor-specific kernel conditioning using a common chemistry ranking.
#include "excess20.cpp"
namespace {
constexpr int W=12;
constexpr int M=3;
constexpr int H=15;
constexpr double nugget=.12;
inline double exact20(const uint64_t *x,const uint64_t *z,const int16_t* xc,const int16_t* zc){
    double score=0;
    for(int k=0;k<F;k++){
        int hits=0;
        for(int j=0;j<32;j++)
            hits+=__builtin_popcountll(x[k*32+j]&z[k*32+j]);
        int total=xc[k]+zc[k]-hits;
        if(total>0)score+=(k==0?2.:1.)*hits/total;
    }
    return score/6.;
}
inline double kernel20(double s){
    double x=s*s;
    return .55*x+.45*x*x*s;
}
struct carriers20{
    int n;
    int addr[W];
    uint16_t role[W];
};
bool apply20(const carriers20 &rec,const uint64_t*q,const int16_t*qc,const uint64_t*z,
             const int16_t*zc,float*out){
    int n=rec.n;
    double c[W],d[W],R[W][W];
    for(int j=0;j<n;j++){
        size_t u=rec.addr[j];
        c[j]=kernel20(exact20(q,z+160*u,qc,zc+5*u));
        d[j]=std::sqrt(std::max(0.,1.-c[j]*c[j]));
        for(int i=0;i<j;i++){
            size_t v=rec.addr[i];
            double y=kernel20(exact20(z+160*u,z+160*v,zc+5*u,zc+5*v));
            double a=d[i]*d[j];
            R[j][i]=R[i][j]=a>1.e-13?(y-c[i]*c[j])/a:0.;
            if(std::abs(R[j][i])>1.0000001)return false;
        }
    }
    for(int mode=0;mode<M;mode++){
        // Conditional independence has diagonal residual. The control permutes
        // the residual correlation matrix in rank space, preserving query covariances.
        double L[W][W],a[W];
        for(int i=0;i<n;i++){
            double pivot=1.+nugget;
            double rhs=c[i];
            for(int j=0;j<i;j++){
                double r=mode==2?0.:(mode==1?R[n-1-i][n-1-j]:R[i][j]);
                double b=c[i]*c[j]+r*d[i]*d[j];
                for(int t=0;t<j;t++)b-=L[i][t]*L[j][t];
                L[i][j]=b/L[j][j];
                pivot-=L[i][j]*L[i][j];
                rhs-=L[i][j]*a[j];
            }
            if(pivot<nugget-1.e-9)return false;
            L[i][i]=std::sqrt(pivot);
            a[i]=rhs/L[i][i];
        }
        double value[H]={};
        for(int j=n-1;j>=0;j--){
            double b=a[j];
            for(int i=j+1;i<n;i++)b-=a[i]*L[i][j];
            a[j]=b/L[j][j];
            unsigned int bits=rec.role[j];
            while(bits){
                int t=__builtin_ctz(bits);
                value[t]+=a[j];
                bits&=bits-1;
            }
            value[11]+=c[j]*a[j];
            value[12]+=std::abs(a[j]);
            if(j==0)value[13]=a[j];
            value[14]+=a[j]*a[j];
        }
        if(value[11]<-1.e-7||value[11]>1.+1.e-7)return false;
        for(int j=0;j<H;j++)out[mode*H+j]=float(value[j]);
    }
    return true;
}
}
extern "C" int dual20(int m,int n,int t,int threads,const uint64_t* x,const uint64_t* z,
     const int16_t* zc,const int32_t* ptr,const int16_t* tgt,const uint16_t* code,
     const int32_t* support,float* out,int32_t* sample){
    int errors=0;
    #pragma omp parallel num_threads(threads) reduction(+:errors)
    {
        std::vector<int> bound(B+1),sorted(m);
        std::vector<uint16_t> idx(m);
        std::vector<carriers20> cell(t);
        #pragma omp for schedule(static)
        for(int i=0;i<n;i++){
            const uint64_t* q=x+size_t(i)*F*32;
            int16_t xc[F]; for(int k=0;k<F;k++)xc[k]=pop(q+32*k);
            std::fill(bound.begin(),bound.end(),0);
            for(int j=0;j<m;j++){
                uint16_t b=sim(q,z+size_t(j)*F*32,xc,zc+j*F);
                idx[j]=b;
                bound[b]++;
            }
            for(int b=B-1;b>=0;b--)bound[b]+=bound[b+1];
            for(int j=0;j<m;j++)sorted[--bound[idx[j]]]=j;
            for(int j=0;j<t;j++)cell[j].n=0;
            for(int a=0;a<m;a++){
                int id=sorted[a];
                for(int f=ptr[id];f<ptr[id+1];f++){
                    auto &h=cell[tgt[f]];
                    if(h.n>=W)continue;
                    h.addr[h.n]=id;
                    h.role[h.n]=code[f];
                    ++h.n;
                }
            }
            for(int j=0;j<t;j++){
                auto &h=cell[j];long off=long(i)*t+j;
                if(h.n!=std::min(W,support[j]))errors++;
                if(sample!=nullptr){
                    for(int k=0;k<W;k++)sample[off*W+k]=k<h.n?h.addr[k]:-1;
                }
                if(!apply20(h,q,xc,z,zc,out+off*M*H))errors++;
            }
        }
    }
    return errors;
}
