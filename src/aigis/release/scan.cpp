// Shared query chemistry order for marginal and carrier readouts.
// This translation unit includes the original checked kernels. No fast-math.
#include <dual20.cpp>
namespace {
void describe(const State &s,int m,float *a) {
    a[0]=float(std::log1p(s.count));
    for(int k=0;k<3;k++){
        a[1+k]=float(std::log(s.first[k]?s.first[k]:m+1));
        a[4+k]=float(s.nearest[k]/double(B-1));
    }
    a[7]=std::sqrt(s.peak);
    a[8]=float(std::log1p(s.high));
    a[9]=float(std::log(s.rank?s.rank:m+1));
    a[10]=float(std::log1p(s.near));
}
}
extern "C" int aigis_scan(int m,int n,int t,int threads,int span,
     const uint64_t*x,const uint64_t*z,const int16_t*zc,
     const int32_t*ptr,const int16_t*tgt,const uint16_t*code,
     const int32_t*decoy,const int32_t*support,
     float*readout,float*local,int32_t*sample) {
    if(m<1||m>3000000||n<1||n>48||t<1||t>3000||threads<1||threads>64||span<1)return -1;
    try {
        int errors=0;
        std::vector<int16_t> xc(n*F);
        std::vector<uint16_t> idx(size_t(n)*m);
        std::vector<carriers20> selected(size_t(n)*t);
        for(int i=0;i<n;i++)for(int k=0;k<F;k++)
            xc[i*F+k]=pop(x+size_t(i*F+k)*32);
        #pragma omp parallel num_threads(threads) reduction(+:errors)
        {
            std::vector<int> bound(B+1),sorted(m);
            std::vector<State> cell(t*R);
            // Read each tile of the large persistent bank at most once per
            // cache while computing the same integer bins as both originals.
            #pragma omp for schedule(static)
            for(int start=0;start<m;start+=span){
                int stop=std::min(start+span,m);
                for(int i=0;i<n;i++){
                    const uint64_t*q=x+size_t(i)*F*32;
                    uint16_t*bins=idx.data()+size_t(i)*m;
                    for(int j=start;j<stop;j++)
                        bins[j]=sim(q,z+size_t(j)*F*32,xc.data()+i*F,zc+j*F);
                }
            }
            #pragma omp for schedule(static)
            for(int i=0;i<n;i++){
                const uint16_t*bins=idx.data()+size_t(i)*m;
                std::fill(bound.begin(),bound.end(),0);
                std::fill(cell.begin(),cell.end(),State{});
                auto *rec=selected.data()+size_t(i)*t;
                for(int j=0;j<t;j++)rec[j].n=0;
                for(int j=0;j<m;j++)bound[bins[j]]++;
                for(int b=B-1;b>=0;b--)bound[b]+=bound[b+1];
                for(int j=0;j<m;j++)sorted[--bound[bins[j]]]=j;
                for(int b=B-1;b>=0;b--){
                    int end=b?bound[b-1]:m;
                    for(int a=bound[b];a<end;a++){
                        int id=sorted[a];
                        for(int f=ptr[id];f<ptr[id+1];f++){
                            int target=tgt[f];
                            auto &h=rec[target];
                            if(h.n<W){
                                h.addr[h.n]=id;
                                h.role[h.n]=code[f];
                                ++h.n;
                            }
                            unsigned int bits=code[f];
                            while(bits){
                                int j=__builtin_ctz(bits)*t+target;
                                add(cell[j],support[j],m,end,b);
                                bits&=bits-1;
                            }
                        }
                        int p=decoy[id];
                        for(int f=ptr[p];f<ptr[p+1];f++){
                            int j=(R-1)*t+tgt[f];
                            add(cell[j],support[j],m,end,b);
                        }
                    }
                }
                for(int j=0;j<t*R;j++){
                    if(cell[j].count!=support[j])errors++;
                    describe(cell[j],m,readout+(size_t(i)*t*R+j)*D);
                }
            }
            #pragma omp for schedule(static)
            for(int off=0;off<n*t;off++){
                int i=off/t, j=off%t;
                auto &h=selected[off];
                if(h.n!=std::min(W,support[j]))errors++;
                if(sample)for(int k=0;k<W;k++)sample[off*W+k]=k<h.n?h.addr[k]:-1;
                if(!apply20(h,x+size_t(i)*F*32,xc.data()+i*F,z,zc,local+size_t(off)*M*H))errors++;
            }
        }
        return errors;
    } catch (...) {return -2;}
}
