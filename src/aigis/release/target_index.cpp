// Warm target index. Reuse the validated similarity, state and local solver.
#include <cstdint>
#include "scan.cpp"
#include <numeric>
#include <array>

using u64=std::uint64_t;
using u32=std::uint32_t;
using u16=std::uint16_t;
constexpr u32 mask_id=(1u<<22)-1;
static inline u64 item(int id, int code){return (u64(code)<<22)|u32(id);}

// Count targets once, verify the permuted control has its expected support,
// then append by descending source row. A repeated reference within a source
// row respects the exact original forward order of columns in that row.
extern "C" int prepare_index(int m,int t,const int32_t*ptr,const int16_t*tgt,
    const u16*code,const int32_t*decoy,const int32_t*support,
    int32_t*start,int32_t*longest,u64*events) {
    if (m<1||m>953394||t!=2117||ptr[0]||ptr[m]<1||ptr[m]>2073160)return -1;
    try{
        std::vector<int32_t> at(t);
        std::vector<int32_t> counts(t*R);
        start[0]=0;
        for(int j=0;j<t;j++){
            const int total=support[j]+support[(R-1)*t+j];
            if(total<0||total>2*ptr[m]||start[j]>2*ptr[m]-total)return -2;
            at[j]=start[j];
            start[j+1]=start[j]+total;
        }
        if(start[t]!=2*ptr[m])return -3;
        for(int i=0;i<m;i++) if(ptr[i]>ptr[i+1]) return -3;
        for(int i=m-1;i>=0;i--){
            for(int f=ptr[i];f<ptr[i+1];f++){
                const int j=tgt[f];
                if(j<0||j>=t||at[j]>=start[j+1]||code[f]>=2048)return -4;
                events[at[j]++]=item(i,code[f]);
                unsigned bits=code[f];
                while(bits){counts[__builtin_ctz(bits)*t+j]++;bits&=bits-1;}
            }
            const int p=decoy[i];
            if(p<0||p>=m)return -5;
            for(int f=ptr[p];f<ptr[p+1];f++){
                const int j=tgt[f];
                if(j<0||j>=t||at[j]>=start[j+1])return -6;
                events[at[j]++]=item(i,1<<(R-1));
                counts[(R-1)*t+j]++;
            }
        }
        for(int j=0;j<t;j++)if(at[j]!=start[j+1])return -7;
        for(int j=0;j<t*R;j++)if(counts[j]!=support[j])return -8;
        std::iota(longest,longest+t,0);
        std::stable_sort(longest,longest+t,[&](int i,int j){return start[i+1]-start[i]>start[j+1]-start[j];});
        return 0;
    }catch(...){return -9;}
}

namespace {
constexpr int RADIX=256;
struct Scratch {
    std::vector<u64> lo,hi;
    void ensure(int n){
        if(int(lo.size())<n){lo.resize(n);hi.resize(n);}
    }
    // Stable two-byte counting sort. Initial order already preserves exact tie semantics.
    const u64* sort(const u64 *events,int n,const u16*bins){
        ensure(n);
        std::array<int,RADIX> first{},last{};
        for(int k=0;k<n;k++){
            const u64 e=events[k];
            const u16 b=bins[e&mask_id];
            ++first[b&255];++last[b>>8];
            lo[k]=e|(u64(b)<<48);
        }
        int a=0,b=0;
        for(int k=RADIX-1;k>=0;k--){
            int x=first[k],y=last[k]; first[k]=a;last[k]=b;a+=x;b+=y;
        }
        for(int k=0;k<n;k++)hi[first[(lo[k]>>48)&255]++]=lo[k];
        for(int k=0;k<n;k++)lo[last[hi[k]>>56]++]=hi[k];
        return lo.data();
    }
};

int describe_target(int m,int t,int target,int n,const u64*events,const u16*bins,const int32_t*end,
    const int32_t*support,carriers20&h,float*readout,Scratch &worker) {
    const u64* sorted=worker.sort(events,n,bins);
    State local[R];
    h.n=0;
    for(int i=0;i<n;i++){
        u64 row=sorted[i];
        int bin=int(row>>48);
        unsigned code=(row>>22)&4095;
        if(code<2048 && h.n<W){
            h.addr[h.n]=int(row&mask_id);
            h.role[h.n]=code;
            ++h.n;
        }
        while(code){
            const int b=__builtin_ctz(code);
            add(local[b],support[b*t+target],m,end[bin],bin);
            code&=code-1;
        }
    }
    for(int k=0;k<R;k++){
        if(local[k].count!=support[k*t+target])return 1;
        describe(local[k],m,readout+(size_t(k)*t+target)*D);
    }
    return h.n!=std::min(W,support[target]);
}
}

extern "C" int scan_index(int m,int n,int t,int threads,int span,
     const u64*x,const u64*z,const int16_t*zc,const int32_t*support,
     const int32_t*start,const int32_t*longest,const u64*events,
     float*readout,float*local,int32_t*sample) {
    if(m<1||m>953394||n<1||n>48||t!=2117||threads<1||threads>8||span<1)return -1;
    try{
        int errors=0;
        std::vector<int16_t> xc(n*F);
        std::vector<u16> idx(size_t(n)*m);
        std::vector<int32_t> end(size_t(n)*B);
        std::vector<carriers20> selected(size_t(n)*t);
        std::vector<Scratch> scratch(threads);
        int peak=start[longest[0]+1]-start[longest[0]];
        for(auto &w:scratch)w.ensure(peak);
        for(int i=0;i<n;i++)for(int k=0;k<F;k++)
            xc[i*F+k]=pop(x+size_t(i*F+k)*32);

        #pragma omp parallel num_threads(threads) reduction(+:errors)
        {
            #pragma omp for schedule(static)
            for(int a=0;a<m;a+=span){
                int stop=std::min(a+span,m);
                for(int i=0;i<n;i++){
                    const u64*q=x+size_t(i)*F*32;
                    u16*bins=idx.data()+size_t(i)*m;
                    for(int j=a;j<stop;j++)
                        bins[j]=sim(q,z+size_t(j)*F*32,xc.data()+i*F,zc+j*F);
                }
            }

            #pragma omp for schedule(static)
            for(int i=0;i<n;i++){
                auto h=end.data()+size_t(i)*B;
                auto bins=idx.data()+size_t(i)*m;
                for(int k=0;k<m;k++)++h[bins[k]];
                for(int b=B-2;b>=0;b--)h[b]+=h[b+1];
            }

            auto &w=scratch[omp_get_thread_num()];
            #pragma omp for schedule(dynamic,2)
            for(int r=0;r<n*t;r++){
                // Interleave the largest targets across queries before cheap tails.
                const int i=r%n,j=longest[r/n];
                errors+=describe_target(m,t,j,start[j+1]-start[j],events+start[j],idx.data()+size_t(i)*m,
                    end.data()+size_t(i)*B,support,selected[size_t(i)*t+j],
                    readout+size_t(i)*t*R*D,w);
            }

            #pragma omp for schedule(static)
            for(int off=0;off<n*t;off++){
                const int i=off/t;
                auto &h=selected[off];
                if(sample)for(int k=0;k<W;k++)sample[off*W+k]=k<h.n?h.addr[k]:-1;
                if(!apply20(h,x+size_t(i)*F*32,xc.data()+i*F,z,zc,local+size_t(off)*M*H))errors++;
            }
        }

        return errors;
    }catch(...){return -2;}
}
