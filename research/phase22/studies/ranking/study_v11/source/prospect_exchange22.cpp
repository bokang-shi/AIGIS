// Exact packed Tanimotos and unlabeled historical-analogue messages.
// Each call concerns one molecular library. Membership and canonical owner
// ordering are supplied by the caller. No study response appears in this API.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <vector>

using u64=uint64_t;
namespace {
constexpr int V=5, H=32, D=64, T=2117, S=16, K=24, EXTRA=16, L=D+EXTRA;
constexpr int BASE=64, J=48;
using Pair=std::pair<float,int>;
inline int count(const u64* a,const u64* b){
    int z=0;
    for(int k=0;k<H;k++) z+=__builtin_popcountll(a[k]&b[k]);
    return z;
}
}
extern "C" void link_chem(int n,const u64* fp,int32_t* peer,float* affinity) {
    std::vector<std::array<int,V>> number(n);
    for(int q=0;q<n;q++) for(int j=0;j<V;j++){
        const u64* p=fp+(size_t(q)*V+j)*H;
        number[q][j]=count(p,p);
    }
    std::vector<Pair> list;
    std::vector<std::array<float,V>> sims(n);
    list.reserve(n);
    for(int i=0;i<n;i++){
        const u64* a=fp+(size_t(i)*V)*H;list.clear();
        for(int k=0;k<n;k++){
            if(k==i)continue;
            const u64* b=fp+(size_t(k)*V)*H;
            float total=0,lo=1,hi=0;
            for(int j=0;j<V;j++){
                int hit=count(a+j*H,b+j*H);
                float v=float(hit)/std::max(1,number[i][j]+number[k][j]-hit);
                sims[k][j]=v;
                total+=v;lo=std::min(lo,v);hi=std::max(hi,v);
            }
            // Reward consensus across descriptions without discarding the
            // strongest single description of a local chemical change.
            list.emplace_back(-(.15f*total+.10f*lo+.15f*hi),k);
        }
        std::partial_sort(list.begin(),list.begin()+K,list.end());
        for(int j=0;j<K;j++){
            int k=list[j].second;
            size_t p=size_t(i)*K+j;
            peer[p]=k;affinity[p*(V+1)]=-list[j].first;
            for(int v=0;v<V;v++)affinity[p*(V+1)+v+1]=sims[k][v];
        }
    }
}
extern "C" void exchange(int n,int nall,const int32_t* focus,const int32_t* representative,const int32_t* peer,
    const float* affinity,const int16_t* target,const float* feature,
    const float* prevalence,int16_t* output,float* extra) {
    std::vector<std::array<float,J>> book(T);
    std::vector<int> active;std::array<int,T> direct;
    direct.fill(-1);
    std::vector<Pair> added;added.reserve(K*S);
    for(int i=0;i<n;i++){
        active.clear();added.clear();
        const int query=focus[i];
        const int16_t* base=target+size_t(query)*D;
        int16_t* chosen=output+size_t(i)*L;
        std::fill(chosen,chosen+L,-1);
        for(int j=0;j<D;j++){
            chosen[j]=base[j];
            if(base[j]>=0)direct[base[j]]=j;
        }
        const float peak=affinity[size_t(i)*K*(V+1)];
        float norm=0,shortnorm=0,weight[K],broad[K],close=0;
        for(int j=0;j<K;j++){
            const size_t z=size_t(i)*K+j;
            const float sim=affinity[z*(V+1)];
            weight[j]=std::pow(std::max(.02f,sim),3.5f)*std::exp(10.f*(sim-peak));
            broad[j]=std::max(.02f,sim)*std::max(.02f,sim);
            norm+=weight[j];shortnorm+=broad[j];
            close+=sim>=.55f;
        }
        for(int j=0;j<K;j++){
            const size_t z=size_t(i)*K+j;
            const int q=peer[z];
            const float* similarity=affinity+z*(V+1);
            const float w=weight[j]/norm;
            const float g=broad[j]/shortnorm;
            for(int k=0;k<S;k++){
                const size_t pos=size_t(q)*D+k;
                int t=target[pos];if(t<0)continue;
                float* a=book[t].data();
                if(a[0]==0)active.push_back(t);
                const float* e=feature+pos*BASE;
                const float p=std::max(std::expm1(e[0])/500.f,1.e-10f);
                a[0]+=1;a[1]+=w;a[2]+=g;
                a[3]+=p*w;a[4]+=p*g;a[5]+=w*float(k==0);a[6]+=g*float(k==0);
                a[7]+=w*float(k<3);a[8]+=w/(1.f+k);
                a[9]=std::max(a[9],similarity[0]);
                a[10]=std::max(a[10],p);
                a[11]=std::max(a[11],w*p);
                a[12]+=p*p*w;a[13]+=p*w*w;
                a[14]+=w*float(j<4);a[15]+=w*float(j<4)*p;
                a[16]=std::max(a[16],float(j==0)*p);
                a[17]=std::max(a[17],float(j==0)/(1.f+k));
                for(int u=0;u<V;u++)a[18+u]=std::max(a[18+u],similarity[1+u]);
                // Within each sign the relative offsets are
                // nearest match, broad mass, report support, potency,
                // document breadth and scaffold count.
                constexpr int cols[18]={1,3,4,6,8,10,12,14,18,22,23,30,35,37,39,47,51,52};
                for(int u=0;u<18;u++)a[23+u]+=w*e[cols[u]];
            }
        }
        for(int t:active)if(direct[t]<0){
            const auto& a=book[t];
            added.emplace_back(-(.45f*a[3]+.22f*a[4]+.15f*a[5]+.18f*a[8]),t);
        }
        const int keep=std::min<int>(EXTRA,added.size());
        std::partial_sort(added.begin(),added.begin()+keep,added.end());
        for(int j=0;j<keep;j++)chosen[D+j]=added[j].second;
        for(int j=0;j<L;j++){
            const int t=chosen[j];if(t<0)continue;
            float* to=extra+(size_t(i)*L+j)*J;
            const auto& a=book[t];
            std::copy(a.begin(),a.end(),to);
            const float a1=std::max(.00001f,a[1]);
            for(int k=23;k<=40;k++)to[k]/=a1;
            to[0]=std::log1p(a[0]);
            to[41]=peak;to[42]=close/float(K);to[43]=a[1]-a[2];
            float volume=prevalence[t];
            size_t origin=size_t(representative[i])*D;
            for (int u=0;u<S;u++)if(target[origin+u]==t)
                volume-=std::expm1(feature[(origin+u)*BASE])/500.f;
            volume=std::max(0.f,volume)/float(nall-1);
            to[44]=std::log1p(500.f*a[3])-std::log1p(500.f*volume);
            to[45]=j>=D;to[46]=a[3]/a1;
            to[47]=a[3]/(.0001f+a[11]);
        }
        for(int j=0;j<D;j++) if(base[j]>=0)direct[base[j]]=-1;
        for(int t:active)book[t].fill(0.f);
    }
}
