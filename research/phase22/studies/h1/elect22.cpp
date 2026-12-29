// One query, one unlabelled roster. Method scores never cross estimator boundaries.
#include <cmath>
#include <algorithm>
#include <vector>
#include <numeric>
#include <array>
#include <cstdint>
#include <omp.h>
namespace {
constexpr int U=2637, K=10, D=32, N=12, P=7;
inline float squish(float z){return 1.f/(1.f+std::exp(-z));}
struct Cell {
    float own=0.f,mean=0.f,avg=0.f,rank=0.f,trust=0.f,unique=0.f,central=0.f;
    int count=0,first=0;
    std::array<float,P> score;
};
}
extern "C" void cast(int n,int L,int nt,const int16_t* slate,const int32_t* address,
    const float* value,int16_t* out) {
    float weight[K];
    for(int k=0;k<K;k++)weight[k]=std::pow(float(k+1),-1.2f);
    #pragma omp parallel num_threads(nt)
    {
        std::vector<Cell> table(U);
        std::array<int,(N+1)*K> visited,order;
        #pragma omp for schedule(dynamic,40)
        for(int q=0;q<n;q++)for(int j=0;j<L;j++){
            int v=0;
            const int32_t* ix=address+(q*L+j)*D;
            const float* strength=value+(q*L+j)*D;
            int16_t* pos=out+((size_t(q)*L+j)*P)*K;
            int peers=0;
            while(peers<N&&ix[peers]>=0)peers++;
            if(!peers){
                for(int k=0;k<P;k++)std::copy(slate+q*K,slate+q*K+K,pos+k*K);
                continue;
            }
            for(int i=0;i<K;i++){
                int t=slate[K*q+i];
                visited[v++]=t;table[t].own=weight[i];
            }
            float mix[N],like[N],support[N],z=0,b=0,ws=0,g=0;
            for(int h=0;h<peers;h++){
                float sim=strength[h];
                mix[h]=sim*sim;
                z+=mix[h];
                like[h]=mix[h]*squish((sim-.33f)*22.f);
                b+=like[h];ws+=like[h]*like[h];
                float agree=0;
                for(int i=0;i<K;i++){
                    int t=slate[K*ix[h]+i];
                    agree+=std::min(table[t].own,weight[i]);
                }
                support[h]=agree;
                g+=like[h]*(.10f+agree);
            }
            float reliability=squish((strength[0]-.43f)*18.f)*
                               std::min(1.f,b*b/std::max(3.f*ws,1.e-12f));
            float corroboration=0;
            for(int h=0;h<peers;h++){
                float p=mix[h]/std::max(z,1.e-7f);
                float a=like[h]/std::max(b,1.e-8f);
                corroboration+=a*support[h];
                for(int i=0;i<K;i++){
                    int t=slate[K*ix[h]+i];auto& r=table[t];
                    if(!r.count&&r.own==0.f)visited[v++]=t;
                    ++r.count;r.first+=(i==0);
                    r.mean+=weight[i];r.avg+=p*weight[i];r.rank+=a*weight[i];
                    r.central+=a;
                    // Remove the proposed target from the specificity witness.
                    float leave=std::max(0.f,support[h]-std::min(weight[i],r.own));
                    r.trust+=like[h]*(.10f+leave)*weight[i]/std::max(g,1.e-8f);
                    if(h==0)r.unique=weight[i];
                }
            }
            float gain=reliability*(.35f+.95f*squish((corroboration-.65f)*3.f));
            for(int k=0;k<v;k++){
                auto& r=table[visited[k]];
                float offer=(r.count>=2||r.own>0.f)?1.f:.08f;
                float head=std::min(1.f,.25f*r.first+.75f*r.central);
                float joint=1.6f*gain*r.trust*offer;
                r.score={r.own+r.mean,r.own+r.avg,r.own+r.unique,
                         r.own+reliability*r.rank,
                         r.own+gain*(.88f*r.rank+.12f*r.central)*offer,
                         r.own+joint,
                         r.own+gain*(.85f*r.trust+.75f*r.rank)*offer*(.88f+.55f*head)};
            }
            for(int k=0;k<P;k++){
                std::copy(visited.begin(),visited.begin()+v,order.begin());
                auto before=[&](int u,int v){
                    float a=table[u].score[k],b=table[v].score[k];
                    if(a!=b)return a>b;
                    if(table[u].own!=table[v].own)return table[u].own>table[v].own;
                    return u<v;
                };
                std::partial_sort(order.begin(),order.begin()+K,order.begin()+v,before);
                std::copy(order.begin(),order.begin()+K,pos+k*K);
            }
            for(int k=0;k<v;k++)table[visited[k]]=Cell{};
        }
    }
}
