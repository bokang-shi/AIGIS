// Restricted rewiring of historical carrier edges. Identities are local group
// addresses, never model features. Build each graph independently of other rows.
#include <algorithm>
#include <array>
#include <cstdint>
#include <unordered_map>
#include <map>
#include <vector>
#include <random>
#include <cmath>
#include <omp.h>
namespace {
constexpr int N=72, K=12, M=N*K;
using Group=std::vector<int>;
using Matrix=std::vector<Group>;
inline int bucket(int n){int k=0;for(;n>1;n>>=1)k++;return k;}
inline bool has(const Group& x,int t){
    for(int j:x)if(j/K==t)return true;
    return false;
}
inline int effect(int r){return r==1||r==3?1:(r==2||r==4?-1:0);}
struct Binding {int node=0,index=0;};
bool single(int width,int count,const int16_t* targets,const int32_t* profile,
    const uint8_t* channels,const int16_t* breadth,const float* similarity,
    const int32_t* decoy,int16_t* membership,float* value,int32_t* audit){
    Matrix direct;
    std::unordered_map<int,int> ledger;
    std::array<Binding,M> bind;
    for(int j=0;j<M;j++){
        int t=targets[j/K],p=profile[j];
        if(p<0){
            if(channels[j*6])return false;
            continue;
        }
        if(p>=count || t<0||t>=width || breadth[p]<=0 ||
           !channels[j*6]||channels[j*6]>6)return false;
        auto f=ledger.emplace(p,int(direct.size()));
        if(f.second)direct.emplace_back();
        int h=f.first->second;
        if(has(direct[h],j/K))return false;
        bind[j]={h,int(direct[h].size())};
        direct[h].push_back(j);
        membership[j*2]=h;
        ++audit[0];
    }
    audit[1]=int(direct.size());
    Matrix rewired=direct;
    std::map<int,Group> slices;
    for(auto& group:direct){
        int m=int(group.size());
        for(int j:group){
            value[10*j]=float(m-1);
            if(m>1){
                ++audit[2];
                // Receiver incidence, donor breadth octave, local degree and
                // source/sign count within each historical node all stay fixed.
                int key=(m*7+channels[j*6])*20+bucket(breadth[profile[j]]);
                slices[key].push_back(j);
            }
        }
    }
    std::mt19937 rng(795513);
    for(auto& slab:slices){
        auto& ids=slab.second;
        std::shuffle(ids.begin(),ids.end(),rng);
        int n=int(ids.size());
        for(int a=0;a<n-1;a++){
            int i=ids[a];const Binding u=bind[i];
            int r=std::min(32,n-1-a);
            for(int move=0;move<r;move++){
                const int b=a+move+1,j=ids[b];
                const Binding v=bind[j];
                if(u.node==v.node || has(rewired[u.node],j/K) || has(rewired[v.node],i/K))continue;
                std::swap(rewired[u.node][u.index],rewired[v.node][v.index]);
                std::swap(ids[a+1],ids[b]);
                audit[3]+=2;
                ++a;break;
            }
        }
    }
    for(int node=0;node<int(direct.size());node++){
        const Group& prev=direct[node];
        const Group& moved=rewired[node];
        if(prev.size()!=moved.size())return false;
        for(size_t a=0;a<moved.size();a++){
            int j=moved[a],r=prev[a];
            if(channels[j*6]!=channels[r*6] ||
               bucket(breadth[profile[j]])!=bucket(breadth[profile[r]]) ||
               value[j*10]!=value[r*10])return false;
            for(size_t b=0;b<a;b++)if(j/K==moved[b]/K)return false;
            membership[j*2+1]=node;
            if(int(membership[j*2])!=node){
                int equal=1;
                for(int i:direct[membership[j*2]])if(!has(moved,i/K))equal=0;
                audit[4]+=1-equal;
            }
        }
    }
    for(int b=0;b<3;b++){
        const Matrix& graph=(b==2?rewired:direct);
        for(auto& group:graph){
            if(group.size()<2)continue;
            for(int e:group){
                int t=targets[e/K];if(b==1)t=decoy[t];
                float mean=0,top=0,dose=0;
                for(int j:group)if(j!=e){
                    int u=targets[j/K];if(b==1)u=decoy[u];
                    float z=similarity[t*width+u];
                    mean+=z;top=std::max(top,z);dose+=z*effect(channels[j*6]);
                }
                float* result=value+10*e+1+3*b;
                result[0]=mean/float(group.size()-1);result[1]=top;
                result[2]=dose/float(group.size()-1);
            }
        }
    }
    return true;
}
}
extern "C" int graphs(int n,int width,int count,int threads,const int16_t* targets,
    const int32_t* profile,const uint8_t* channels,const int16_t* breadth,const float* similarity,
    const int32_t* decoy,int16_t* membership,float* value,int32_t* audit){
    int failed=0;
    #pragma omp parallel for schedule(dynamic,8) num_threads(threads) reduction(+:failed)
    for(int i=0;i<n;i++){
        bool ok=single(width,count,targets+i*N,profile+i*M,channels+i*M*6,breadth,similarity,decoy,
                  membership+i*M*2,value+i*M*10,audit+i*5);
        failed+=!ok;
    }
    return failed;
}
