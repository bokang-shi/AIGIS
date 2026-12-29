// Select complementary support for a molecule-receptor score.
// No screen measurements are needed. All evidence comes from prior registrations.
#include <omp.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>
struct Choice {
    int index;
    int frame;
    float main, detail, profile;
};
constexpr int H=60130,T=424,Q=947,V=9,K=16;
extern "C" void match(int threads, const float* sim, const int* query, const int* frame,
    const int* cut, const int* slot, int *out) {
    #pragma omp parallel for num_threads(threads) schedule(dynamic,1)
    for(int q=0;q<Q;++q) {
        std::vector<Choice> bank;bank.reserve(16384);
        for(int t=0;t<T;++t){
            int *dest=out+(q*T+t)*K;
            bank.clear();
            for(int h=cut[t];h<cut[t+1];++h){
                int i=slot[h], r=query[i];
                auto s=[&](size_t v){return sim[(v*Q+q)*H+r];};
                float affinity=.16f*s(0)+.22f*s(1)+.12f*s(2)+.12f*s(3)+.08f*s(4)+.04f*s(5)
                               +.12f*s(6)+.08f*s(7)+.06f*s(8);
                float detail=.5f*s(6)+.3f*s(1)+.2f*s(3);
                float profile=.5f*s(8)+.3f*s(7)+.2f*s(2);
                bank.push_back({i,frame[r],affinity,detail,profile});
            }
            if(bank.empty())continue;
            auto order=[](const Choice&a,const Choice&b){
                if(a.main!=b.main)return a.main>b.main;
                return a.index<b.index;
            };
            std::sort(bank.begin(),bank.end(),order);
            int n=0;
            int visited[K];
            auto add=[&](const Choice&r,bool different){
                if(n==K)return false;
                for(int j=0;j<n;j++)if(dest[j]==r.index||(different&&visited[j]==r.frame))return false;
                dest[n]=r.index;visited[n]=r.frame;++n;
                return true;
            };
            for(auto&r:bank){add(r,false);if(n>=6)break;}
            for(auto&r:bank){add(r,true);if(n>=10)break;}
            for(int m=0;m<2;++m)for(int p=0;p<3;++p) {
                int j=-1;
                float best=-10.f;
                for(auto&r:bank){
                    float s=m?r.profile:r.detail;
                    if(s<=best)continue;
                    if(std::find(dest,dest+n,r.index)==dest+n){
                        j=&r-bank.data();best=s;
                    }
                }
                if(j>=0)add(bank[j],false);
            }
            for(auto&r:bank){if(n==K)break;add(r,false);}
        }
    }
}
