// Exact fixed-membership AP plus pair-contrast search.
// Each row ranks the same molecular targets under all its trade-off weights.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>
#ifdef _WIN32
#define RE_EXPORT __declspec(dllexport)
#else
#define RE_EXPORT
#endif

extern "C" RE_EXPORT int pair_orders(int rows, int k, int m,
 const double *one, const double *two, const double *pref,
 const double *coefficients, std::uint8_t *output) {
    if(rows<0 || k<1 || k>12 || m<1 || m>128)return 1;
    const int states=1<<k;
    std::vector<int> previous(states),first(states);
    std::vector<double> reciprocal(states);
    for(int s=1; s<states; ++s){
        int left=s&(s-1), index=0;
        for(int mask=s^left; mask>1; mask>>=1)++index;
        first[s]=index;previous[s]=left;
        reciprocal[s]=1.0/(1+__builtin_popcount(static_cast<unsigned>(left)));
    }
    std::vector<double> incident(k*states), competition(k*states), best(states*m);
    std::vector<std::uint8_t> trace(states*m);
    for(int r=0;r<rows;++r){
        const auto x=one+static_cast<std::size_t>(r)*k;
        const auto y=two+static_cast<std::size_t>(r)*k*k;
        const auto c=pref+static_cast<std::size_t>(r)*k*k;
        for(int i=0; i<k; ++i){
            incident[i]=x[i];competition[i]=0.;
        }
        for(int s=1;s<states;++s){
            const int left=previous[s], j=first[s];
            // Sum over targets in the prefix, ending with target i.
            for(int i=0;i<k;++i){
                incident[s*k+i]=incident[left*k+i]+y[j*k+i];
                competition[s*k+i]=competition[left*k+i]+c[j*k+i];
            }
            auto values=&best[s*m];
            auto chosen=&trace[s*m];
            int bit=1<<(k-1);
            bool init=true;
            for(int i=k-1;i>=0;--i,bit>>=1){
                if(!(s&bit))continue;
                const int u=s^bit;
                const double ap=incident[u*k+i]*reciprocal[s];
                const double score=competition[u*k+i];
                const auto prev=&best[u*m];
                for(int h=0;h<m;++h){
                    const double next=prev[h]+ap+coefficients[h]*score;
                    if(init || next>values[h]+1.e-13){
                        values[h]=next;
                        chosen[h]=static_cast<std::uint8_t>(i);
                    }
                }
                init=false;
            }
        }
        for(int h=0;h<m;++h){
            int s=states-1;
            auto dest=output+(static_cast<std::size_t>(r)*m+h)*k;
            for(int t=k-1;t>=0;--t){
                const int i=trace[s*m+h];
                dest[t]=static_cast<std::uint8_t>(i);
                s^=(1<<i);
            }
            if(s)return 2;
        }
    }
    return 0;
}
