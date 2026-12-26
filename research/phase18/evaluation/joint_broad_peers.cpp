// Development audit only. Library partitions are assigned before this call.
// No protein scores or assay outcomes are inputs to the chemical graph.
#include <algorithm>
#include <cstdint>
#include <vector>
namespace {
constexpr int Modes=9;
constexpr int Slots=12;
constexpr int Width=8;
inline void push(float value, int id, float *score, int32_t *index) {
    if (value<=score[Slots-1]) return;
    int pos=Slots-1;
    while (pos && value>score[pos-1]) {
        score[pos]=score[pos-1];
        index[pos]=index[pos-1];
        --pos;
    }
    score[pos]=value;
    index[pos]=id;
}
}
extern "C" int harvest(const uint64_t *bits, const int32_t n,
        const int32_t *info, const int32_t *who, const int32_t length,
        const int32_t *historical, int32_t *indices, float *sims, int threads) {
    if (n<1 || length>n || length<1 || threads<1 || threads>8) return -1;
    std::vector<int> pop(n);
    for (int i=0;i<n;++i) {
        for(int j=0;j<32;++j) pop[i]+=__builtin_popcountll(bits[32LL*i+j]);
    }
    #pragma omp parallel for schedule(dynamic,16) num_threads(threads)
    for (int i=0;i<n;++i) {
        const uint64_t *a=bits+32LL*i;
        const int32_t *r=info+Width*i;
        int32_t *dest=indices+Slots*Modes*i;
        float *values=sims+Slots*Modes*i;
        std::fill(dest,dest+Slots*Modes,-1);
        std::fill(values,values+Slots*Modes,-1.0f);
        for (int id=0;id<length;++id) {
            int j=who[id];
            const int32_t *s=info+Width*j;
            const bool ordinary=historical[id]&1;
            const bool prior=historical[id]&2;
            const bool hold=prior && r[7];
            const bool standard=ordinary && r[0]!=s[0];
            if (!standard && !hold) continue;
            const uint64_t *b=bits+32LL*j;
            int overlap=0;
            #pragma GCC unroll 8
            for(int u=0;u<32;++u) overlap+=__builtin_popcountll(a[u]&b[u]);
            int denom=pop[i]+pop[j]-overlap;
            float value=denom?float(overlap)/float(denom):0.f;
            auto emit=[&](int k){push(value,j,values+Slots*k,dest+Slots*k);};
            if (standard) {
                emit(0);
                if (r[1]==s[1]) emit(1);
                if (r[2]!=s[2]) emit(2);
                if (r[3]==s[3]) emit(3);
                if (r[4]==s[4]) emit(4);
                if (r[5]==s[5]) emit(5);
                if (r[6]==s[6]) emit(6);
                if (r[1]!=s[1]) emit(8);
            }
            if (hold) emit(7);
        }
        for(int u=0;u<Slots*Modes;++u) if(dest[u]<0)values[u]=0.f;
    }
    return 0;
}
