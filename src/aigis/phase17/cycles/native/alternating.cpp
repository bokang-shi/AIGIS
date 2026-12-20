// Reversible randomisation conditional on every observed response margin.
// Supply only edges belonging to alternating cycles, with compact vertex IDs.
// The order of outgoing edges can differ after a move. Uniform choice over
// outgoing edges makes the probability of a labelled path independent of it.
#include <random>
#include <vector>
#include <algorithm>
#include <cstdint>

extern "C" int cycle_draws(int m, int n, const int* a, const int* b,
                           const int* labels, int draws, int burn, int gap,
                           std::uint64_t seed, int* output) {
    if (n < 2 || m < 1 || draws < 1 || gap < 1 || burn < 0) return 1;
    std::vector<std::vector<int>> edges(n);
    std::vector<int> y(labels,labels+m), path(n), slots(n), used(n,-1), passed(n);
    for (int i=0;i<m;++i) {
        if (a[i]<0 || a[i]>=n || b[i]<0 || b[i]>=n || (y[i]!=0 && y[i]!=1)) return 2;
        edges[y[i]?a[i]:b[i]].push_back(i);
    }
    for (auto const& v: edges) if (v.empty()) return 3;
    std::mt19937_64 rng(seed);
    auto pick=[&](int s){ return std::uniform_int_distribution<int>(0,s-1)(rng); };
    auto jump=[&]() {
        if (pick(5)==0) return;  // maintain aperiodicity for single cycles
        int cur=pick(n), k=0;
        while (used[cur]<0) {
            int j=pick((int)edges[cur].size());
            int e=edges[cur][j];
            path[k]=cur;
            slots[k]=j;
            passed[k]=e;
            used[cur]=k++;
            cur=y[e]?b[e]:a[e];
        }
        int root=used[cur];
        // Replace the outgoing edge at each cycle vertex by its incoming edge.
        // The same walk prefix with the reversed cycle is equally probable.
        for (int j=root;j<k;++j) {
            edges[path[j]][slots[j]]=passed[j>root?j-1:k-1];
            y[passed[j]]=1-y[passed[j]];
        }
        for (int i=0;i<k;++i) used[path[i]]=-1;
    };
    for (int j=0;j<burn;++j) jump();
    for (int row=0;row<draws;++row) {
        for (int j=0;j<gap;++j) jump();
        std::copy(y.begin(),y.end(),output+(std::size_t)row*m);
    }
    return 0;
}
