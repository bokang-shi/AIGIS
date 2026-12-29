// Exact chemistry-only Tanimoto search, deterministic ties by representative ID.
#include <cstdint>
#include <algorithm>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

extern "C" int joint_peers(
    const uint64_t* bits, const int32_t n, const int32_t k,
    const int32_t* group, const int32_t* index, const int32_t* offset,
    int32_t* ids, float* sims, const int32_t threads) {
    if (n < 1 || k < 1 || k > 64 || threads < 1) return -1;
    std::vector<int32_t> counts(n);
    for (int i = 0; i < n; ++i)
        for (int w = 0; w < 32; ++w) counts[i] += __builtin_popcountll(bits[32LL*i+w]);
    #pragma omp parallel for schedule(dynamic,32) num_threads(threads)
    for (int i = 0; i < n; ++i) {
        int32_t* out = ids + 1LL*i*k; float* score = sims + 1LL*i*k;
        const uint64_t* a = bits + 32LL*i;
        std::fill(out, out+k, -1); std::fill(score, score+k, -1.0f);
        for (int z = offset[group[i]]; z < offset[group[i]+1]; ++z) {
            int j = index[z];
            if (j == i) continue;
            int overlap = 0;
            const uint64_t* b = bits + 32LL*j;
            #pragma GCC unroll 8
            for (int w = 0; w < 32; ++w) overlap += __builtin_popcountll(a[w] & b[w]);
            int denom = counts[i] + counts[j] - overlap;
            float value = denom ? float(overlap)/float(denom) : 0.0f;
            // Members appear in increasing ID order, so exact ties keep the first.
            if (value <= score[k-1]) continue;
            int p = k-1;
            while (p > 0 && value > score[p-1]) {
                score[p] = score[p-1]; out[p] = out[p-1]; --p;
            }
            out[p] = j; score[p] = value;
        }
        for (int j = 0; j < k; ++j) if (out[j]<0) score[j]=0.0f;
    }
    return 0;
}
