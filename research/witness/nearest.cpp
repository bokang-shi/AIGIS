// Optional accelerator for the development build. Query inference also works with NumPy.
// Compile with an optimising C++17 compiler, native popcount and floating-point contraction off.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>
#include <cmath>

#if defined(_WIN32)
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

namespace {
constexpr int width = 128, axes = 5, words = 32, proteins = 2637;
struct Hit { float value, morgan, views; int id; };
inline float common(const uint64_t *a, const uint64_t *b) {
    int n = 0;
    for (int i = 0; i != words; ++i) n += __builtin_popcountll(a[i] & b[i]);
    return float(n);
}
inline void top(std::vector<Hit>& hits, int query, int* id, float* m, float* v) {
    auto higher = [](const Hit& a, const Hit& b) {
        return a.value > b.value || (a.value == b.value && a.id < b.id);
    };
    if (hits.size() > width)
        std::nth_element(hits.begin(), hits.begin()+width, hits.end(), higher);
    std::sort(hits.begin(), hits.begin()+width, higher);
    for (int j = 0; j < width; ++j) {
        const auto& h = hits[j];
        const int k = query*width + j;
        id[k]=h.id; m[k]=h.morgan; v[k]=h.views;
    }
}
}

// Historical data are kept in two non-interacting strata. Exclusions are by
// connected component or scaffold, outer fold, and exact Morgan fingerprint.
extern "C" EXPORT int nearest(int nq, int nr, const uint64_t* q, const uint64_t* ref,
    const float* qc, const float* rc, const int* q_group, const int* r_group,
    const int* q_fold, const int* r_fold, const int* q_bank, const int* r_bank,
    const int* ids16, const float* coeff, const float* profiles,
    int* ci, float* cm, float* cv, int* pi, float* pm, float* pv) {
    std::vector<Hit> chemical, pharmacology;
    chemical.reserve(nr); pharmacology.reserve(nr);
    for (int i = 0; i < nq; ++i) {
        chemical.clear(); pharmacology.clear();
        for (int j = 0; j < nr; ++j) {
            if (q_bank[i] != r_bank[j] || q_group[i] == r_group[j] || q_fold[i] == r_fold[j])
                continue;
            float total = 0.f, morgan = 0.f;
            for (int u = 0; u < axes; ++u) {
                int a = axes*i + u, b = axes*j + u;
                float overlap = common(q + words*a, ref + words*b);
                float jaccard = overlap / std::max(1.f, qc[a]+rc[b]-overlap);
                if (u == 0) morgan = jaccard;
                total += 2.f*jaccard/(1.+jaccard);
            }
            if (morgan > .999999f) continue;
            float views = total*.2f;
            // Match the single rounding of the fitted native retrieval kernel.
            float s = std::fma(views, .68f, .32f*morgan);
            chemical.push_back({s, morgan, views, j});
            float cosine = 0.f;
            for (int u = 0; u < 16; ++u) {
                const int k = 16*i + u;
                cosine = std::fma(coeff[k], profiles[j*proteins + ids16[k]], cosine);
            }
            float p = std::fma(.66f, s, .34f*cosine);
            pharmacology.push_back({p, morgan, (p-.32f*morgan)/.68f, j});
        }
        if (chemical.size() < width) return i+1;
        top(chemical,i,ci,cm,cv); top(pharmacology,i,pi,pm,pv);
    }
    return 0;
}
