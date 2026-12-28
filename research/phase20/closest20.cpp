// Exact historical nearest active for a specified set of query-target diagnostics.
#include <cstdint>
#include <algorithm>
#include <cstring>

static inline unsigned int common(const std::uint8_t* a, const std::uint8_t* b) {
    unsigned int shared = 0;
    for (int j=0; j<256; j+=8) {
        std::uint64_t u, v;
        std::memcpy(&u, a+j, sizeof u);
        std::memcpy(&v, b+j, sizeof v);
        shared += __builtin_popcountll(u & v);
    }
    return shared;
}

extern "C" void closest(int n, const std::uint8_t* q, const std::uint8_t* x,
    const int* qcount, const int* xcount, const int* query, const int* target,
    const int* start, const int* addresses, int* out) {
    #pragma omp parallel for schedule(dynamic,32)
    for (int k=0; k<n; ++k) {
        int i=query[k],t=target[k],num=0,den=1;
        const auto* row=q + std::size_t(i)*256;
        for (int j=start[t]; j<start[t+1]; ++j) {
            int h=addresses[j], a=qcount[i], b=xcount[h];
            if (std::min(a,b)*den <= std::max(a,b)*num) continue;
            int s=common(row, x+std::size_t(h)*256);
            int u=a+b-s;
            if (s*den > num*u) {num=s; den=u;}
        }
        out[2*k]=num;
        out[2*k+1]=den;
    }
}
