// Small five-view Gram matrices for the assigned 24 speakers and the listener.
// All counts come from the caller's packed molecular fingerprints.
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {
constexpr int channels = 5;
constexpr int words = 32;
constexpr int limit = 25;
constexpr double weight[channels] = {
    .7*.6288+.3*.10, .7*.1044+.3*.34, .7*.1044+.3*.18,
    .7*.0812+.3*.22, .7*.0812+.3*.16
};
struct Finger {
    std::uint64_t bits[channels][words];
    int totals[channels];
};
inline void decode(const std::uint8_t *bytes, Finger &f) {
    std::memcpy(f.bits,bytes,sizeof(f.bits));
    for (int k=0;k<channels;++k) {
        int n=0;
        for (int w=0;w<words;++w) n+=__builtin_popcountll(f.bits[k][w]);
        f.totals[k]=n;
    }
}
inline double equation(const Finger &a,const Finger &b) {
    double result=0.;
    for (int k=0;k<channels;++k) {
        int both=0;
        for (int w=0;w<words;++w) both+=__builtin_popcountll(a.bits[k][w]&b.bits[k][w]);
        const int sum=a.totals[k]+b.totals[k]-both;
        if (sum>0) result+=weight[k]*(double(both)/double(sum));
    }
    return result*result;
}
}
extern "C" int coherence(int n,int size,const std::uint8_t *fp,const std::int32_t *neighbors,double *gram) {
    if (n<1 || size<1 || size>=limit || !fp || !neighbors || !gram) return 1;
    const int m=size+1;
    std::array<Finger,limit> members{};
    bool valid[limit]{};
    for (int row=0;row<n;++row) {
        const std::size_t base=std::size_t(row)*size;
        for (int i=0;i<m;++i) {
            const int source=i==0?row:neighbors[base+i-1];
            if (source<-1 || source>=n || (i>0 && source==row)) return 2;
            valid[i]=source>=0;
            if (valid[i]) decode(fp+std::size_t(source)*channels*256,members[i]);
        }
        double *result=gram+std::size_t(row)*m*m;
        for (int i=0;i<m;++i) {
            for (int j=0;j<=i;++j) {
                const double s=valid[i] && valid[j]?equation(members[i],members[j]):0.;
                result[i*m+j]=s;
                result[j*m+i]=s;
            }
        }
    }
    return 0;
}
