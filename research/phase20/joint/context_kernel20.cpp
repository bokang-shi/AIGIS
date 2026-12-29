// Two complementary, exact, directed fingerprint neighbourhoods.
// Receiver order and the available canonical sender list are supplied explicitly.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>
using U = std::uint64_t;
constexpr int channels = 5, words = 32, stride = channels * words;

// Packed input is contiguous unsigned 64-bit words. Byte order is immaterial.
static inline int mass(const U *a) {
    int result = 0;
    #pragma omp simd reduction(+:result)
    for(int i=0; i<words; ++i) result += __builtin_popcountll(a[i]);
    return result;
}
static inline int shared(const U *a, const U *b) {
    int result = 0;
    #pragma omp simd reduction(+:result)
    for(int i=0; i<words; ++i) result += __builtin_popcountll(a[i] & b[i]);
    return result;
}

struct Edge {
    int index;
    double primary, secondary;
    float sim[channels];
};

extern "C" int search20(
    int n, int nref, int k, const U *matrix, const int *ref,
    const int *exclude, const unsigned char *clear,
    int *out, float *values)
{
    if(n<1 || n>200000 || nref<0 || nref>n || k<1 || k>128) return 1;
    std::vector<int> bits(n*channels);
    for(int i=0;i<n*channels;++i) bits[i]=mass(matrix+i*words);
    for(int j=0;j<nref;++j)
        if(ref[j]<0 || ref[j]>=n || !clear[ref[j]]) return 2;
    std::vector<Edge> a(nref);
    const double primary[channels]={.6288,.1044,.1044,.0812,.0812};
    const double secondary[channels]={.10,.34,.18,.22,.16};
    const auto by_first = [](const Edge& x, const Edge& y) {
        return (x.primary>y.primary) || (x.primary==y.primary && x.index<y.index);
    };
    const auto by_second = [](const Edge& x, const Edge& y) {
        return (x.secondary>y.secondary) || (x.secondary==y.secondary && x.index<y.index);
    };
    for(int i=0;i<n;++i){
        if(!clear[i]) continue;
        int candidates=0;
        for(int s=0;s<nref;s++){
            const int j=ref[s];
            if(exclude[i]==exclude[j]) continue;
            Edge &e=a[candidates++];
            e.index=s;
            e.primary=0.;
            e.secondary=0.;
            for(int c=0;c<channels;c++){
                const int common=shared(matrix+i*stride+c*words,matrix+j*stride+c*words);
                const int size=bits[i*channels+c]+bits[j*channels+c]-common;
                const double score=double(common)/double(std::max(1,size));
                e.primary+=score*primary[c];
                e.secondary+=score*secondary[c];
                e.sim[c]=float(score);
            }
        }
        const int first=std::min(k,candidates), all=std::min(2*k,candidates);
        std::partial_sort(a.begin(),a.begin()+first,a.begin()+candidates,by_first);
        std::partial_sort(a.begin()+first,a.begin()+all,a.begin()+candidates,by_second);
        for(int r=0;r<all;r++){
            const int x=i*2*k+r;
            out[x]=ref[a[r].index];
            std::copy(a[r].sim,a[r].sim+channels,values+x*channels);
        }
    }
    return 0;
}
