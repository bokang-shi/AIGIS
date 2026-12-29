// Exact common set sizes and the original five-view Dice sum.
// Neither the compressed byte order nor the within-byte bit order matters.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cstddef>
using byte = std::uint8_t;

static inline int population(const byte* a, const byte* b) {
    int total=0;
    for(int h=0;h<256;h+=8) {
        std::uint64_t x,y;
        std::memcpy(&x,a+h,sizeof(x));
        std::memcpy(&y,b+h,sizeof(y));
        total+=__builtin_popcountll(x&y);
    }
    return total;
}

extern "C" void totals(int n,const byte* a,float* dst,int nt) {
    #pragma omp parallel for schedule(static) num_threads(nt)
    for(int j=0;j<n*5;++j) {
        const byte* x=a+(std::size_t)256*j;
        dst[j]=static_cast<float>(population(x,x));
    }
}

// The float32, view-by-view addition sequence here is for the older
// response generator. The neighbour channel only consumes exact integers.
// Optional outputs are indicated by null pointers.
extern "C" void counts(int m,int n,const byte* a,const byte* b,
                        const float* ca,const float* cb,float* hits,float* dice,int nt) {
    #pragma omp parallel for collapse(2) schedule(static) num_threads(nt)
    for(int i=0;i<m;++i)for(int start=0;start<n;start+=256) {
        for(int j=start;j<std::min(n,start+256);++j) {
            float sum=0;
            for(int p=0;p<5;++p) {
                const byte* x=a+(std::size_t)(5*i+p)*256;
                const byte* y=b+(std::size_t)(5*j+p)*256;
                int h=population(x,y);
                if(hits)hits[(std::size_t)(p*m+i)*n+j]=static_cast<float>(h);
                if(dice)sum+=static_cast<float>(h*2)/std::max(1.f,ca[5*i+p]+cb[5*j+p]);
            }
            if(dice)dice[(std::size_t)i*n+j]=sum;
        }
    }
}
