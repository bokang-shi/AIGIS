// Exact bit intersections. The only rounding is documented at the kernel boundary.
#include <cstdint>
#include <cstring>
#include <cstddef>
#include <algorithm>
#include <cmath>

using u8=std::uint8_t;
using u16=std::uint16_t;

inline int match(const u8 *a,const u8 *b) {
    int count=0;
    for(int i=0;i<256;i+=8){
        std::uint64_t p,q;
        std::memcpy(&p,a+i,8);
        std::memcpy(&q,b+i,8);
        count+=__builtin_popcountll(p&q);
    }
    return count;
}

extern "C" void sizes(int n,const u8 *x,u16 *totals,int threads) {
    #pragma omp parallel for schedule(static) num_threads(threads)
    for(int i=0;i<5*n;i++)totals[i]=match(x+256*i,x+256*i);
}

extern "C" void affinity(int n,int r,const u8 *x,const u8 *y,
                         const u16 *xc,const u16 *yc,u16 *dst,int threads) {
    #pragma omp parallel for collapse(2) schedule(static) num_threads(threads)
    for(int i=0;i<n;++i)for(int base=0;base<r;base+=128) {
        for(int j=base;j<std::min(base+128,r);++j){
            double total=0.;
            for(int a=0;a<5;++a) {
                int row=i*5+a,col=j*5+a;
                int p=match(x+256*row,y+256*col);
                int d=xc[row]+yc[col]-p;
                total+=(d>0 ? double(p)/double(d) : 1.);
            }
            double t=total*0.2;
            double result=std::min(1.,0.5*(t+t*t*t));
            dst[std::size_t(i)*r+j]=static_cast<u16>(std::floor(result*65535.+0.5));
        }
    }
}

