// Five exact intersection counts per test/history pair.
#include <cstdint>
#include <cstddef>
extern "C" void intersection(int n,int q,const uint64_t* fp,uint16_t *out){
    #pragma omp parallel for schedule(dynamic,1)
    for(int i=0;i<q;i++){
        const uint64_t* query=fp+size_t(n+i)*160;
        for(int h=0;h<n;h++){
            const uint64_t* bank=fp+size_t(h)*160;
            uint16_t* p=out+(size_t(i)*n+h)*5;
            for(int k=0;k<5;k++){
                int sum=0;
                for(int b=0;b<32;b++)
                    sum+=__builtin_popcountll(query[k*32+b]&bank[k*32+b]);
                p[k]=uint16_t(sum);
            }
        }
    }
}
