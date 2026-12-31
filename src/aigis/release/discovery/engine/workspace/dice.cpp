// CPU reference. Process fixed five-view donor fingerprints without self matches.
#include <cstdint>
#include <algorithm>
#include <cstring>
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
extern "C" EXPORT int scan24(int n,int m,const uint8_t* A,const uint8_t* B,
                             const uint16_t* countA,const uint16_t* countB,
                             const int32_t* excluded,float* out) {
    if(n<1||m<1||!A||!B||!countA||!countB||!out||!excluded)return 1;
    for(int i=0;i<n;++i) {
        const uint8_t* a=A+1280ULL*i;
        for(int j=0;j<m;++j) {
            const uint8_t* b=B+1280ULL*j;
            float r=0.f,avg=0.f;
            for(int k=0;k<5;++k) {
                int s=0;
                for(int h=0;h<256;h+=8) {
                    uint64_t av,bv;
                    std::memcpy(&av,a+k*256+h,8);
                    std::memcpy(&bv,b+k*256+h,8);
                    s+=__builtin_popcountll(av&bv);
                }
                float score=2.f*s/std::max(1,int(countA[i*5+k])+int(countB[j*5+k]));
                avg+=score;
                if(!k)r=score;
            }
            out[(i*2)*m+j]=j==excluded[i]?-1.f:avg*.2f;
            out[(i*2+1)*m+j]=j==excluded[i]?-1.f:r;
        }
    }
    return 0;
}
