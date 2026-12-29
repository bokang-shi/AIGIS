#include <cstdint>
#include <cstddef>
extern "C" void historical(int n,int p,const uint64_t*fp,const uint16_t*size,
                            const int32_t*idx,const int32_t*landmarks,double*out,int power){
    for(int i=0;i<n;i++){
        const uint64_t* x=fp+size_t(idx[i])*160;
        const uint16_t* a=size+size_t(idx[i])*5;
        for(int j=0;j<p;j++){
            const uint64_t* y=fp+size_t(landmarks[j])*160;
            const uint16_t* b=size+size_t(landmarks[j])*5;
            double val=0.;
            for(int k=0;k<5;k++){
                int dot=0;
                for(int l=0;l<32;l++)
                    dot+=__builtin_popcountll(x[k*32+l]&y[k*32+l]);
                int total=a[k]+b[k]-dot;
                double s=total?double(dot)/total:0.;
                val+=power==1?s:s*s;
            }
            out[size_t(i)*p+j]=val*.2;
        }
    }
}
