// Z and its transpose on observed edges only. A worker owns whole receptors.
#include <omp.h>
#include <cstdint>

extern "C" void cycle20(int threads,int n,int p,int adjoint,const int32_t* ptr,
        const int32_t* items,const double* matrix,const double* input,double* output){
    #pragma omp parallel for num_threads(threads) schedule(dynamic,4)
    for(int j=0;j<n;j++){
        if(!adjoint){
            auto w=input+long(j)*p;
            for(int i=ptr[j];i<ptr[j+1];i++){
                auto x=matrix+long(items[i])*p;
                double val=0.;
                #pragma omp simd reduction(+:val)
                for(int k=0;k<p;k++)val+=w[k]*x[k];
                output[i]=val;
            }
        }else{
            auto w=output+long(j)*p;
            for(int k=0;k<p;k++)w[k]=0.;
            for(int i=ptr[j];i<ptr[j+1];i++){
                auto x=matrix+long(items[i])*p;
                const double weight=input[i];
                #pragma omp simd
                for(int k=0;k<p;k++)w[k]+=weight*x[k];
            }
        }
    }
}
