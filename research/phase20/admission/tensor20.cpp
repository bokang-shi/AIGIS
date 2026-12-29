// Packed historical molecular similarities and block matrix operations.
#include "excess20.cpp"
extern "C" void tensor20(int threads,int n,int m,const uint64_t* x,const uint64_t* l,double *out){
  std::vector<int> size(m*F);
  for(int j=0;j<m*F;j++)size[j]=pop(l+32*j);
  #pragma omp parallel for num_threads(threads) schedule(static)
  for(int i=0;i<n;i++){
    int count[F];
    for(int a=0;a<F;a++)count[a]=pop(x+size_t(i*F+a)*32);
    for(int j=0;j<m;j++){
      double z=0.;
      for(int a=0;a<F;a++){
        int common=0;
        auto x0=x+size_t(i*F+a)*32;
        auto r=l+size_t(j*F+a)*32;
        for(int k=0;k<32;k++)common+=__builtin_popcountll(x0[k]&r[k]);
        const int full=count[a]+size[j*F+a]-common;
        if(full)z+=(a==0?2.:1.)*common/full;
      }
      out[size_t(i)*m+j]=z/6.;
    }
  }
}
// Multiply by the inverse lower Cholesky factors or their transposes.
// Deterministic double-precision accumulation in each independent block.
extern "C" void block20(int threads,int n,int d,int rev,const double* factors,const double* x,double* output){
  #pragma omp parallel for num_threads(threads) schedule(static)
  for(int i=0;i<n;i++){
    const double* a=factors+size_t(i)*d*d;
    const double* v=x+size_t(i)*d;
    double* dest=output+size_t(i)*d;
    if(rev){
      for(int j=0;j<d;j++)dest[j]=0.;
      for(int j=0;j<d;j++)for(int k=0;k<=j;k++)dest[k]+=a[j*d+k]*v[j];
    }else{
      for(int j=0;j<d;j++){
        double val=0.;
        for(int k=0;k<=j;k++)val+=a[j*d+k]*v[k];
        dest[j]=val;
      }
    }
  }
}
