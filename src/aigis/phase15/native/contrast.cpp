#include <functional>
#include <cstddef>
#ifdef _WIN32
#define XV_API __declspec(dllexport)
#else
#define XV_API __attribute__((visibility("default")))
#endif
// Neighbour votes for the nominated proteins. No outcomes for the query enter these quantities.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <array>
#include <vector>
using namespace std;
extern "C" XV_API int transfer(int nq,int h,int diff,int nt,int nc,const int32_t* rows,
 const int16_t* id,const int32_t* nptr,const int16_t* nkey,const int32_t* ref,const float* sim,float* out){
 if(nc!=18||h<=0||nq<1||nt!=2637)return -1;
 int slot[2637];
 fill_n(slot,2637,-1);
 for(int q=0;q<nq;q++){
   int n=rows[q+1]-rows[q];if(n>2637)return -2;
   const auto* my=id+rows[q];float* z=out+size_t(rows[q])*nc;
   for(int t=0;t<n;t++){if(my[t]<0||my[t]>=nt||slot[my[t]]!=-1)return -3;slot[my[t]]=t;}
   float normalization[5]={},topmass=0.f;
   float peak=sim[q*h],offset=peak-sim[q*h+min(24,h-1)];
   int tag[2637];
   for(int j=0;j<h;j++){
     int a=ref[q*h+j];
     int l=nptr[a],r=nptr[a+1],m=0,u=0,v=0;
     for(int e=l;e<r;e++){
       auto t=nkey[e];
       bool pos=t>=0;u+=pos;
       int i=slot[pos?t:(-t-1)];
       if(i!=-1){if(m>=2637) return -4;tag[m++]=pos?i:-i-1;v+=pos;}
     }
     float s=sim[q*h+j],d=s-peak,c=max(1,u),e1=expf(15*d),e2=expf(39*d),narrow=e2/c;
     float ad=expf((d/(offset+.045f))*3.5f);
     normalization[0]+=e1;normalization[1]+=e2;normalization[2]+=ad;
     normalization[3]+=e2*(u>=1);normalization[4]+=1.f/(j+1);
     for(int k=0;k<m;k++){
       int t=tag[k];
       bool pos=t>=0; t=pos?t:-t-1;
       float* p=z+t*nc;
       if(pos){
         p[0]=max(p[0],s);p[1]+=e1;p[2]+=narrow;p[3]+=ad/sqrtf(c);p[4]+=1.f/(c*(j+1));
         p[5]+=e2*(u==1);p[6]+=e2*(v==1);p[7]+=e1*(m-v>0)/c;
         p[8]+=e2/c*logf(1+c);p[9]+=1.f;p[10]+=e1/sqrtf(c);
         p[11]=max(p[11],s*(u==1));p[12]+=e2;
       }else{
         p[13]=max(p[13],s);p[14]+=e1;p[15]+=e2;p[16]+=e1*(v>0);p[17]+=1.f;
       }
     }
   }
   for(int i=0;i<n;i++){
      float* p=z+i*nc;
      p[8]/=p[2]+1.e-6f;
      p[9]=log1pf(p[9]);p[17]=log1pf(p[17]);
      p[1]/=normalization[0];p[2]/=normalization[1];p[3]/=normalization[2];p[4]/=normalization[4];
      p[5]/=normalization[1];p[6]/=normalization[1];p[7]/=normalization[0];p[10]/=normalization[0];
      p[12]/=normalization[1];p[14]/=normalization[0];p[15]/=normalization[1];p[16]/=normalization[0];
      slot[my[i]]=-1;
   }
 }
 return 0;
}
