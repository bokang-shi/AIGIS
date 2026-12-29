// The original sparse encoder and its signed counts are kept intact so
// production can check that the additional sketch did not alter the primary.
#include "motif20.cpp"
#include <cmath>
extern "C" int sketch(int n,const uint8_t* dist,const uint16_t* type,int width,uint32_t* out,
                      int32_t* info,int bins,float* channel){
  if(n<1 || n>1024 || width<1 || bins!=2048)return -1;
  int terms=0;fill(out,out+3*width,0);fill(channel,channel+3*bins,0.);
  for(int i=0;i<n;++i)for(int j=i+1;j<n;++j){
    const int c=bin(dist[i*n+j]);if(!c)continue;
    for(int k=j+1;k<n;++k){
      const int b=bin(dist[i*n+k]);if(!b)continue;
      const int a=bin(dist[j*n+k]);if(!a)continue;
      ++terms;
      for(int t=0;t<3;++t){
        const uint16_t* v=type+t*n;
        bags[t].add(triplet((v[i]<<4)|a,(v[j]<<4)|b,(v[k]<<4)|c));
      }
    }
  }
  for(int t=0;t<3;++t){
    uint32_t sum=0;
    for(int f:bags[t].touched){
      auto bit=mix(uint64_t(f)+673891u);
      int b=bit&(bins-1);
      float v=sqrtf(float(bags[t].count[f]));
      channel[t*bins+b]+=(bit&(1u<<21))?v:-v;
      sum+=bags[t].count[f];
    }
    if(sum!=uint32_t(terms))return -2;
    info[t]=bags[t].put(width,out+t*width);
  }
  info[3]=terms;
  return 0;
}
