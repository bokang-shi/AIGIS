#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <array>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

// Transfer predictions on the shared protein catalogue. Only unseen targets can enter the extra slots.
API void propose(int n,int targets,int slots,int depth,int width,int count,int threads,
 const int16_t*ids,const int32_t*ptr,const int32_t*t,const float*values,
 const int32_t*adj,const float*sim,const float*condition,const float*weight,
 int16_t*out,float*features,float*stats){
#pragma omp parallel num_threads(threads)
{
 std::vector<float> accum(targets*width,0.f),val(targets);
 std::vector<int> mark(targets,-1),live;
#pragma omp for schedule(dynamic,32)
 for(int i=0;i<n;i++){
  int base=i*slots;live.clear();
  for(int j=0;j<slots;j++)if(ids[base+j]>=0)mark[ids[base+j]]=i+n;
  float tot=0.f,sq=0.f,peak=sim[i*depth];
  for(int j=0;j<std::min(depth,int(condition[0]));j++){
   int d=adj[i*depth+j];if(d<0)continue;
   float v=sim[i*depth+j];
   float r=std::exp(std::max(-30.f,(v-peak)*condition[1]));
   if(v<condition[2])continue;
   tot+=r;sq+=r*r;
   for(int l=ptr[d];l<ptr[d+1];l++){
    int target=t[l];
    if(mark[target]!=i&&mark[target]!=i+n){
     mark[target]=i;
     live.push_back(target);
    }
    float*buf=&accum[target*width];
    for(int v=0;v<width;v++)buf[v]+=r*values[l*width+v];
   }
  }
  float*st=stats+i*3; st[0]=peak;st[1]=tot;st[2]=(sq>0?tot*tot/sq:0);
  auto store=[&](int target,int j){
   if(target<0)return;
   float *z=features+(size_t(i)*(slots+count)+j)*width;
   for(int l=0;l<width;l++)z[l]=accum[target*width+l]/std::max(1.e-15f,tot);
  };
  for(int l=0;l<slots;l++)store(ids[base+l],l);
  if(count){
   for(int target:live){
    float y=0.f;
    for(int j=0;j<width;j++)y+=weight[j]*accum[target*width+j];
    val[target]=y;
   }
   auto compare=[&](int a,int b){return val[a]>val[b]||(val[a]==val[b]&&a<b);};
   int k=std::min(count,int(live.size()));
   std::partial_sort(live.begin(),live.begin()+k,live.end(),compare);
   for(int j=0;j<k;j++)if(val[live[j]]>0.f){
    out[i*count+j]=live[j];store(live[j],slots+j);
   }
  }
  for(int j=0;j<slots;j++)if(ids[base+j]>=0)
   std::fill_n(&accum[ids[base+j]*width],width,0.f);
  for(int u:live)std::fill_n(&accum[u*width],width,0.f);
 }
}
}


// Compare two rows of the prediction distribution and molecular graph. No label array.
API void dyad(int begin,int end,int n,int targets,int width,int depth,int threads,int dim,
 const int32_t *adj,const float *sim,const uint64_t *fp,const int32_t *count,const int16_t *ids,const float *x,float *out){
#pragma omp parallel num_threads(threads)
 {
 std::vector<int> pos(targets,-1);
#pragma omp for schedule(static)
 for(int q=begin;q<end;q++){
  for(int j=0;j<width;j++)if(ids[q*width+j]>=0)pos[ids[q*width+j]]=q*width+j;
  for(int j=0;j<depth;j++){
   int d=adj[q*depth+j];float *y=out+size_t((q-begin)*depth+j)*dim;
   if(d<0||d>=n)continue;
   float size=0.f,sum=0.f,low=1.f,high=0.f;
   for(int i=0;i<5;i++){
    auto a=fp+160*q+32*i,b=fp+160*d+32*i;
    int s=0;for(int f=0;f<32;f++)s+=__builtin_popcountll(a[f]&b[f]);
    int cq=count[q*5+i],cd=count[d*5+i];float union0=std::max(1,cq+cd-s);
    float p=float(s)/union0;float t=float(s)/std::max(1,std::min(cq,cd));
    y[i]=p;y[i+5]=t;
    sum+=p;low=std::min(low,p);high=std::max(high,p);
    size+=float(cd-cq)/std::max(1,cq+cd);
   }
   y[10]=sum/5;y[11]=low;y[12]=high;y[13]=size/5;
   y[14]=sim[q*depth+j];y[15]=sim[q*depth]-y[14];y[16]=sim[d*depth]-y[14];
   y[17]=y[14]-sim[q*depth+depth-1];y[18]=y[14]-sim[d*depth+depth-1];
   y[19]=float(j)/depth;y[20]=1.2f;
   for(int k=0;k<depth;k++)if(adj[d*depth+k]==q){y[20]=float(k)/depth;break;}
   y[21]=sim[q*depth+1]-sim[q*depth+depth/2];y[22]=sim[d*depth+1]-sim[d*depth+depth/2];
   y[23]=0.f;
   for(int k=0;k<std::min(depth,12);k++)for(int l=0;l<std::min(depth,12);l++)
    if(adj[q*depth+k]>=0 && adj[q*depth+k]==adj[d*depth+l])y[23]+=.083333333f;
   for(int k=0;k<width;k++){
    int t=ids[d*width+k];if(t<0)continue;
    int ii=pos[t];float const *z=x+(d*width+k)*5;
    if(ii<0){y[37]+=z[1];y[38]+=z[0];continue;}
    float const *v=x+ii*5;
    y[24]+=v[0]*z[0];y[25]+=v[1]*z[1];y[26]+=std::sqrt(v[1]*z[1]);y[27]+=std::min(v[0],z[0]);
    y[28]+=v[2]*z[2];y[29]+=std::abs(v[2]-z[2])*z[1];y[30]+=v[3]*z[3];y[31]+=v[4]*z[4];
    y[32]+=v[0]*z[1];y[33]+=z[0]*v[1];y[34]=std::max(y[34],std::min(v[0],z[0]));
    y[35]=std::max(y[35],std::min(v[1],z[1]));y[36]+=1.f;y[39]+=std::min(v[0],z[0])*(v[2]-z[2]);
   }
  }
  for(int k=0;k<width;k++){int t=ids[q*width+k];if(t>=0)pos[t]=-1;}
 }
 }
}