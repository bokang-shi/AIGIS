// Exhaustive, receptor-conditioned nearest-identity evidence.
// Inputs are training-only dual-sign observations and molecular similarities.
// For each receiver channel keep maxima, top-three means, density and a
// conservative empirical tail correction indexed by support.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
#if defined(_WIN32)
#define EXPOSE extern "C" __declspec(dllexport)
#else
#define EXPOSE extern "C"
#endif
namespace {
constexpr int B=4096,K=128;
inline int discretize(float x){return std::min(B-1,std::max(0,int((x+1.f)*(B/2))));}
struct Candidate{float value;int id;};
inline bool higher(Candidate a,Candidate b){return a.value>b.value || (a.value==b.value&&a.id<b.id);}
struct Accum{
 float first=-2.f,second=-2.f,third=-2.f;
 double mass=0.;
 inline void add(float x,float wt){
  if(x>first){third=second;second=first;first=x;}
  else if(x>second){third=second;second=x;}
  else if(x>third)third=x;
  mass+=wt;
 }
};
struct Worker{
 std::array<int,B> hist;
 std::vector<Candidate> near;
 std::vector<Accum> cells;
 bool row(int donors,int channels,const float* scores,const int* indptr,const int* ch,const float* prior,
    const int* support,float* out,int* ids,float* cos,float* cue){
  hist.fill(0);
  for(int i=0;i<donors;i++){
   if(!(scores[i]>=-1.001f&&scores[i]<=1.001f))return false;
   hist[discretize(scores[i])]++;
  }
  int limit=-1;
  for(int level=B-1;level>=0;level--){
   if(level+1<B)hist[level]+=hist[level+1];
   if(limit<0&&hist[level]>=K)limit=level;
  }
  if(limit<0)return false;
  near.clear();
  for(int i=0;i<donors;i++)if(discretize(scores[i])>=limit)near.push_back({scores[i],i});
  if(near.size()<K)return false;
  std::partial_sort(near.begin(),near.begin()+K,near.end(),higher);
  for(int i=0;i<K;i++){ids[i]=near[i].id;cos[i]=near[i].value;}
  float peak=cos[0],width=std::max(.052f,std::min(.24f,peak-cos[31]));
  float factor=2.4f/width;
  cells.assign(channels,Accum{});
  double denominator=0.,squares=0.;
  for(int i=0;i<donors;i++){
   float val=scores[i],weight=std::exp((val-peak)*factor);
   denominator+=weight;squares+=double(weight)*weight;
   float scaled=weight*prior[i];
   for(int p=indptr[i];p<indptr[i+1];p++)cells[ch[p]].add(val,scaled);
  }
  if(!(denominator>.9&&squares>.9))return false;
  cue[0]=peak;cue[1]=width;cue[2]=float(denominator);
  cue[3]=float(denominator*denominator/squares);
  for(int j=0;j<channels;j++){
   const Accum &a=cells[j];int m=support[j];
   if(m<1||a.first<-1.1f)return false;
   int bin=discretize(a.first);
   double p=(hist[bin]+.5)/(donors+1.);
   double indexed=-std::expm1(m*std::log1p(-p));
   double sum=a.first+(m>=2?a.second:0.f)+(m>=3?a.third:0.f);
   float* target=out+4*j;
   target[0]=a.first;target[1]=float(sum/std::min(m,3));
   target[2]=float(std::log1p(1000.*a.mass/denominator));
   target[3]=float(-std::log(indexed));
  }
  return true;
 }
};
}
EXPOSE int spatial_search(int rows,int donors,int channels,int threads,
 const float* scores,const int* indptr,const int* channel,const float* prior,const int* support,
 float* summary,int* ids,float* cosine,float* cues){
 if(rows<=0||donors<K||channels<=0||threads<=0)return 1;
 int bad=0;
 #pragma omp parallel num_threads(threads) reduction(+:bad)
 {
  Worker work;
  #pragma omp for schedule(dynamic,3)
  for(int j=0;j<rows;j++){
   bool ok=work.row(donors,channels,scores+size_t(j)*donors,indptr,channel,prior,support,
          summary+size_t(j)*channels*4,ids+size_t(j)*K,cosine+size_t(j)*K,cues+size_t(j)*4);
   if(!ok)bad++;
  }
 }
 return bad?2:0;
}
