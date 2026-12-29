// Exact independent retrieval over the supplied historical training rows.
// All output indices are positions in that explicitly filtered donor array.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(_WIN32)
#define ENTRY extern "C" __declspec(dllexport)
#else
#define ENTRY extern "C"
#endif

namespace {
struct Match { float score; int index; };
struct Better {
  bool operator()(const Match &a, const Match &b) const {
    return a.score>b.score || (a.score==b.score && a.index<b.index);
  }
};
inline void write_top(std::vector<Match>& work,int width,int* id,float* score) {
  const size_t n=std::min(work.size(),static_cast<size_t>(width));
  if(n<work.size()) std::nth_element(work.begin(),work.begin()+n,work.end(),Better{});
  std::sort(work.begin(),work.begin()+n,Better{});
  for(size_t j=0;j<n;++j){id[j]=work[j].index;score[j]=work[j].score;}
  for(int j=static_cast<int>(n);j<width;++j){id[j]=-1;score[j]=0.f;}
}
inline int portable_dot(const uint64_t* a,const uint64_t* b) {
  int r=0;
  for(int k=0;k<32;++k){
    uint64_t v=a[k]&b[k];
    v-=((v>>1)&UINT64_C(0x5555555555555555));
    v=(v&UINT64_C(0x3333333333333333))+((v>>2)&UINT64_C(0x3333333333333333));
    r+=int((((v+(v>>4))&UINT64_C(0x0f0f0f0f0f0f0f0f))*UINT64_C(0x0101010101010101))>>56);
  }
  return r;
}
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
__attribute__((target("popcnt"))) int x86_dot(const uint64_t* a,const uint64_t* b) {
  int s0=0,s1=0,s2=0,s3=0;
  for(int k=0;k<32;k+=4){
    s0+=__builtin_popcountll(a[k]&b[k]);
    s1+=__builtin_popcountll(a[k+1]&b[k+1]);
    s2+=__builtin_popcountll(a[k+2]&b[k+2]);
    s3+=__builtin_popcountll(a[k+3]&b[k+3]);
  }
  return s0+s1+s2+s3;
}
#endif
}

// Two applications of the same five-view similarities. The mean and
// the radius-two-focused view score every permitted donor exactly once.
ENTRY int series_binary(int nq,int nr,int width,int nth,const uint64_t* query,
  const uint64_t* donors,const uint16_t* qsize,const uint16_t* dsize,
  int* out,float* val) {
  if(nq<=0||nr<=0||width<=0||nth<=0)return 1;
  auto dot=portable_dot;
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
  if(__builtin_cpu_supports("popcnt"))dot=x86_dot;
#endif
  constexpr int block=10;
  #pragma omp parallel num_threads(nth)
  {
    std::vector<Match> heap[block][2];
    for(int i=0;i<block;++i)for(auto& a:heap[i])a.reserve(width+1);
    #pragma omp for schedule(dynamic,1)
    for(int b=0;b<nq;b+=block){
      int count=std::min(block,nq-b);
      for(int i=0;i<count;++i)for(auto& a:heap[i])a.clear();
      for(int d=0;d<nr;++d){
        const uint64_t* r=donors+size_t(d)*160u;
        const uint16_t* dd=dsize+size_t(d)*5u;
        for(int i=0;i<count;++i){
          const uint64_t* q=query+size_t(b+i)*160u;
          const uint16_t* nn=qsize+size_t(b+i)*5u;
          float sum=0.f,peak=0.f,first=0.f;
          for(int j=0;j<5;++j){
            int n=dot(q+j*32,r+j*32);
            float v=float(2*n)/float(std::max(1,int(nn[j])+dd[j]));
            if(j==0)first=v;
            sum+=v;
            peak=std::max(peak,v);
          }
          const float mean=sum*.2f;
          const float values[2]={mean,.52f*first+.23f*peak+.25f*mean};
          for(int arm=0;arm<2;++arm){
            auto& h=heap[i][arm];
            Match v{values[arm],d};
            if(int(h.size())<width){
              h.push_back(v);
              std::push_heap(h.begin(),h.end(),Better{});
            } else if(Better{}(v,h.front())){
              std::pop_heap(h.begin(),h.end(),Better{});
              h.back()=v;
              std::push_heap(h.begin(),h.end(),Better{});
            }
          }
        }
      }
      for(int i=0;i<count;++i)for(int arm=0;arm<2;++arm){
        size_t offset=(size_t(b+i)*2+arm)*width;
        write_top(heap[i][arm],width,out+offset,val+offset);
      }
    }
  }
  return 0;
}

// Sparse score uses inverse-frequency weighted count overlap and coverage.
// A zero-support query never receives arbitrary positive evidence.
ENTRY int series_sparse(int nq,int nr,int width,int nth,const int* qp,
  const int* key,const float* qt,const int* ptr,const int* donor,
  const float* df,const float* mass,int* out,float* value) {
  if(nq<=0||nr<=0||width<=0||nth<=0)return 1;
  #pragma omp parallel num_threads(nth)
  {
    std::vector<float> a(nr,0.f);
    std::vector<int> touched;
    std::vector<Match> options;
    #pragma omp for schedule(dynamic,4)
    for(int i=0;i<nq;++i){
      touched.clear();options.clear();float total=0.f;
      for(int j=qp[i];j<qp[i+1];++j){
        int w=key[j];float x=qt[j];
        if(x<=0.f)continue;
        total+=x;
        for(int p=ptr[w];p<ptr[w+1];++p){
          int d=donor[p];
          if(a[d]==0.f)touched.push_back(d);
          a[d]+=std::min(x,df[p]);
        }
      }
      for(int d:touched){
        float score=.77f*(2.f*a[d]/(mass[d]+total))+.23f*(a[d]/total);
        options.push_back(Match{score,d});
        a[d]=0.f;
      }
      size_t offset=size_t(i)*width;
      write_top(options,width,out+offset,value+offset);
    }
  }
  return 0;
}

