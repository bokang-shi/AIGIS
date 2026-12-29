// Matched topology-only and typed retrieval; the second exemplar must
// differ in both historical alias group and exact anonymous graph.
#include <algorithm>
#include <vector>
#include <array>
#include <cmath>
#include <numeric>
#include <cstdint>
#include <omp.h>

namespace{
using J=int16_t;
using U=uint16_t;
using W=uint64_t;
using std::array;
using std::vector;
constexpr int M=4,C=2;
struct Leader{
  int score=-1,id=-1,key=-1;
  inline void challenge(int s,int i,int alias){
    if(s>score||(s==score&&i<id)){score=s;id=i;key=alias;}
  }
};
inline int affinity(const W* a,const J* x,const W* b,const J* y){
  double mean=0.;
  int n=0;
  for(int r=0;r<3;++r){
    int shared=0;
    for(int j=32*r;j<32*(r+1);++j)shared+=__builtin_popcountll(a[j]&b[j]);
    const int u=x[r]+y[r]-shared;
    if(u>0){mean+=double(shared)/u;++n;}
  }
  return n?int(std::floor(mean*65535./n+.5)):0;
}
}
extern "C" int skeleton_seek(int n,int nq,int t,int width,int threads,
  const W* fp,const J* pop,const int* anonymous,const int* role,const int* who,const int* alias,
  const int* begin,const J* slot,int* out,U* prob,J* counts,J* top,U* scores){
  if(n<=0||nq<=0||t<=width||threads<1||width<1||role[0]!=0||begin[0]!=0)return 1;
  for(int i=0;i<role[t*2];++i)if(who[i]<0||who[i]>=n)return 2;
  for(int q=0;q<nq;++q)
    for(int i=begin[q];i<begin[q+1];++i)
      if(slot[i]<0||slot[i]>=t||(i>begin[q]&&slot[i-1]>=slot[i]))return 3;
  #pragma omp parallel num_threads(threads)
  {
    vector<array<U,2>> lookup(n);
    vector<int> ranked(t),priority(t);
    vector<array<Leader,M*4>> offers(t);
    vector<array<int,2>> same(t);
    const int* labels=anonymous+nq;
    #pragma omp for schedule(dynamic,4)
    for(int q=0;q<nq;++q){
      const W* query=fp+192*q;
      const J* length=pop+6*q;
      const int form=anonymous[q];
      for(int i=0;i<n;++i){
        for(int c=0;c<2;++c)lookup[i][c]=U(affinity(query+96*c,length+c*3,
               fp+192*(nq+i)+96*c,pop+6*(nq+i)+3*c));
      }
      for(int j=0;j<t;++j){
        for(int r=0;r<2;++r){
          const int p=j*2+r;
          auto& row=offers[j];
          int matching=0,previous=-1;
          for(int m=0;m<M;++m){
            row[m*4+2*r]=Leader{};row[m*4+2*r+1]=Leader{};
          }
          for(int k=role[p];k<role[p+1];++k){
            int id=who[k],h=alias[k];const auto val=lookup[id];
            row[2*r].challenge(val[0],id,h);
            row[4+2*r].challenge(val[1],id,h);
            if(labels[id]!=form){
              row[8+2*r].challenge(val[0],id,h);
              row[12+2*r].challenge(val[1],id,h);
            }else if(h!=previous){++matching;previous=h;}
          }
          same[j][r]=matching;
          for(int k=role[p];k<role[p+1];++k){
            int id=who[k],h=alias[k];
            for(int m=0;m<M;++m){
              if(m>=2&&labels[id]==form)continue;
              Leader& prev=row[m*4+2*r];
              if(prev.id>=0&&h!=prev.key&&labels[id]!=labels[prev.id])
                row[m*4+2*r+1].challenge(lookup[id][m&1],id,h);
            }
          }
        }
      }
      for(int p=begin[q];p<begin[q+1];++p){
        int j=slot[p];
        for(int b=0;b<2;++b)counts[2*p+b]=J(std::min(32767,same[j][b]));
        for(int b=0;b<M*4;++b){
          auto& a=offers[j][b];
          out[p*M*4+b]=a.id;prob[p*M*4+b]=U(std::max(0,a.score));
        }
      }
      for(int m=0;m<M;++m){
        std::iota(ranked.begin(),ranked.end(),0);
        for(int j=0;j<t;++j){
          const Leader& a=offers[j][m*4];
          const Leader& backup=offers[j][m*4+1];
          priority[j]=a.id<0?-1:3*a.score+std::max(0,backup.score);
        }
        std::partial_sort(ranked.begin(),ranked.begin()+width,ranked.end(),[&](int i,int j){
          return priority[i]!=priority[j]?priority[i]>priority[j]:i<j;
        });
        for(int r=0;r<width;++r){
          int j=ranked[r],pos=(q*M+m)*width+r;
          top[pos]=J(priority[j]>=0?j:-1);
          for(int b=0;b<4;++b)scores[pos*4+b]=U(std::max(0,offers[j][m*4+b].score));
        }
      }
    }
  }
  return 0;
}
