// Candidate-local kernel expansion. Reuses the audited portable popcount.
// Receptor identities and signs are deliberately absent from this kernel.
#include "series_neighbors.cpp"
#include <numeric>
#include <stdexcept>

namespace local_projection {
using U=uint64_t;
using V=std::vector<double>;
constexpr int C=6;
constexpr int D=10;
constexpr double ridge=0.30;
int populations(const U* a,int i,int* count,int(*dot)(const U*,const U*)) {
  int total=0;
  for(int j=0;j<5;j++){
    const U* y=a+32*j;
    total+=(count[i*5+j]=dot(y,y));
  }
  return total;
}
inline double sim(const U* a,const U* b,const int* cnt,int i,int j,int(*dot)(const U*,const U*)){
  double v=0.;
  for(int h=0;h<5;h++){
    int ab=dot(a+32*h,b+32*h);int denom=cnt[i*5+h]+cnt[j*5+h]-ab;
    v+=double(ab)/double(std::max(denom,1));
  }
  return v/5.;
}
inline double k(double v){return v*(.35+.65*v*v);}
double energy(const V& K,const V& r,const V& a) {
  int n=int(a.size());double objective=0.;
  for(int i=0;i<n;i++)if(a[i]>0.){
    double value=0.;
    for(int j=0;j<n;j++)value+=K[i*n+j]*a[j];
    objective+=a[i]*(.5*(value+ridge*a[i])-r[i]);
  }
  return objective;
}
int code(const V& K,const V& r,V& a,double& stat){
  int n=int(r.size());a.assign(n,0.);V residual=r;
  std::vector<int> visit(n);std::iota(visit.begin(),visit.end(),0);
  uint32_t seed=93773;
  for(int sweep=1;sweep<=1600;sweep++){
    for(int i=n-1;i>0;i--){
      seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;
      std::swap(visit[i],visit[seed%(i+1)]);
    }
    for(int i:visit){
      double y=std::max(0.,a[i]+residual[i]/(1.+ridge));
      double d=y-a[i];if(std::abs(d)<1.e-14)continue;
      a[i]=y;
      for(int j=0;j<n;j++)residual[j]-=d*K[i*n+j];
      residual[i]-=ridge*d;
    }
    stat=0.;
    for(int i=0;i<n;i++)stat=std::max(stat,(a[i]>0.)?std::abs(residual[i]):std::max(0.,residual[i]));
    if(stat<1.e-8)return sweep;
  }
  return 1600;
}
void landmarks(const V& K,const V& relevance,V& weights){
  int n=int(relevance.size()),m=std::min(n,20);V decoded(n*m),diag(n,1.);
  weights.assign(n,0.);
  for(int i=0;i<m;i++){
    int pivot=-1;double best=0.;
    for(int j=0;j<n;j++){
      double quality=relevance[j]*relevance[j]*diag[j];
      if(quality>best){best=quality;pivot=j;}
    }
    if(pivot<0||best<1.e-14)return;
    double s=std::sqrt(diag[pivot]);
    weights[pivot]=std::sqrt(best)/std::sqrt(i+1.);
    for(int j=0;j<n;j++){
      double v=K[j*n+pivot];
      for(int h=0;h<i;h++)v-=decoded[h*n+pivot]*decoded[h*n+j];
      v/=s;
      decoded[i*n+j]=v;
      diag[j]=std::max(0.,diag[j]-v*v);
    }
    diag[pivot]=0.;
  }
}
bool positive(const V& a){return std::accumulate(a.begin(),a.end(),0.)>0.;}
}
ENTRY int alias_projection(int nq,int nr,int width,int nth,const int* ids,const uint64_t* query,
                           const uint64_t* bank,float* out,float* diagnostics){
  using namespace local_projection;
  if(nq<=0||nr<2||width<2||width>2048||nth<1)return 1;
  auto dot=portable_dot;
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
  if(__builtin_cpu_supports("popcnt"))dot=x86_dot;
#endif
  int problems=0;
  #pragma omp parallel for num_threads(nth) schedule(dynamic,4) reduction(+:problems)
  for(int row=0;row<nq;row++){
    const int* id=ids+size_t(row)*width;
    const U* q=query+size_t(row)*160;
    int n=0;while(n<width&&id[n]>=0&&id[n]<nr)n++;
    bool ok=n>=2;
    for(int i=n;i<width;i++)ok=ok&&(id[i]==-1);
    if(!ok){problems++;continue;}
    float* score=out+size_t(row)*width*C;
    float* trace=diagnostics+size_t(row)*D;
    std::fill(score,score+width*C,0.f);
    V gram(n*n),s(n),r(n);std::vector<int> counts((n+1)*5,0);
    populations(q,n,counts.data(),dot);
    for(int i=0;i<n;i++){
      const U* a=bank+size_t(id[i])*160;
      populations(a,i,counts.data(),dot);
      s[i]=sim(a,q,counts.data(),i,n,dot);
      r[i]=k(s[i]);
      gram[i*n+i]=1.;
      for(int j=0;j<i;j++){
        double v=sim(a,bank+size_t(id[j])*160,counts.data(),i,j,dot);
        gram[i*n+j]=gram[j*n+i]=k(v);
      }
    }
    double peak=*std::max_element(r.begin(),r.end());
    if(!(peak>0.)){problems++;continue;}
    std::vector<int> order(n),permutation(n);
    std::iota(order.begin(),order.end(),0);
    std::stable_sort(order.begin(),order.end(),[&](int i,int j){return s[i]>s[j];});
    double drift=0.;int moved=0;
    for(int first=0;first<n;first+=16){
      int size=std::min(16,n-first);
      for(int j=0;j<size;j++){
        int i=order[first+j],v=order[first+(j+std::max(1,size/2))%size];
        permutation[i]=v;moved+=i!=v;drift+=std::abs(s[i]-s[v]);
      }
    }
    V sham(n*n);
    for(int i=0;i<n;i++)for(int j=0;j<n;j++)sham[i*n+j]=gram[n*permutation[i]+permutation[j]];
    V radial(n),actual,control,volume,volume0;
    for(int i=0;i<n;i++){
      r[i]-=.12*peak;
      radial[i]=std::max(r[i],0.)/(1.+ridge);
    }
    double gap=0.,gap0=0.;
    int loop=code(gram,r,actual,gap),loop0=code(sham,r,control,gap0);
    landmarks(gram,radial,volume);landmarks(sham,radial,volume0);
    if(!positive(actual)||!positive(control)||!positive(volume)||!positive(volume0)){problems++;continue;}
    for(int i=0;i<n;i++){
      float* z=score+i*C;
      z[0]=s[i];z[1]=radial[i];z[2]=actual[i];z[3]=control[i];z[4]=volume[i];z[5]=volume0[i];
    }
    trace[0]=gap;trace[1]=gap0;trace[2]=loop;trace[3]=loop0;trace[4]=moved;trace[5]=drift/n;
    trace[6]=energy(gram,r,actual);trace[7]=energy(gram,r,control);
    trace[8]=n;trace[9]=peak;
  }
  return problems?2:0;
}

