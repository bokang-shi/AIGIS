// Exact development switch simulator. Outputs per fold, training masks are supplied by caller.
// Candidate scoring has no access to labels or to protein identity.
#include <cstdint>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <array>
#include <vector>
#include <omp.h>

namespace {
constexpr int streams=2,k=12,num=24,d=16;
struct Policy {
 double offset,weak_d,weak_t,decay_d,decay_t,chemistry,reliability,conditional,scale,high,cost;
 int cap,reserve;
 explicit Policy(const double* x):offset(x[0]),weak_d(x[1]),weak_t(x[2]),decay_d(x[3]),decay_t(x[4]),
  chemistry(x[5]),reliability(x[6]),conditional(x[7]),scale(x[8]),high(x[9]),cost(x[10]),
  cap(int(x[11])),reserve(int(x[12])) {}
};
inline void predict(const float* __restrict s,const float* __restrict prior,const Policy& cfg,const double* __restrict log_rank,int* __restrict answer) {
 double v[num],p[num];
 int order[num];
 double known=-1e10,raw=-1e10,best=0;
 for(int i=0;i<num;i++){
  double obs=s[3*i],sign=s[3*i+1],hit=s[3*i+2],w=cfg.conditional;
  p[i]=w*(obs*sign)+(1.-w)*hit;
  double risk=w*(obs*(1-sign))+(1.-w)*std::max(obs-hit,0.);
  double penalty=risk/(.003+p[i]+risk);
  double score=std::log(p[i]+.00004);
  if(i<k){
   double orig=score-cfg.weak_d*penalty-cfg.decay_d*log_rank[i];
   v[i]=orig+cfg.chemistry*prior[i];
   raw=std::max(raw,orig);known=std::max(known,v[i]);best=std::max(best,p[i]);
  }else{
   v[i]=cfg.scale*(score+4.)-4.-cfg.weak_t*penalty-cfg.decay_t*log_rank[i-k];
  }
  order[i]=i;
 }
 const double boost=cfg.offset-cfg.reliability*std::min(2.,3.*best);
 for(int i=0;i<k;i++){v[i]-=known-raw;v[i+k]+=boost;}
 // Insertion sort, stable on score ties in each source.
 for(int side=0;side<2;side++){
  int start=side*k;
  for(int j=start+1;j<start+k;j++){
   int i=j,slot=order[j];
   for(;i>start && v[order[i-1]]<v[slot];i--)order[i]=order[i-1];
   order[i]=slot;
  }
 }
 int lock=0,limit=0;
 while(lock<cfg.reserve&&p[order[lock]]>=cfg.high)lock++;
 double used=0;
 for(int i=9;i>=lock&&limit<cfg.cap;i--){
  used+=p[order[i]];
  if(used>cfg.cost+1.e-9)break;
  limit++;
 }
 int a=0,b=0;
 for(int j=0;j<10;j++)
  answer[j]=(j>=lock&&b<limit&&v[order[k+b]]>v[order[a]])?order[k+b++]:order[a++];
}
inline void measure(const int* result,const int8_t* label,const int32_t* count,const float* inv,double* row){
 const int da=count[0],ta=count[2];
 int dh=0,th=0;
 double dap=0,tap=0,ap=0;
 for(int i=0;i<10;i++){
  const int j=result[i],side=j>=k;
  if(side)row[13]++;
  if(label[j]==0)row[5+side]++;
  if(label[j]!=1)continue;
  if(!i)row[9+side]++;
  if(side){th++;tap+=th/(i+1.);}else{dh++;dap+=dh/(i+1.);}
  ap+=(th+dh)/(i+1.);
  row[7+side]+=inv[j];
 }
 row[0]+=ap/std::min(10,std::max(1,da+ta));
 row[1]+=dap/std::min(10,std::max(1,da));
 row[2]+=tap/std::min(10,std::max(1,ta));
 row[3]+=dh;row[4]+=th;
 row[11]+=dh>0&&th>0;
 row[12]+=da>0&&ta>0?ap/std::min(10,da+ta):0.;
 row[14]+=dh/double(std::max(1,da));row[15]+=th/double(std::max(1,ta));
}
}
// Outputs are deterministic because each policy processes complete rows in ascending order.
extern "C" int research(int n,int trials,const float* scores,const float* chemistry,const int8_t* labels,
  const int32_t* cell,const float* inv,const int32_t* fold,const double* config,double* out,
  int probe,int32_t* top,int threads){
 if(n<1||trials<1||probe<0||probe>n||threads<1)return 1;
 for(int j=0;j<n;j++)if(fold[j]<0||fold[j]>4)return 2;
 double rank[k];for(int i=0;i<k;i++)rank[i]=std::log(i+1.);
 #pragma omp parallel for schedule(dynamic,1) num_threads(threads)
 for(int t=0;t<trials;t++){
  Policy cfg(config+13*t);
  double sum[d*5]={};
  for(int i=0;i<n;i++){
   int order[10];
   predict(scores+i*72,chemistry+i*k,cfg,rank,order);
   if(i<probe)std::copy_n(order,10,top+(probe*t+i)*10);
   measure(order,labels+i*num,cell+i*4,inv+i*num,sum+fold[i]*d);
  }
  std::copy_n(sum,5*d,out+5*d*t);
 }
 return 0;
}
