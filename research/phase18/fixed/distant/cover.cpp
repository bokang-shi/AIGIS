// Query-centred evidence on distinct historical documents and scaffolds.
// Read-only inputs. A target is looked up after chemical scoring and can
// never affect this query's neighbours or the results of other queries.
#include <cstdint>
#include <cmath>
#include <array>
#include <algorithm>
#include <vector>
#include <limits>
#include <cstdlib>
#include <tuple>
#include <utility>
using I=int32_t;
using H=int16_t;
using U=uint8_t;
using L=uint64_t;
constexpr int W=12, D=24, EACH=20, ARMS=3;
static inline int cnt(L x){
  // Portable bit count, including Windows hosts without -march=native.
  x=x-((x>>1)&0x5555555555555555ULL);
  x=(x&0x3333333333333333ULL)+((x>>2)&0x3333333333333333ULL);
  x=(x+(x>>4))&0x0f0f0f0f0f0f0f0fULL;
  return (x*0x0101010101010101ULL)>>56;
}
struct Mask{
 L a,b;
 int count()const{return cnt(a)+cnt(b);}
 void add(Mask other){a|=other.a;b|=other.b;}
 int shared(Mask other)const{return cnt(a&other.a)+cnt(b&other.b);}
};
struct Lig{
 Mask center[3]; // radius >= 2, stereo-specific, and radius 3
 int terms;
};
struct Item{
 int idx;
 int mass[3];
 int total;
 int coverage;
 int terms;
};
bool higher(const Item &a,const Item &b){
 if(a.total!=b.total)return a.total>b.total;
 if(a.coverage!=b.coverage)return a.coverage>b.coverage;
 if(a.terms!=b.terms)return a.terms>b.terms;
 return a.idx<b.idx;
}
struct Pool{
 int count;
 Item values[W];
 int end;
 void clear(){count=end=0;}
 void add(const Item &m,const I *scaf,const I *doc){
  ++count;
  if(end==W && !higher(m,values[W-1]))return;
  // One representative per identical document and scaffold combination.
  // Strict disjointness is tested again during the two-donor search.
  int at=0;
  for(;at<end;++at)if(scaf[values[at].idx]==scaf[m.idx]&&
      doc[values[at].idx]==doc[m.idx])break;
  if(at<end && !higher(m,values[at]))return;
  if(at==end){if(end<W)++end;else --at;}
  while(at>0&&higher(m,values[at-1])){values[at]=values[at-1];--at;}
  values[at]=m;
 }
};
struct Core{
 const I *scaf,*primary,*docptr,*docs,*support;
 const L *fp;
 const H *length;
 bool separate(I i,I j)const{
  if(scaf[i]==scaf[j])return false;
  int a=docptr[i],b=docptr[j];
  while(a<docptr[i+1] && b<docptr[j+1]){
   I u=docs[a],v=docs[b];
   if(u==v)return false;
   if(u<v)++a;else ++b;
  }
  int common=0;
  const L *x=fp+i*32,*y=fp+j*32;
  for(int k=0;k<32;++k)common+=cnt(x[k]&y[k]);
  return 20*common<=7*(length[i]+length[j]-common);
 }
};
static inline U cap(int x){return (U)std::min(255,std::max(0,x));}
static inline U qlog(int x){return cap(std::lround(std::log1p(x)*23.0));}
static inline U divq(double x,int n){return cap(std::lround(x*255./std::max(1,n)));}
struct Ranking{double score;int target;};
bool better(const Ranking&a,const Ranking&b){return a.score==b.score?a.target<b.target:a.score>b.score;}
struct Worker{
 std::vector<Lig> lig;
 std::vector<int> touched;
 std::vector<Pool> pool;
 std::array<std::vector<Ranking>,ARMS> rank;
 std::vector<std::array<U,D>> summary;
 Worker(int n,int t):lig(n),pool(2*t),summary(t){
  touched.reserve(n);for(auto &a:rank)a.reserve(t);
 }
 void reduce(int target,int sign,const Core&c,const int *possible,int count){
  auto &group=pool[2*target+sign];
  if(!group.end)return;
  U *z=summary[target].data()+12*sign;
  const Item *v=group.values;
  const int best=v[0].total;
  z[0]=divq(best,count);
  z[1]=divq(v[0].coverage,possible[0]);
  z[2]=divq(v[0].mass[1],possible[1]);
  z[3]=divq(v[0].mass[2],possible[2]);
  z[4]=qlog(group.count);
  z[5]=qlog(v[0].terms);
  double upper=0.,null_upper=0.,most=0.,expected=0.;
  int overlap=0,novel=0,seen=0;
  for(int a=0;a+1<group.end;++a)for(int b=a+1;b<group.end;++b){
   auto &left=v[a];auto &right=v[b];
   if(!c.separate(left.idx,right.idx))continue;
   ++seen;
   int both=0;
   double nullShared=0.;
   for(int j=0;j<3;++j){
    both+=lig[left.idx].center[j].shared(lig[right.idx].center[j]);
    // Exact expected shared centres under the within-layer uniform
    // permutation of one partner's atom addresses, sizes held fixed.
    nullShared+=double(left.mass[j])*right.mass[j]/std::max(1,possible[j]);
   }
   int sum=left.total+right.total;
   double score=(sum-both)*.65+.35*sum*.5;
   double nullScore=(sum-nullShared)*.65+.35*sum*.5;
   // Re-optimize the two matched alternatives on exactly the same pairs.
   most=std::max(most,.5*sum);
   null_upper=std::max(null_upper,nullScore);
   if(score>upper){upper=score;expected=nullScore;overlap=both;novel=right.total-both;}
  }
  z[6]=qlog(seen);
  z[7]=divq(most,count);
  z[8]=divq(null_upper,count);
  z[9]=divq(upper,count);
  z[10]=divq(novel,count);
  z[11]=divq(overlap,count);
  if(sign==0){
   // A prior support discount shared by all selectors, fixed in advance.
   // No outcome, forecast, current nomination or rank is read here.
   double s=1./std::pow(std::max(1,c.support[target]),0.11);
   rank[0].push_back({s*best,target});
   if(seen>0){
    rank[1].push_back({s*null_upper,target});
    rank[2].push_back({s*upper,target});
   }
  }
  (void)expected;
 }
};
extern "C" int evaluate(int n,int nt,int nq,int threads,const void **fields){
 auto **f=fields;
 auto ip=[&](){return static_cast<const I*>(*f++);};
 auto up=[&](){return static_cast<const U*>(*f++);};
 auto hp=[&](){return static_cast<const H*>(*f++);};
 auto pout=[&](){return const_cast<U*>(up());};
 auto hout=[&](){return const_cast<H*>(hp());};
 const I *start=ip(),*target_ptr=ip();
 const H *events=hp();
 const I *qstart=ip(),*token=ip(),*offset=ip(),*addresses=ip();
 const Mask *hits=static_cast<const Mask*>(*f++);
 const U *flags=up();
 Core c={ip(),ip(),ip(),ip(),ip(),static_cast<const L*>(*f++),hp()};
 const I *wanted=ip();
 const H *columns=hp();
 U *table=pout();
 H *best=hout();
 U *extra=pout(),*availability=pout();
 if(n<1||nt<1||nq<1||threads<1||threads>2||f-fields!=22)return 1;
 #pragma omp parallel num_threads(threads)
 {
  Worker w(n,nt);
  #pragma omp for schedule(dynamic,4)
  for(int qi=0;qi<nq;++qi){
   int i=start[qi];
   for(auto &x:w.rank)x.clear();
   for(auto &x:w.pool)x.clear();
   for(auto &x:w.summary)x.fill(0);
   Mask any[3]={};
   for(int j=qstart[i];j<qstart[i+1];++j){
    int code=token[j];
    if(offset[code]==offset[code+1])continue;
    Mask m=hits[j];
    int flags0=flags[j];
    any[0].add(m);
    if(flags0&1)any[1].add(m);
    if(flags0&2)any[2].add(m);
    for(int at=offset[code];at<offset[code+1];++at){
     int a=addresses[at];Lig &x=w.lig[a];
     if(!x.terms++)w.touched.push_back(a);
     x.center[0].add(m);
     if(flags0&1)x.center[1].add(m);
     if(flags0&2)x.center[2].add(m);
    }
   }
   int possible[3]={any[0].count(),any[1].count(),any[2].count()};
   int total=possible[0]+possible[1]+possible[2];
   for(int j=0;j<3;++j)availability[3*qi+j]=cap(possible[j]);
   for(int a:w.touched){
    Lig &x=w.lig[a];
    if(x.terms<2)continue;
    int observed=x.center[0].count();if(observed<2)continue;
    Item item={a,{observed,x.center[1].count(),x.center[2].count()},0,observed,x.terms};
    item.total=observed+item.mass[1]+item.mass[2];
    for(int j=target_ptr[a];j<target_ptr[a+1];++j)w.pool[events[j]].add(item,c.scaf,c.primary);
   }
   for(int target=0;target<nt;target++)for(int sign=0;sign<2;sign++)w.reduce(target,sign,c,possible,total);
   for(int pos=wanted[i];pos<wanted[i+1];++pos)
     std::copy_n(w.summary[columns[pos]].data(),D,table+D*pos);
   for(int arm=0;arm<ARMS;arm++){
    auto &v=w.rank[arm];
    int use=std::min(EACH,int(v.size()));
    std::partial_sort(v.begin(),v.begin()+use,v.end(),better);
    for(int j=0;j<use;++j){
     int where=(qi*ARMS+arm)*EACH+j;
     best[where]=(H)v[j].target;
     std::copy_n(w.summary[v[j].target].data(),D,extra+where*D);
    }
   }
   for(int a:w.touched)w.lig[a]={};
   w.touched.clear();
  }
 }
 return 0;
}
