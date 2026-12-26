// Exact single-query fingerprint support on an additional reference.
// No stored state between calls. All ties go to the same catalogue row.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>
using namespace std;
using U=uint64_t;
using I=int32_t;
constexpr int V=5,L=32,K=48,H=64,C=30,P=7;
struct Edge{I q,t,y,ep,exact,binding,age;};
struct Five{U b[V][L];};
struct Counts{int n[V];};
inline Counts size5(Five const& x){
 Counts s={};
 for(int v=0;v<V;v++)for(int i=0;i<L;i++)s.n[v]+=__builtin_popcountll(x.b[v][i]);
 return s;
}
struct Score{float avg,circ,peak,fuse;};
inline Score evidence(Five const& a,Counts const& sa,Five const& b,Counts const& sb){
 float m=0.f,r=0.f,h=0.f;
 for(int v=0;v<V;v++){
  int g=0;
  for(int j=0;j<L;j++)g+=__builtin_popcountll(a.b[v][j]&b.b[v][j]);
  float x=float(g)/float(max(1,sa.n[v]+sb.n[v]-g));
  if(v==0)r=x;
  m+=x;h=max(h,x);
 }
 m*=.2f;
 return {m,r,h,.57f*m+.28f*r+.15f*h};
}
struct Stats{
 int n=0,p=0,w=0,known=0,measured=0;
 float a=0,b=0,h=0,best=0,pos=0,weak=0,unknown=0,yes=0,no=0;
 float avg=0,square=0,sw=0,sw2=0,posw=0,negw=0,id=0;
 float valid=0,assay=0,year=0,degree=0,ic=0;
 void add(Score s,Edge e,float damp,float deg){
  n++;p+=e.y==1;w+=e.y==0;known+=e.exact;measured+=e.binding;
  a=max(a,s.avg);b=max(b,s.circ);h=max(h,s.peak);best=max(best,s.fuse);
  avg+=s.fuse;square+=s.fuse*s.fuse;
  float mass=expf(28.f*(s.fuse-.53f))*damp;
  sw+=mass;sw2+=mass*mass;
  if(e.y==1){pos=max(pos,s.fuse);yes=max(yes,s.avg);posw+=mass;}
  if(e.y==0){weak=max(weak,s.fuse);no=max(no,s.avg);negw+=mass;}
  if(e.y<0)unknown=max(unknown,s.fuse);
  valid+=mass*e.exact;assay+=mass*e.binding;ic+=mass*(e.ep==2);
  degree+=mass*deg;year+=mass/(1.f+float(e.age)*.14f);
 }
 float sd()const{return sqrtf(max(0.f,square/n-(avg/n)*(avg/n)));}
 float centered()const{return (best-avg/n)/(.053f+sd());}
 float fraction()const{return (posw+.00008f)/(posw+negw+.00016f);}
 array<float,P> ranks()const{
  return {best-.031f*log1pf(n),pos-.033f*log1pf(p)+.022f*fraction(),
    a-.025f*log1pf(n),centered()*.035f+.64f*best,
    (sw+posw*1.25f)*powf(float(n),-.46f),weak-.025f*log1pf(w),
    unknown-.030f*log1pf(n-p-w)};
 }
 void give(float* x)const{
  if(n==0){fill(x,x+C,0.f);return;}
  float z[C]={log1pf(n),log1pf(p),log1pf(w),float(known)/n,float(measured)/n,a,b,h,best,
      pos,weak,unknown,yes,no,pos-weak,avg/n,sd(),centered(),log1pf(sw),log1pf(sw*sw/sw2),
      posw/sw,negw/sw,(posw+negw)/sw,fraction(),valid/sw,assay/sw,year/sw,degree/sw,ic/sw,1.f};
  copy(z,z+C,x);
 }
};
static_assert(sizeof(Edge)==7*sizeof(I),"ABI");
extern "C" int linked_search(int threads,int m,int l,int e,int n,Five const* x,Five const* y,
 Edge const* a,I const* rec,I const* native,I* out,float* surface){
 if(n<=H+K||l<1||m<1||threads<1)return 1;
 vector<I> counts(l),reverse(20429,-1);
 for(int j=0;j<n;j++){if(rec[j]<0||rec[j]>=20429||reverse[rec[j]]>=0)return 2;reverse[rec[j]]=j;}
 for(int j=0;j<m*H;j++)if(native[j]<0||native[j]>=20429)return 3;
 for(int i=0;i<e;i++){
  if(a[i].t<0||a[i].t>=n||a[i].q<0||a[i].q>=l||a[i].age<0)return 4;
  counts[a[i].q]++;
 }
 vector<Counts> pop(l);vector<float> damp(l),logd(l);
 for(int i=0;i<l;i++){
  if(counts[i]<1)return 5;
  pop[i]=size5(y[i]);damp[i]=1.f/sqrtf(counts[i]);logd[i]=logf(counts[i]);
 }
 int error=0;
 #pragma omp parallel num_threads(threads) reduction(+:error)
 {
  vector<Score> s(l);vector<Stats> u(n);vector<array<float,P>> rank(n);
  vector<I> touched(n),ix(n);
  #pragma omp for schedule(static)
  for(int i=0;i<m;i++){
   Counts b=size5(x[i]);
   for(int j=0;j<l;j++)s[j]=evidence(x[i],b,y[j],pop[j]);
   fill(u.begin(),u.end(),Stats{});
   for(int j=0;j<e;j++)u[a[j].t].add(s[a[j].q],a[j],damp[a[j].q],logd[a[j].q]);
   fill(touched.begin(),touched.end(),0);
   float* matrix=surface+i*(K+H)*C;
   for(int j=0;j<H;j++){
    int t=reverse[native[i*H+j]];
    if(t<0)fill(matrix+j*C,matrix+(j+1)*C,0.f);
    else{u[t].give(matrix+j*C);touched[t]=1;}
   }
   int ct=0;
   for(int j=0;j<n;j++)if(!touched[j]){
    rank[j]=u[j].ranks();
    ix[ct++]=j;
   }
   array<array<I,K>,P> offers;
   for(int k=0;k<P;k++){
    partial_sort(ix.begin(),ix.begin()+K,ix.begin()+ct,[&](int f,int g){
     return (rank[f][k]!=rank[g][k])?rank[f][k]>rank[g][k]:f<g;
    });
    copy(ix.begin(),ix.begin()+K,offers[k].begin());
   }
   int t=0;
   for(int j=0;j<K&&t<K;j++)for(int k=0;k<P&&t<K;k++){
    int x0=offers[k][j];if(touched[x0])continue;
    touched[x0]=1;
    out[i*K+t]=rec[x0];u[x0].give(matrix+(H+t)*C);t++;
   }
   if(t!=K)error++;
  }
 }
 return error?6:0;
}
