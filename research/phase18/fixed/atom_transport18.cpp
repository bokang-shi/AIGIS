// Local chemical environments, one-to-one atom matching and bond diagnostics.
// Fixed historical structure indices. No biological outcomes in this unit.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>
#if defined(_WIN32)
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
namespace {
constexpr int M=68, T=M*(M-1)/2, F=10, K=11;
using Code=uint8_t;
struct Link {Code j,v;};
struct Graph {
 int n,degree[M],edges;
 const Code *node,*bond;
 Link outgoing[M][M]; int shuffled[M];
 inline const Code* atom(int i,bool rotate) const {return node+F*(rotate?shuffled[i]:i);}
 inline Code at(int i,int j)const {
   if(i==j)return 0;
   if(i>j)std::swap(i,j);
   return bond[j*(j-1)/2+i];
 }
 bool load(int ix,const Code *sizes,const Code *vertices,const Code *links) {
   n=sizes[ix];if(n<2||n>M)return false;
   node=vertices+size_t(ix)*M*F; bond=links+size_t(ix)*T;
   std::fill_n(degree,n,0);edges=0;
   for(int j=1;j<n;++j)for(int i=0;i<j;++i) {
     Code value=bond[j*(j-1)/2+i];
     if(value<2)return false;
     if(value<M)continue;
     outgoing[i][degree[i]++]={Code(j),value};
     outgoing[j][degree[j]++]={Code(i),value};++edges;
   }
   uint32_t seed=2166136261u;
   for(int i=0;i<n*F;++i)seed=(seed^node[i])*16777619u;
   for(int i=0;i<n;++i){
    if(degree[i]<1||degree[i]>30||degree[i]+1!=node[F*i+2])return false;
    shuffled[i]=i;
   }
   int entry[M],previous[M];std::fill_n(entry,M,-1);std::fill_n(previous,M,-1);
   // Deterministic cyclic reassignment within each atom degree, on both
   // sides of the comparison. The atom histogram and graph stay fixed.
   int order[M];std::iota(order,order+n,0);
   for(int k=n-1;k>0;--k){
     seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;
     int j=int(seed%uint32_t(k+1));std::swap(order[k],order[j]);
   }
   for(int k=0;k<n;++k) {
    int i=order[k],tag=degree[i];
    if(entry[tag]<0)entry[tag]=i;
    if(previous[tag]>=0)shuffled[previous[tag]]=i;
    previous[tag]=i;shuffled[i]=entry[tag];
   }
   return true;
 }
};
inline int family(int z){
 if(z==6)return 1;
 if(z==7||z==15)return 2;
 if(z==8||z==16||z==34)return 3;
 if(z==9||z==17||z==35||z==53)return 4;
 return 5;
}
inline float weight(const Code *a) {
 return 1.f+float(a[0]!=6)*.5f+float((a[1]&51)!=0)*.44f+float(a[4]!=16)*.48f;
}
inline float compatible(const Code *a,const Code *b){
 const float z=a[0]==b[0]?1.f:family(a[0])==family(b[0])?.68f:.12f;
 const float f=a[1]==b[1]?1.f:(a[1]&b[1])?.67f:0.f;
 float c=.42f*z+.26f*f+.11f*(a[6]==b[6])+.08f*(a[5]==b[5])
    +.08f/(1+std::abs(int(a[2])-int(b[2])))+.05f/(1+std::abs(int(a[3])-int(b[3])));
 if(a[4]!=b[4])c*=.64f;
 if(a[8]!=b[8])c*=(a[8]>1&&b[8]>1?.63f:.91f);
 return c;
}
inline float edge(Code a,Code b){
 if(a<M||b<M)return 0.f;
 if(a==b)return 1.f;
 int x=a-M,y=b-M;
 return .54f+.27f*(x%5==y%5)+.11f*((x/10)%2==(y/10)%2);
}
// Rectangular assignment solver. n<=m, at most one use of any atom.
// A constant shift makes every edge cost nonnegative.
using Matrix=std::array<float,M*M>;
double match(const Matrix &score,int n,int m,int *dest){
 double a[M+1]={},b[M+1]={},best[M+1];
 int p[M+1]={},via[M+1];
 bool used[M+1];
 for(int i=1;i<=n;++i){
  p[0]=i;int j0=0;
  std::fill_n(best,m+1,1.e20);std::fill_n(used,m+1,false);
  do{
   used[j0]=true;int i0=p[j0],next=0;double dist=1.e20;
   const float *row=score.data()+(i0-1)*m;
   double offset=1.-a[i0];
   for(int j=1;j<=m;++j)if(!used[j]){
     double v=offset-double(row[j-1])-b[j];
     if(v<best[j]){best[j]=v;via[j]=j0;}
     if(best[j]<dist){dist=best[j];next=j;}
   }
   for(int j=0;j<=m;++j){
    if(used[j]){a[p[j]]+=dist;b[j]-=dist;}
    else best[j]-=dist;
   }
   j0=next;
  }while(p[j0]!=0);
  do{
   int prev=via[j0];p[j0]=p[prev];j0=prev;
  }while(j0);
 }
 for(int j=1;j<=m;++j)if(p[j])dest[p[j]-1]=j-1;
 double total=0.;
 for(int i=0;i<n;++i)total+=score[i*m+dest[i]];
 return total;
}
void evaluate(const Graph &a,const Graph &b,bool rotate,float *out){
 const int n=a.n,m=b.n;const double norm=2./(n+m);
 Matrix raw,d1,d2;
 double mass=0.;
 for(int i=0;i<n;++i)mass+=weight(a.atom(i,rotate));
 for(int j=0;j<m;++j)mass+=weight(b.atom(j,rotate));
 for(int i=0;i<n;++i)for(int j=0;j<m;++j){
  raw[i*m+j]=compatible(a.atom(i,rotate),b.atom(j,rotate));
 }
 const Matrix *src=&raw;
 int order[M];
 if(!rotate)out[0]=float(norm*match(raw,n,m,order));
 for(int k=0;k<3;++k){
  Matrix &next=(k%2)?d2:d1;
  for(int i=0;i<n;++i){
   const Link *av=a.outgoing[i];const int h=a.degree[i];
   for(int j=0;j<m;++j){
    const Link *bv=b.outgoing[j];const int l=b.degree[j];
    float vmax[M];std::fill_n(vmax,l,0.f);
    float total=0.f;
    for(int x=0;x<h;++x){
     float u=0.f;const float *f=src->data()+av[x].j*m;
     for(int y=0;y<l;++y){
      float r=f[bv[y].j]*edge(av[x].v,bv[y].v);
      u=std::max(u,r);vmax[y]=std::max(vmax[y],r);
     }
     total+=u;
    }
    for(int y=0;y<l;++y)total+=vmax[y];
    float inv=1.f/float(h+l);
    next[i*m+j]=raw[i*m+j]*(.16f+.84f*total*inv*(1.f-.16f*std::abs(h-l)*inv));
   }
  }
  src=&next;
 }
 const Matrix &f=*src;
 float best[M]={};double loose=0.;
 for(int i=0;i<n;++i){
  float row=0.f;
  for(int j=0;j<m;++j){
   const float s=f[i*m+j];
   row=std::max(row,s);best[j]=std::max(best[j],s);
  }
  loose+=row;
 }
 for(int j=0;j<m;++j)loose+=best[j];
 double optimal=match(f,n,m,order),chemical=0.,bonds=0.;
 for(int i=0;i<n;++i){
  int j=order[i];float score=f[i*m+j];
  chemical+=score*(weight(a.atom(i,rotate))+weight(b.atom(j,rotate)));
  for(int l=0;l<a.degree[i];++l){
   const Link &e=a.outgoing[i][l];
   if(e.j<=i)continue;
   int v=order[e.j];float h=edge(e.v,b.at(j,v));
   bonds+=h*(.5f*score+.5f*f[e.j*m+v]);
  }
 }
 auto idx=rotate?5:1;
 out[idx]=float(loose/(n+m));out[idx+1]=float(optimal*norm);
 out[idx+2]=float(chemical/mass);out[idx+3]=float(bonds*2./(a.edges+b.edges));
 if(!rotate){
   out[9]=float(optimal/n);out[10]=float(optimal/m);
 }
}
}
API int align_molecules(int nquery,int donors,int count,int width,int threads,
  const Code *sizes,const Code *nodes,const Code *bonds,const int *q,const int *choices,float *out){
 if(nquery<=0||donors<=0||count<=0||width<=0||threads<1)return 1;
 int error=0;
 #pragma omp parallel for schedule(dynamic,1) num_threads(threads) reduction(max:error)
 for(int row=0;row<count;++row){
  Graph a,b;
  if(q[row]<0||q[row]>=nquery||!a.load(donors+q[row],sizes,nodes,bonds)){
   error=2;continue;
  }
  for(int k=0;k<width;++k){
   const size_t j=size_t(row)*width+k;
   const int ix=choices[j];float* slot=out+j*K;
   if(ix<0){std::fill_n(slot,K,0.f);continue;}
   if(ix>=donors||!b.load(ix,sizes,nodes,bonds)){error=3;break;}
   if(a.n<=b.n){
     evaluate(a,b,false,slot);evaluate(a,b,true,slot);
   }else{
     evaluate(b,a,false,slot);evaluate(b,a,true,slot);std::swap(slot[9],slot[10]);
   }
  }
 }
 return error;
}
