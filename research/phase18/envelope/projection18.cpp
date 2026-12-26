// Compact molecular neighbourhood geometry. No assay outcomes from the query cohort.
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <cstring>
#ifdef _WIN32
#define PUBLIC extern "C" __declspec(dllexport)
#else
#define PUBLIC extern "C"
#endif
using namespace std;
constexpr int V=5,L=32,Q=V*L,CAP=35,SPLIT=658360,NF=18;
using word=uint64_t;
struct Donor {
 int id, sign, perm;
 double s;
 int count[V], common[V];
 const word* x;
};
inline double tanimoto(int a,int b,int c) {return (double)c/max(1,a+b-c);}
inline double mix(int v) {return (v? .11 : .56);}
inline uint32_t scr(uint32_t x){ x^=x>>16; x*=0x7feb352d; x^=x>>15; x*=0x846ca68b; return x^(x>>16); }
struct Shape {
 Donor a[CAP];int n;
 double gram[CAP][CAP],uni[CAP][CAP],common[CAP][CAP];
 void field(const word *q){
   int nq[V]={};
   for(int k=0;k<V;k++)for(int m=k*L;m<(k+1)*L;m++)nq[k]+=__builtin_popcountll(q[m]);
   for(int i=0;i<n;i++){
    Donor& d=a[i];d.s=0;const word* x=d.x;
    for(int k=0;k<V;k++){
     int count=0,inter=0;
     for(int m=k*L;m<(k+1)*L;m++){
      count+=__builtin_popcountll(x[m]);inter+=__builtin_popcountll(q[m]&x[m]);
     }
     d.s+=mix(k)*tanimoto(nq[k],count,inter);
     d.count[k]=count;d.common[k]=inter;
    }
    gram[i][i]=1.;uni[i][i]=common[i][i]=d.s;
    for(int j=0;j<i;j++){
     const word* y=a[j].x;
     double g=0.,u=0.,c=0.;
     for(int k=0;k<V;k++){
      int both=0,sub=0;
      for(int m=k*L;m<(k+1)*L;m++){
       word w=x[m]&y[m];
       both+=__builtin_popcountll(w);sub+=__builtin_popcountll(w&q[m]);
      }
      int ni=d.count[k],nj=a[j].count[k];
      g+=mix(k)*tanimoto(ni,nj,both);
      u+=mix(k)*tanimoto(nq[k],ni+nj-both,d.common[k]+a[j].common[k]-sub);
      c+=mix(k)*tanimoto(nq[k],both,sub);
     }
     gram[i][j]=gram[j][i]=g;uni[i][j]=uni[j][i]=u;common[i][j]=common[j][i]=c;
    }
   }
 }
 int solve(float *out,int want,bool permute){
  int p[CAP],b=0;double raw=-1;int u=-1,v=-1;double blend=0;
  for(int i=0;i<n;i++)if(!want||(permute?a[i].perm:a[i].sign)==want){
   p[b++]=i;if(a[i].s>raw+1.e-12){raw=a[i].s;u=v=i;}
  }
  if(!b){memset(out,0,NF*sizeof(float));return 0;}
  double best=raw,us=0.,cs=0.,ub=0.,cb=0.,sep=0.,mult=0.,mu=0.,wt=0.,kk=0.;
  for(int i=0;i<b;i++){
   int x=p[i];double sx=a[x].s;
   double h=exp(11*(sx-raw));wt+=h;mu+=sx*h;
   for(int j=0;j<i;j++){
    int y=p[j];double sy=a[y].s;
    double dis=1-gram[x][y];
    double gain=sy-sx+dis;
    double t=dis>1.e-9?clamp(.5*gain/dis,0.,1.):0.;
    double score=sx+t*(gain-t*dis);
    if(score>best+1.e-12){best=score;u=x;v=y;blend=t;sep=dis;}
    us=max(us,uni[x][y]);cs=max(cs,common[x][y]);
    ub=max(ub,uni[x][y]-max(sx,sy));cb=max(cb,common[x][y]-max(sx,sy));
    kk+=gram[x][y];mult++;
   }
  }
  double w[CAP]={},m[CAP]={};w[u]=1-blend;w[v]+=blend;
  for(int j=0;j<b;j++){int i=p[j];m[i]=(1-blend)*gram[i][u]+blend*gram[i][v];}
  double dot=(1-blend)*a[u].s+blend*a[v].s;
  double norm=(1-blend)*m[u]+blend*m[v];
  for(int it=0;it<16;it++){
   double grad=-1.e8;int pick=p[0];
   for(int j=0;j<b;j++){int i=p[j];double x=a[i].s-m[i];if(x>grad+1.e-12){grad=x;pick=i;}}
   double slope=grad-dot+norm;
   double curve=1-2*m[pick]+norm;if(curve<1.e-10||slope<=1.e-7)break;
   double step=min(1.,slope/curve),z=1.-step;
   norm=z*z*norm+2*z*step*m[pick]+step*step;
   dot=z*dot+step*a[pick].s;
   for(int j=0;j<b;j++){int i=p[j];w[i]*=z;m[i]=z*m[i]+step*gram[i][pick];}
   w[pick]+=step;
  }
  double convex=dot+.5*(1.-norm),pos=0.,sq=0.,chance=0.,sumw=0.,unclear=0.;
  if(best<raw-1.e-8||convex<best-1.e-7||convex>1+1.e-8)return 7;
  for(int j=0;j<b;j++){
   int i=p[j];double h=w[i];sq+=h*h;sumw+=h;int s=permute?a[i].perm:a[i].sign;
   pos+=h*s;chance+=exp(11*(a[i].s-raw))*s;unclear+=(s==0);
  }
  if(abs(sumw-1.)>1.e-7)return 8;
  double r[NF]={1.*b,raw,mu/wt,log(wt),chance/wt,unclear,best,best-raw,sep,convex,convex-best,1./sq,us,cs,ub,cb,pos,mult?kk/mult:0.};
  for(int j=0;j<NF;j++)out[j]=r[j];
  return 0;
 }
};
PUBLIC int score18(int n,const int* query,const word* q,const word* a,const word* b,const int* idx,
                   const unsigned char* masks,const float* previous,float* out,double* delta){
 double err=0.;Shape pool;int collapsed=0,conflicting=0;
 for(int t=0;t<n;t++){
  pool.n=0;int order[CAP],role[CAP],m=0;
  for(int j=0;j<CAP;j++){
   int ref=idx[t*CAP+j],mask=masks[t*CAP+j];if(ref<0)continue;
   if(ref>=1401655||!mask)return 1;
   int s=!!(mask&53)-!!(mask&74);
   int i=0;while(i<pool.n&&pool.a[i].id!=ref)i++;
   if(i<pool.n){if(pool.a[i].sign!=s)return 2;continue;}
   Donor& d=pool.a[pool.n++];d={};d.sign=d.perm=s;d.id=ref;
   d.x=ref>=SPLIT?b+1LL*(ref-SPLIT)*Q:a+1LL*ref*Q;
  }
  sort(pool.a,pool.a+pool.n,[](const Donor& l,const Donor& r){return l.id<r.id;});
  // References from different archives can share the entire fingerprint.
  // They must not split the response between indistinguishable vertices.
  int unique=0;
  for(int i=0;i<pool.n;i++){
    Donor d=pool.a[i];int j=0;
    while(j<unique&&memcmp(pool.a[j].x,d.x,Q*sizeof(word))!=0)++j;
    if(j==unique){pool.a[unique++]=d;continue;}
    collapsed++;
    if(pool.a[j].sign!=d.sign){
      conflicting++;pool.a[j].sign=pool.a[j].perm=0;
    }
  }
  pool.n=unique;
  pool.field(q+1LL*query[t]*Q);
  for(int j=0;j<CAP;j++){
   int ref=idx[t*CAP+j];if(ref<0)continue;
   int i=0;while(i<pool.n&&pool.a[i].id!=ref)i++;
   if(i==pool.n){
     const word* row=ref>=SPLIT?b+1LL*(ref-SPLIT)*Q:a+1LL*ref*Q;
     i=0;while(i<pool.n&&memcmp(row,pool.a[i].x,Q*sizeof(word))!=0)++i;
     if(i==pool.n)return 3;
   }
   err=max(err,abs(pool.a[i].s-previous[t*CAP+j]));
  }
  for(int i=0;i<pool.n;i++)if(pool.a[i].sign){order[m]=i;role[m++]=pool.a[i].sign;}
  sort(order,order+m,[&](int i,int j){return scr(pool.a[i].id+187917u)<scr(pool.a[j].id+187917u);});
  for(int i=0;i<m;i++)pool.a[order[i]].perm=role[i];
  const int signs[6]={0,1,-1,0,1,-1};
  for(int k=0;k<6;k++){
   int code=pool.solve(out+(t*6+k)*NF,signs[k],k>=3);
   if(code)return code;
  }
 }
 delta[0]=err;delta[1]=collapsed;delta[2]=conflicting;return 0;
}
