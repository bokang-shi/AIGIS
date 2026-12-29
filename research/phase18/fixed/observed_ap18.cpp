// Expected AP under the grouped-training count prior.
// Compute normalized assignment moments via coefficient reverse derivatives.
// A second pass with a forced, removed active slot gives each cross moment.
// The exact top K order is obtained by subset DP on the supplied shortlist.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <omp.h>
#ifdef _WIN32
#define OUT extern "C" __declspec(dllexport)
#else
#define OUT extern "C"
#endif
namespace {
using R=double;
constexpr int M=72,K=12,MAXC=12;
struct Scratch {
 std::vector<R> f,b,c,prior,w,adj,work;
 R h[M],l[M],active[M],weak[M],first[M],tmp[M];
 int cap,rows,A,W,cols,count; bool independent;
 // For independent fits the unrestricted weak report is an independent
 // draw from a second urn. Allow both assignments at one position.
 void forward(int omit){
  std::fill(f.begin(),f.begin()+count,0.);f[0]=1.;
  for(int i=0;i<rows;i++){
   const R *u=&f[i*count];R *v=&f[(i+1)*count];
   if(i==omit){std::copy(u,u+count,v);continue;}
   for(int a=0;a<=A;a++)for(int d=0;d<=W;d++){
    int r=a*cols+d;
    v[r]=u[r]+(a?h[i]*u[r-cols]:0.)+(d?l[i]*u[r-1]:0.)
       +(independent&&a&&d?h[i]*l[i]*u[r-cols-1]:0.);
   }
  }
 }
 void backward(const std::vector<R>& init,int omit,R* p,R* q){
  std::copy(init.begin(),init.end(),b.begin());
  for(int i=rows-1;i>=0;i--){
   if(i==omit){p[i]=0.;if(q)q[i]=0.;continue;}
   const R *u=&f[i*count];R ma=0.,mw=0.;
   for(int a=0;a<=A;a++)for(int d=0;d<=W;d++){
    const int r=a*cols+d;
    const R ax=a<A?h[i]*b[r+cols]:0.;
    const R wx=d<W?l[i]*b[r+1]:0.;
    const R both=independent&&a<A&&d<W?h[i]*l[i]*b[r+cols+1]:0.;
    c[r]=b[r]+ax+wx+both;
    ma+=u[r]*(ax+both);mw+=u[r]*(wx+both);
   }
   p[i]=ma;if(q)q[i]=mw;b.swap(c);
  }
 }
 int run(int n,int r,int k,int na,int nw,const double *prob,const double *ap,const double *raw,
          int free_weak,double *posterior,int32_t *slots,double *moment){
  if(n<r||n>M||r<k||r>K||k<1||na<1||na>MAXC||nw<0||nw>MAXC)return 1;
  A=na;W=nw;cols=W+1;rows=n;count=(A+1)*cols;independent=free_weak!=0;
  f.resize((n+1)*count);b.resize(count);c.resize(count);
  prior.resize(count);adj.resize(count);work.resize(count);
  R m1=raw[0],m2=raw[1],z1=0.,z2=0.;
  for(int i=0;i<n;i++){m1=std::max(m1,raw[2*i]);m2=std::max(m2,raw[2*i+1]);}
  for(int i=0;i<n;i++){
   z1+=(h[i]=std::exp(raw[2*i]-m1));z2+=(l[i]=std::exp(raw[2*i+1]-m2));
  }
  for(int i=0;i<n;i++){h[i]/=z1;l[i]/=z2;}
  forward(-1);
  R total=0.,a0=0.,w0=0.,u0=0.;
  for(int a=0;a<=A;a++)for(int d=0;d<=W;d++){
   int j=a*cols+d;
   prior[j]=0.;adj[j]=0.;
   if(prob[j]==0.&&ap[j]==0.)continue;
   R z=f[n*count+j];
   if(!std::isfinite(z)||z<1.e-240||prob[j]<0.||ap[j]<0.||(!a&&ap[j]!=0.))return 2;
   prior[j]=prob[j]/z;adj[j]=ap[j]/z;
   total+=prob[j];a0+=a*prob[j];w0+=d*prob[j];u0+=a*ap[j];
  }
  if(std::abs(total-1.)>1.e-9||u0<=0.||u0>1.+1.e-8)return 3;
  backward(prior,-1,active,weak);
  backward(adj,-1,first,nullptr);
  int pos[M];
  for(int i=0;i<n;i++){
   if(!std::isfinite(active[i]+weak[i]+first[i])||first[i]<0.||first[i]>1.+1.e-8||
         std::max(active[i],weak[i])>1.+1.e-9||(!independent&&active[i]+weak[i]>1.+1.e-9))return 4;
   posterior[3*i]=active[i];posterior[3*i+1]=weak[i];posterior[3*i+2]=first[i];
   a0-=active[i];w0-=weak[i];u0-=first[i];pos[i]=i;
  }
  if(std::max({std::abs(a0),std::abs(w0),std::abs(u0)})>1.e-8)return 5;
  std::partial_sort(pos,pos+r,pos+n,[&](int i,int j){return first[i]>first[j]||(first[i]==first[j]&&i<j);});
  for(int p=0;p<r;p++){
   int i=slots[p]=pos[p];
   // Divide out the selected slot by re-evaluating the polynomial
   // without it. A weak choice on that slot remains possible only in
   // the independent control.
   forward(i);
   for(int a=0;a<=A;a++)for(int d=0;d<=W;d++){
    int j=a*cols+d;
    work[j]=a<A?h[i]*(adj[j+cols]+(independent&&d<W?l[i]*adj[j+cols+1]:0.)):0.;
   }
   backward(work,i,tmp,nullptr);
   for(int q=0;q<r;q++){
    int other=pos[q];
    R v=i==other?first[i]:tmp[other];
    if(!std::isfinite(v)||v<0.||v>std::min(first[i],first[other])+1.e-9)return 6;
    moment[p*r+q]=v;
    if(q<p&&std::abs(v-moment[q*r+p])>1.e-9)return 7;
   }
  }
  return 0;
 }
};
struct Order {
 R dp[1<<K];int last[1<<K];R subtotal[K][1<<K];
 int solve(int r,int k,const double *mom,int32_t *order,double *comparison){
  if(r>12||k>r||k<1)return 8;
  int size=1<<r;dp[0]=0.;int pick=0;R best=-1.;
  for(int i=0;i<r;i++)subtotal[i][0]=mom[i*r+i];
  for(int mask=1;mask<size;mask++){
   int j=__builtin_ctz(mask),prior=mask&(mask-1);
   for(int i=0;i<r;i++)subtotal[i][mask]=subtotal[i][prior]+mom[i*r+j];
   int n=__builtin_popcount(mask);if(n>k)continue;
   R v=-1.;int index=0;
   for(int x=mask;x;x&=(x-1)){
    int i=__builtin_ctz(x),prev=mask^(1<<i);
    R trial=dp[prev]+subtotal[i][prev]/n;
    // Resolve exact ties in favour of the original shortlist order.
    if(trial>=v){v=trial;index=i;}
   }
   dp[mask]=v;last[mask]=index;
   if(n==k&&v>best){best=v;pick=mask;}
  }
  R baseline=0.;
  for(int i=k-1;i>=0;i--){
   int j=last[pick];order[i]=j;pick^=1<<j;
   baseline+=subtotal[i][(1<<i)-1]/(1+i);
  }
  comparison[0]=baseline;comparison[1]=best;
  if(!std::isfinite(baseline+best)||baseline>best+1.e-10||best>1.+1.e-8)return 9;
  return 0;
 }
};
}
OUT int joint_moments(int queries,int threads,int r,int k,int A,int W,int independent,
     const int32_t *offset,const double *prob,const double *ap,const double *score,
     double *posterior,int32_t *slot,double *mom,int32_t *order,double *comparison){
 if(queries<1||threads<1||threads>96||r<k||k<1||r>K||offset[0])return 10;
 int status=0;
 #pragma omp parallel num_threads(threads) reduction(max:status)
 {
  Scratch s;std::vector<Order> dp(1);
  #pragma omp for schedule(static)
  for(int q=0;q<queries;q++){
   int start=offset[q],n=offset[q+1]-start;
   int err=s.run(n,r,k,A,W,prob,ap,score+2*start,independent,posterior+3*start,slot+r*q,mom+r*r*q);
   if(!err)err=dp[0].solve(r,k,mom+r*r*q,order+k*q,comparison+2*q);
   status=std::max(status,err);
  }
 }
 return status;
}

