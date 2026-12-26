// Retrospective reporting contrasts within an already observed target pair.
// Group membership is fixed globally per document, endpoint class and pair.
// No other query contributes to the response for the current structure.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <omp.h>
#ifdef _WIN32
#define RUNNER extern "C" __declspec(dllexport)
#else
#define RUNNER extern "C"
#endif
using u64=uint64_t;
using s16=int16_t;
struct FP {u64 w[160];};
struct Count {int c[5];};
static inline Count counts(const FP& x) {
 Count ret={};
 for(int k=0;k<5;k++)for(int j=0;j<32;j++)ret.c[k]+=__builtin_popcountll(x.w[32*k+j]);
 return ret;
}
static inline double sim(const FP& a,const FP& b,const Count& m,const Count& n) {
 double s[5]={};
 for(int k=0;k<5;k++){
  int x=0;
  for(int j=0;j<32;j++)x+=__builtin_popcountll(a.w[32*k+j]&b.w[32*k+j]);
  s[k]=double(x)/std::max(1,m.c[k]+n.c[k]-x);
 }
 return std::sqrt(s[0]*(s[1]+s[2]+s[3]+s[4])*.25);
}
constexpr int M=6;
constexpr int R=7;
constexpr int K=4;
constexpr int WIDTH=6+2*M+K*R;
struct Observation {double x[M];int dir;};
struct Summary {
 double x[M]={};
 double den=0.;
 double p=0.,n=0.;int lp=0,ln=0;
 inline void add(const Observation& y,double w){
  den+=w;
  for(int j=0;j<M;j++)x[j]+=y.x[j]*w;
  if(y.dir>0){p+=w;lp++;}
  if(y.dir<0){n+=w;ln++;}
 }
 inline bool mixed()const{return lp>0 && ln>0;}
 inline double contrast()const{
  // Difference between mean affinity to the two opposing profiles.
  // A ratio of summed weights would instead recycle sign prevalence.
  if(!mixed())return 0.;
  const double plus=p/lp,minus=n/ln;
  return (plus-minus)/(plus+minus);
 }
};
struct Mixture {
 double x[M]={};
 double den=0.,rev=0.,num=0.;
 inline void add(const Summary& s,double w){
  for(int j=0;j<M;j++)x[j]+=s.x[j]*(w/s.den);
  den+=w;
  if(s.mixed()){rev+=w;num+=s.contrast()*w;}
 }
 inline void write(float* ret,bool use_reversal){
  for(int j=0;j<M;j++)ret[j]=float(x[j]/den);
  if(use_reversal)ret[M]=float(rev?num/rev:0.);
 }
};
struct Block {
 int i,j;double weight;double dose;
};
RUNNER int score(int m,int n,int h,int np,int nq,
 const FP* bank,const FP* query,const int* lig,const int* paper,const int* counts0,
 const int* y,const s16* breadth,const int* numeric,const float* delta,const float* pivot,
 const int* shift,const int* starts,const int* qid,float* answer){
 if(m<1||n<1||h<1||np<1||nq<1||counts0[np]!=h||starts[np]!=nq)return 1;
 std::vector<Count> nb(m),ns(n);
 for(int j=0;j<m;++j)nb[j]=counts(bank[j]);
 for(int j=0;j<n;++j)ns[j]=counts(query[j]);
 std::vector<Observation> obs(h);
 for(int i=0;i<h;++i){
  const double a=y[i]/2,b=y[i]%2,half=.5*delta[i];
  if(lig[i]<0||lig[i]>=m||a<0||b<0||a>1||b>1||breadth[i]<2)return 2;
  obs[i]=Observation{{a,b,a*b,
   numeric[i]?std::tanh((pivot[i]+half)/1.15)-(2.*a-1.):0.,
   numeric[i]?std::tanh((pivot[i]-half)/1.15)-(2.*b-1.):0.,
   numeric[i]?std::tanh(delta[i]/1.3):0.},int(a-b)};
  for(int k=0;k<3;k++)if(shift[3*i+k]<0||shift[3*i+k]>=h)return 3;
 }
 for(int j=0;j<nq;++j)if(qid[j]<0||qid[j]>=n)return 4;
 #pragma omp parallel for schedule(dynamic,1) num_threads(2)
 for(int p=0;p<np;++p){
  int begin=counts0[p],end=counts0[p+1];
  if(starts[p]==starts[p+1])continue;
  std::vector<Block> sections;Mixture prior;
  std::vector<Summary> static_cells;
  for(int i=begin;i<end;){
   int j=i;Summary cell;int npx=0;double widths=0.;
   while(j<end&&paper[j]==paper[i]){
    npx+=numeric[j];widths+=breadth[j];cell.add(obs[j],1.);++j;
   }
   // Each paper and endpoint contributes one profile. Saturating support
   // reduces overconfidence in a singleton while limiting panel-size bias.
   double weight=std::sqrt(double(j-i)/(2.+j-i))/std::sqrt(1.+widths/(8.*(j-i)));
   prior.add(cell,weight);
   static_cells.push_back(cell);
   sections.push_back(Block{i,j,weight,double(npx)/(j-i)});
   i=j;
  }
  for(int u=starts[p];u<starts[p+1];++u){
   int z=qid[u];float* ret=answer+WIDTH*u;
   double peak=0.,second=0.,weighted=0.,mass2=0.,potency=0.;
   Mixture program,local[K];
   for(size_t g=0;g<sections.size();++g){
    const Block& d=sections[g];Summary cells[K];
    double kernel=0.,local_peak=0.;
    for(int i=d.i;i<d.j;++i){
     int f=lig[i];
     const double s=sim(bank[f],query[z],nb[f],ns[z]);
     local_peak=std::max(local_peak,s);
     const double v=std::exp(16.*s);
     kernel+=std::exp(12.*s);
     cells[0].add(obs[i],v);
     for(int k=1;k<K;++k)cells[k].add(obs[shift[3*i+k-1]],v);
    }
    const double w=d.weight*kernel/(d.j-d.i);
    if(local_peak>peak){second=peak;peak=local_peak;}
    else if(local_peak>second)second=local_peak;
    weighted+=w*local_peak;mass2+=w*w;potency+=w*d.dose;
    program.add(static_cells[g],w);
    for(int k=0;k<K;++k)local[k].add(cells[k],w);
   }
   ret[0]=float(peak);ret[1]=float(second);ret[2]=float(weighted/program.den);
   ret[3]=float(mass2/(program.den*program.den));ret[4]=float(program.rev/program.den);
   ret[5]=float(potency/program.den);
   prior.write(ret+6,false);program.write(ret+6+M,false);
   for(int k=0;k<K;++k)local[k].write(ret+6+2*M+k*R,true);
  }
 }
 return 0;
}
