// Orientation-independent ligand features. Each branch shares atom identities,
// a graph topology, aggregation, dimensions and learned compression budget.
// The matched control shuffles distances within a molecule and bond count.
// Its generated distances need not correspond to any realizable conformer.
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#if defined(_WIN32)
#define EXPOSE extern "C" __declspec(dllexport)
#else
#define EXPOSE extern "C"
#endif
namespace {
constexpr int M=68,C=3,T=M*(M-1)/2;
constexpr int PAIRS=360,BENDS=4*78*3,D=PAIRS+BENDS;
using FT=std::array<float,D>;
using SQ=std::array<float,M*M>;
using INT=std::array<int,M>;
struct Atom{int n,cat;int bits[8];float mult;};
struct Link{int i,j,g,order;};
inline int tri(int i,int j){
 int a=std::min(i,j),b=std::max(i,j);
 return b*(b+1)/2+a;
}
constexpr float centres[10]={1.20f,2.03f,2.94f,3.94f,5.03f,6.30f,7.92f,9.95f,12.86f,16.95f};
inline void radial(float x,int &j,float &p) {
 if(x<=centres[0]) {j=0;p=0.f;return;}
 if(x>=centres[9]) {j=8;p=1.f;return;}
 j=0;
 while(x>centres[j+1])j++;
 p=(x-centres[j])/(centres[j+1]-centres[j]);
}
int category(int flag){
 // Family markers from RDKit feature invariants, then unmarked C and other.
 if(flag&(1|16))return 0;
 if(flag&(2|32))return 1;
 if(flag&4)return 2;
 return 3;
}
uint32_t draw(uint32_t& state){
 state^=state<<13;state^=state>>17;state^=state<<5;
 return state;
}
void record(int n,const Atom* tags,const SQ &dist,FT &out,float w){
 for(int i=0;i<n;i++){
  for(int j=i+1;j<n;j++){
   int p;float t;radial(dist[i*M+j],p,t);
   float a=w*tags[i].mult*tags[j].mult;
   for(int u=0;u<tags[i].n;u++)for(int v=0;v<tags[j].n;v++){
    int k=tri(tags[i].bits[u],tags[j].bits[v])*10+p;
    out[k]+=a*(1.f-t);out[k+1]+=a*t;
   }
  }
  // Center-conditioned valence angles at all molecular length scales.
  // Two endpoint shell categories plus their chord determine the angle.
  INT group;std::array<float,M> squared,inverse;
  for(int j=0;j<n;j++)if(i!=j){
   float d=dist[i*M+j];
   group[j]=tags[j].cat*3+(d>3.45f)+(d>6.8f);
   squared[j]=d*d;inverse[j]=1.f/d;
  }
  int offset=PAIRS+tags[i].cat*78*3;
  for(int j=0;j<n;j++)if(i!=j)for(int k=j+1;k<n;k++)if(i!=k){
   int index=offset+tri(group[j],group[k])*3;
   float chord=dist[j*M+k];
   float raw=.5f*(squared[j]+squared[k]-chord*chord)*inverse[j]*inverse[k];
   float c=std::max(-1.f,std::min(1.f,raw));
   out[index+1]+=w*(1.f-std::abs(c));
   out[index+(c>0.f?2:0)]+=w*std::abs(c);
  }
 }
}
struct Workspace{
 SQ current{},scrambled{},path{};
 FT molecular[4];
 Atom tags[M];
 Link pair[T];
 std::vector<int> bins[M];
 bool run(int n,int count,const uint8_t* graph,const uint8_t* flags,
   const int16_t* xyz,uint32_t seed,float* dest,float* stats){
  if(n<2||n>M||count<1||count>C||seed==0)return false;
  for(int i=0;i<M;i++)bins[i].clear();
  int index=0;
  for(int i=0;i<n;i++){
   Atom &x=tags[i];x.n=0;
   x.cat=category(flags[i]);
   for(int j=0;j<8;j++)if(flags[i]&(1<<j))x.bits[x.n++]=j;
   if(!x.n)return false;
   x.mult=1.f/x.n;
   for(int j=i+1;j<n;j++){
    int g=graph[index];if(g<=0||g>=M)return false;
    path[i*M+j]=path[j*M+i]=1.43f*std::pow(float(g),.84f);
    pair[index]={i,j,g,index};
    bins[g].push_back(index);
    index++;
   }
  }
  int changes=0;
  // Reuse the same assignment for all generated conformers of one molecule.
  for(int g=1;g<M;g++){
   auto &v=bins[g];
   for(int j=int(v.size())-1;j>0;j--){
    auto shift=draw(seed)%uint32_t(j+1);
    std::swap(pair[v[j]].order,pair[v[shift]].order);
   }
   for(int p:v)changes+=(pair[p].order!=p);
  }
  for(auto &m:molecular)m.fill(0.f);
  record(n,tags,path,molecular[0],1.f);
  float total=0.f;
  for(int c=0;c<count;c++){
   const int16_t* positions=xyz+c*M*3;
   for(int k=0;k<index;k++){
    int i=pair[k].i,j=pair[k].j;
    int u=positions[3*i]-positions[3*j],v=positions[3*i+1]-positions[3*j+1],w=positions[3*i+2]-positions[3*j+2];
    float d=.01f*std::sqrt(float(double(u)*u+double(v)*v+double(w)*w));
    if(!(d>0.f))return false;
    current[i*M+j]=current[j*M+i]=d;
   }
   for(int k=0;k<index;k++){
    Link a=pair[k],b=pair[a.order];if(a.g!=b.g)return false;
    float d=current[b.i*M+b.j];
    scrambled[a.i*M+a.j]=scrambled[a.j*M+a.i]=d;
    total+=std::abs(d-current[a.i*M+a.j]);
   }
   if(c==0)record(n,tags,current,molecular[1],1.f);
   record(n,tags,current,molecular[2],1.f/count);
   record(n,tags,scrambled,molecular[3],1.f/count);
  }
  stats[0]=float(changes)/index;stats[1]=total/(count*index);
  for(int t=0;t<4;t++) {
   auto &m=molecular[t];
   double a=0.,b=0.;
   for(int k=0;k<PAIRS;k++)a+=m[k];
   for(int k=PAIRS;k<D;k++)b+=m[k];
   int trip=n*(n-1)*(n-2)/2;
   if(std::abs(a-index)>1.e-4*index||std::abs(b-trip)>1.e-4*trip)return false;
   for(int k=0;k<PAIRS;k++)dest[t*D+k]=std::sqrt(float(m[k]*.50/a));
   for(int k=PAIRS;k<D;k++)dest[t*D+k]=(trip>0)?std::sqrt(float(m[k]*.50/b)):0.f;
  }
  return true;
 }
};
}
EXPOSE int spatial_features(int rows,int threads,int width,int nmode,
 const uint16_t* n,const uint8_t* nc,const uint8_t* graph,const uint8_t* tag,
 const int16_t* xyz,const int32_t* seeds,float* out,float* diagnostics){
 if(rows<=0||threads<=0||width!=D||nmode!=4)return 1;
 int errors=0;
 #pragma omp parallel num_threads(threads) reduction(+:errors)
 {
  Workspace space;
  #pragma omp for schedule(dynamic,16)
  for(int i=0;i<rows;i++){
   if(!space.run(n[i],nc[i],graph+size_t(i)*T,tag+size_t(i)*M,xyz+size_t(i)*M*3*C,
       uint32_t(seeds[i]),out+size_t(i)*4*D,diagnostics+size_t(i)*2))errors++;
  }
 }
 return errors?2:0;
}
