// Proper rotations over a frozen graph-based correspondence.
// Same assignment and coordinate ensembles for all matched controls.
// No conformer represents a bound complex or a solved molecular pose.
#include "atom_transport18.cpp"
namespace {
constexpr int OUTCOMES=14, CONFS=3;
using R=double;
struct P {R u[3];};
inline P reflect(P x,bool reflection){if(reflection)x.u[0]=-x.u[0];return x;}
struct Positions {
 int count;
 P xyz[CONFS][M]; int substitute[M];
 const float* shape;
 bool load(int addr,const Graph&g,const Code*confs,const int16_t*coords,const float*usr){
  count=confs[addr];if(count<1||count>CONFS)return false;
  shape=usr+size_t(addr)*CONFS*12;
  const int16_t *row=coords+size_t(addr)*CONFS*M*3;
  for(int k=0;k<count;++k)for(int i=0;i<g.n;++i)for(int j=0;j<3;++j)
   xyz[k][i].u[j]=.01*row[(k*M+i)*3+j];
  // Permute literal atomic positions within equal element and bond
  // degree. The coordinate multiset, label multiset, molecular shape,
  // graph-derived match, and conformer count remain unchanged.
  int ring[M];std::iota(ring,ring+g.n,0);
  uint32_t key=2166136261u;
  for(int i=0;i<g.n*F;i++)key=(key^g.node[i])*16777619u;
  for(int k=g.n-1;k>0;k--){
   key^=key<<13;key^=key>>17;key^=key<<5;
   int alt=int(key%uint32_t(k+1));std::swap(ring[k],ring[alt]);
  }
  for(int t=0;t<g.n;++t){
   const int i=ring[t];int j=i;
   for(int h=1;h<g.n;++h){
    int y=ring[(t+h)%g.n];
    if(g.degree[i]==g.degree[y]&&g.node[F*i]==g.node[F*y]){j=y;break;}
   }
   substitute[i]=j;
  }
  return true;
 }
};
struct Pairs{
 int n,m,id[M];
 R initial[M],focus[M],chemical,mass,schema;
 // Use exactly the original three-round atom neighbourhood weights.
 void score(const Graph&a,const Graph&b){
  n=a.n;m=b.n;
  Matrix raw,d1,d2;
  for(int i=0;i<n;++i)for(int j=0;j<m;++j)raw[i*m+j]=compatible(a.atom(i,false),b.atom(j,false));
  const Matrix*src=&raw;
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
  schema=match(*src,n,m,id)*2./(n+m);
  mass=0.;chemical=0.;
  for(int i=0;i<n;++i)mass+=weight(a.atom(i,false));
  for(int j=0;j<m;++j)mass+=weight(b.atom(j,false));
  for(int i=0;i<n;++i){
   const Code*left=a.atom(i,false);const Code*right=b.atom(id[i],false);
   initial[i]=(*src)[i*m+id[i]]*(weight(left)+weight(right));
   focus[i]=initial[i]*(1.+1.4*((left[1]&right[1]&51)!=0)+.6*(left[0]!=6&&right[0]!=6));
   chemical+=initial[i];
  }
 }
};
// Orthogonal Procrustes with a unit quaternion. Jacobi rotations pick the
// greatest algebraic eigenvalue, including if the magnitude is tied.
inline void rotation(const R c[3][3],R t[3][3]){
 R a[4][4]={};
 a[0][0]=c[0][0]+c[1][1]+c[2][2];
 a[0][1]=a[1][0]=c[1][2]-c[2][1];
 a[0][2]=a[2][0]=c[2][0]-c[0][2];
 a[0][3]=a[3][0]=c[0][1]-c[1][0];
 for(int i=0;i<3;i++)for(int j=0;j<3;j++)a[i+1][j+1]=c[i][j]+c[j][i]-(i==j?a[0][0]:0.);
 R v[4][4]={};for(int i=0;i<4;i++)v[i][i]=1.;
 for(int it=0;it<10;it++){
  bool any=false;
  for(int i=0;i<3;i++)for(int j=i+1;j<4;j++){
   R b=a[i][j];
   if(std::abs(b)<=1.e-14*(1.+std::abs(a[i][i])+std::abs(a[j][j])))continue;
   any=true;
   R phi=.5*(a[j][j]-a[i][i])/b;
   R u=std::copysign(1./(std::abs(phi)+std::sqrt(1.+phi*phi)),phi);
   R cs=1./std::sqrt(1.+u*u),sn=u*cs;
   a[i][i]-=u*b;a[j][j]+=u*b;a[i][j]=a[j][i]=0.;
   for(int h=0;h<4;h++){
    if(h!=i&&h!=j){
     R b1=a[h][i],b2=a[h][j];
     a[h][i]=a[i][h]=cs*b1-sn*b2;
     a[h][j]=a[j][h]=sn*b1+cs*b2;
    }
    R p=v[h][i],q=v[h][j];
    v[h][i]=cs*p-sn*q;v[h][j]=sn*p+cs*q;
   }
  }
  if(!any)break;
 }
 int j=0;for(int h=1;h<4;h++)if(a[h][h]>a[j][j])j=h;
 R r=v[0][j],x=v[1][j],y=v[2][j],z=v[3][j];
 t[0][0]=1.-2.*(y*y+z*z);t[0][1]=2.*(x*y-r*z);t[0][2]=2.*(x*z+r*y);
 t[1][0]=2.*(x*y+r*z);t[1][1]=1.-2.*(x*x+z*z);t[1][2]=2.*(y*z-r*x);
 t[2][0]=2.*(x*z-r*y);t[2][1]=2.*(y*z+r*x);t[2][2]=1.-2.*(x*x+y*y);
}
inline void distances(int n,const R*w,const P*x,const P*y,R*error){
 R p[3]={},q[3]={},total=0.;
 for(int a=0;a<n;a++){
  total+=w[a];
  for(int i=0;i<3;i++){p[i]+=w[a]*x[a].u[i];q[i]+=w[a]*y[a].u[i];}
 }
 for(int i=0;i<3;i++){p[i]/=total;q[i]/=total;}
 R c[3][3]={},t[3][3];
 for(int a=0;a<n;a++)for(int i=0;i<3;i++){
  R u=w[a]*(x[a].u[i]-p[i]);
  for(int j=0;j<3;j++)c[i][j]+=u*(y[a].u[j]-q[j]);
 }
 rotation(c,t);
 for(int a=0;a<n;a++){
  R ss=0.;
  for(int i=0;i<3;i++){
   R r=q[i]-y[a].u[i];
   for(int j=0;j<3;j++)r+=t[i][j]*(x[a].u[j]-p[j]);
   ss+=r*r;
  }
  error[a]=ss;
 }
}
struct Measure{R rigid,robust,balanced,typed,sites;};
Measure transform(const Pairs&map,const P*x,const P*y){
 R w[M],err[M];int n=map.n;
 std::copy_n(map.initial,n,w);
 Measure out={};
 for(int step=0;step<3;step++){
  distances(n,w,x,y,err);
  if(step==0)for(int i=0;i<n;i++)out.rigid+=map.initial[i]*std::exp(-err[i]/3.125);
  if(step!=2){
   for(int i=0;i<n;i++){
    R u=1./(1.+err[i]/(step==0?6.25:2.89));
    w[i]=map.initial[i]*(.025+.975*u*u);
   }
  }
 }
 R mass=0.;
 for(int i=0;i<n;i++){
  R r=std::exp(-err[i]/3.125);
  out.robust+=map.initial[i]*r;
  out.balanced+=r;
  mass+=map.focus[i];
  out.sites+=map.focus[i]*r*r;
 }
 out.typed=out.robust/map.chemical;
 out.robust/=map.mass;out.rigid/=map.mass;
 out.balanced*=2./(n+map.m);out.sites/=mass;
 return out;
}
void compare(const Graph &a,const Graph&b,const Positions&x,const Positions&y,bool donor_a,float*out) {
 Pairs map;map.score(a,b);
 double high[OUTCOMES]={};
 high[0]=2.*a.n/(a.n+b.n);
 high[2]=map.schema;high[3]=map.chemical/map.mass;
 int moved=0;
 for(int i=0;i<a.n;i++)moved+=donor_a?(i!=x.substitute[i]):(map.id[i]!=y.substitute[map.id[i]]);
 high[12]=double(moved)/a.n;
 for(int c=0;c<x.count;c++)for(int k=0;k<y.count;k++){
  R metric=0.;
  for(int i=0;i<12;i++)metric+=std::abs(x.shape[c*12+i]-y.shape[k*12+i]);
  high[1]=std::max(high[1],1./(1.+metric/12.));
  P left[M],right[M],reflected[M],sub_a[M],sub_b[M];
  for(int i=0;i<a.n;i++){
   int j=map.id[i];left[i]=x.xyz[c][i];right[i]=y.xyz[k][j];
   reflected[i]=reflect(right[i],true);
   sub_a[i]=donor_a?x.xyz[c][x.substitute[i]]:left[i];
   sub_b[i]=donor_a?right[i]:y.xyz[k][y.substitute[j]];
  }
  auto t=transform(map,left,right);
  auto u=transform(map,sub_a,sub_b);
  auto v=transform(map,left,reflected);
  if(c==0&&k==0)high[4]=t.robust;
  high[5]=std::max(high[5],t.rigid);high[6]=std::max(high[6],t.robust);
  high[7]=std::max(high[7],u.robust);high[8]=std::max(high[8],v.robust);
  high[9]=std::max(high[9],t.balanced);high[10]=std::max(high[10],t.typed);
  high[11]=std::max(high[11],t.sites);
  high[13]=std::max(high[13],u.sites);
 }
 for(int i=0;i<OUTCOMES;i++)out[i]=float(high[i]);
}
}
API int overlays(int nq,int donors,int count,int width,int threads,
 const Code *sizes,const Code *nodes,const Code*bonds,const Code*confs,
 const int16_t*coords,const float*usr,const int *queries,const int*choices,float*out){
 if(nq<=0||donors<=0||count<=0||width<=0||threads<1||threads>96)return 1;
 int status=0;
 #pragma omp parallel for schedule(dynamic,1) num_threads(threads) reduction(max:status)
 for(int i=0;i<count;i++){
  Graph a,b;Positions x,y;
  int row=queries[i]+donors;
  if(queries[i]<0||queries[i]>=nq||!a.load(row,sizes,nodes,bonds)||!x.load(row,a,confs,coords,usr)){
   status=2;continue;
  }
  for(int j=0;j<width;j++){
   size_t w=size_t(i)*width+j;int other=choices[w];float*result=out+w*OUTCOMES;
   if(other<0){std::fill_n(result,OUTCOMES,0.f);continue;}
   if(other>=donors||!b.load(other,sizes,nodes,bonds)||!y.load(other,b,confs,coords,usr)){
    status=3;break;
   }
   if(a.n<=b.n)compare(a,b,x,y,false,result);
   else compare(b,a,y,x,true,result);
  }
 }
 return status;
}
API int rotation_diagnostic(int n,const R*w,const P*x,const P*y,R*error){
 if(n<2||n>M)return 1;
 distances(n,w,x,y,error);return 0;
}
