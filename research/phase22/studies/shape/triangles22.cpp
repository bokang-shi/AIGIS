// Rotationally invariant two- and three-site histograms for free ligand conformers.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <cassert>

struct Point {
  double x[3], n[3];
  int type;
};
static inline double line(const Point& a, const Point& b) {
  double q=0;
  for(int k=0;k<3;++k){const double d=a.x[k]-b.x[k];q+=d*d;}
  return std::sqrt(q);
}
static inline int side(const Point& a, const Point& b, double d) {
  double s=0,r=0;
  for(int k=0;k<3;++k){s+=a.n[k]*(b.x[k]-a.x[k]);r+=a.n[k]*a.n[k];}
  if (r<.49) return 3;
  s/=d;
  if(a.type==2) {s=std::abs(s);return s<.33?0:(s>.73?2:1);}
  return s<-.30?0:(s>.30?2:1);
}
static inline int bin(double d,int pass) {
  return std::min(9,int(d*(pass?.531:.69)+(pass?.13:.54)));
}
static inline int tri(int a,int b,int c) {
  if (a>b) std::swap(a,b);
  if (a>c) std::swap(a,c);
  if (b>c) std::swap(b,c);
  return (a*70+b)*70+c;
}
static inline int pair(int a,int b,int w) {return std::min(a,b)*w+std::max(a,b);}
// Input indexing is [site, conformation, coordinate]. A site cannot pair with
// another class on the same atom. Directions at aromatic centres are axial.
extern "C" int64_t assemble(int n,const int32_t* ptr,const uint8_t* kind,const float* loc,
                            const uint8_t* valid,int mode,int cap,int64_t size,
                            int32_t* idx,float* weight,int32_t* out) {
  int64_t cursor=0;out[0]=0;
  std::vector<Point> node;
  std::vector<int> codes;
  for(int i=0;i<n;++i) {
    codes.clear();
    const int l=ptr[i], count=ptr[i+1]-l;
    if(l<0 || count<0 || count>600 || valid[i]>2) return -3;
    for(int p=0;p<std::min(cap,int(valid[i]));++p) {
      node.resize(count);
      for(int j=0;j<count;++j) {
        const float* z=loc+((int64_t(l+j)*2+p)*6);
        node[j].type=kind[l+j];
        if(node[j].type>6) return -4;
        for(int k=0;k<3;++k){node[j].x[k]=z[k];node[j].n[k]=z[3+k];}
      }
      for(int j=0;j<count;++j) for(int k=0;k<j;++k) {
        const auto& a=node[j];const auto& b=node[k];
        const double ab=line(a,b);
        if(ab<.50) continue;
        if(mode<2) {
          const int left=mode?4*a.type+side(a,b,ab):a.type;
          const int right=mode?4*b.type+side(b,a,ab):b.type;
          const int ix=pair(left,right,28);
          for(int h=0;h<2;++h)codes.push_back((h*784+ix)*10+bin(ab,h));
        } else {
          for(int u=0;u<k;++u) {
            const auto& c=node[u];
            const double ac=line(a,c),bc=line(b,c);
            if(std::min(ac,bc)<.50) continue;
            for(int h=0;h<2;++h) {
              int f=tri(a.type*10+bin(bc,h),b.type*10+bin(ac,h),c.type*10+bin(ab,h));
              codes.push_back(h*343000+f);
            }
          }
        }
      }
    }
    std::sort(codes.begin(),codes.end());
    for(size_t j=0;j<codes.size();) {
      size_t u=j+1;
      while(u<codes.size()&&codes[u]==codes[j]) ++u;
      if(cursor>=size) return -1;
      idx[cursor]=codes[j];
      weight[cursor]=std::sqrt(float(u-j));
      ++cursor;j=u;
    }
    if(cursor>=2147483647) return -2;
    out[i+1]=int32_t(cursor);
  }
  return cursor;
}
