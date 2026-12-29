// Exact maximum common connected weighted subtree of two contracted forests.
// Atom colour, bridge/port identities, and all inter-port distances are switched independently.
#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <vector>
#include <omp.h>

namespace {
using J=std::int16_t;
using std::vector;
struct Graph {
  const int* node;
  const int* arc;
  const J* dist;
  int n,m;
  Graph(int i,const int* start,const int* x,const int* e,const J* d):
    node(x+6*start[i*3]),arc(e+4*start[i*3+1]),dist(d+start[i*3+2]),
    n(start[i*3+3]-start[i*3]),m(start[i*3+4]-start[i*3+1]){}
  int weight(int i)const{return node[i*6];}
  int token(int i,bool typed)const{return node[i*6+1+typed];}
  int first(int i)const{return node[i*6+3];}
  int count(int i)const{return node[i*6+4];}
  int step(int incoming,int e)const{
    int i=origin(incoming),f=first(i);
    return dist[node[i*6+5]+(incoming-f)*count(i)+(e-f)];
  }
  int dest(int e)const{return arc[e*4];}
  int flip(int e)const{return arc[e*4+1];}
  int origin(int e)const{return dest(flip(e));}
  int bond(int e)const{return arc[e*4+2];}
  int port(int e)const{return arc[e*4+3];}
};
struct Link {int i,j,gain;};
struct Choice {
  vector<Link> possible;
  int high=0;
};
struct Assignment {
  const Graph& a;
  const Graph& b;
  bool anchored;
  vector<Choice> rows;
  vector<Link> current;
  vector<int> peak;
  int best=0;
  // Exact search for weighted partial injective assignments with an optional
  // distance condition for every pair of selected ports. The row-maximum
  // relaxation ignores conflicts, hence is an admissible upper bound.
  void expand(int r,int value){
    if(value>best)best=value;
    if(r>=int(rows.size())||value+peak[r]<=best)return;
    for(const Link& u:rows[r].possible){
      if(value+u.gain+peak[r+1]<=best)break;
      bool ok=true;
      for(const Link& v:current) {
        if(u.j==v.j || (anchored && a.step(u.i,v.i)!=b.step(u.j,v.j))){ok=false;break;}
      }
      if(ok){
        current.push_back(u);
        expand(r+1,value+u.gain);
        current.pop_back();
      }
    }
    expand(r+1,value);
  }
  int max_score(){
    std::sort(rows.begin(),rows.end(),[](const Choice& u,const Choice& v){
      if(u.possible.size()!=v.possible.size())return u.possible.size()<v.possible.size();
      return u.high>v.high;
    });
    peak.resize(rows.size()+1);
    for(int i=int(rows.size())-1;i>=0;--i){
      peak[i]=peak[i+1]+rows[i].high;
      std::sort(rows[i].possible.begin(),rows[i].possible.end(),
          [](const Link& u,const Link& v){return u.gain>v.gain;});
    }
    expand(0,0);return best;
  }
};
template<bool TYPED,bool GEOMETRY>
struct Align {
  const Graph& a;
  const Graph& b;
  vector<int>& cache;
  bool bridge(int u,int v)const{
    if(TYPED&&(a.bond(u)!=b.bond(v)||a.port(u)!=b.port(v)||a.port(a.flip(u))!=b.port(b.flip(v))))return false;
    return a.token(a.dest(u),TYPED)==b.token(b.dest(v),TYPED);
  }
  int half(int incoming,int partner){
    int& val=cache[incoming*b.m+partner];
    if(val>=0)return val;
    const int i=a.origin(incoming),j=b.origin(partner);
    const int n=a.count(i),m=b.count(j),p=a.first(i),q=b.first(j);
    val=a.weight(i);
    if(n<=1||m<=1)return val;
    if(n==2||m==2){
      int best=0;
      for(int u=p;u<p+n;++u)if(u!=incoming)
      for(int v=q;v<q+m;++v)if(v!=partner){
        if(!bridge(u,v)||(GEOMETRY&&a.step(incoming,u)!=b.step(partner,v)))continue;
        best=std::max(best,half(a.flip(u),b.flip(v)));
      }
      return val+=best;
    }
    // Smaller branching side indexes the rows of this local subproblem.
    const bool swap=n>m;
    Assignment match{swap?b:a,swap?a:b,GEOMETRY};
    const int p0=swap?q:p,p1=swap?p:q;
    for(int x=p0;x<p0+std::min(n,m);++x)if(x!=(swap?partner:incoming)){
      Choice choice;
      for(int y=p1;y<p1+std::max(n,m);++y)if(y!=(swap?incoming:partner)){
        int u=swap?y:x,v=swap?x:y;
        if(!bridge(u,v)||(GEOMETRY&&a.step(incoming,u)!=b.step(partner,v)))continue;
        int value=half(a.flip(u),b.flip(v));
        choice.possible.push_back({x,y,value});choice.high=std::max(choice.high,value);
      }
      if(choice.high>0)match.rows.emplace_back(std::move(choice));
    }
    if(match.rows.empty())return val;
    if(match.rows.size()==1)return val+=match.rows[0].high;
    return val+=match.max_score();
  }
  int run(int singleton,int bound){
    int best=singleton;
    if(best==bound||a.m==0||b.m==0)return best;
    cache.assign(size_t(a.m)*b.m,-1);
    for(int u=0;u<a.m;++u)if(u<a.flip(u)){
      const int ai=a.origin(u);
      for(int v=0;v<b.m;++v) {
        if(!bridge(u,v)||a.token(ai,TYPED)!=b.token(b.origin(v),TYPED))continue;
        // Every connected overlap larger than one contracted node has at
        // least one bridge. Anchoring it in both orientations is exhaustive.
        int score=half(u,v)+half(a.flip(u),b.flip(v));
        best=std::max(best,score);
        if(best==bound)return best;
      }
    }
    return best;
  }
};
int bag(const Graph& a,const Graph& b,bool typed,vector<int>& used,int& singleton){
  used.assign(b.n,0);
  int total=0;singleton=0;
  for(int i=0;i<a.n;++i)
    for(int j=0;j<b.n;++j)if(!used[j]&&a.token(i,typed)==b.token(j,typed)){
      total+=a.weight(i);singleton=std::max(singleton,a.weight(i));
      used[j]=1;break;
    }
  return total;
}
}
extern "C" int tree_match(int n,int np,int threads,
   const int* start,const int* x,const int* e,const J* d,const int* pairs,J* out){
  if(threads<1||n<1||np<1)return 1;
  for(int i=0;i<np*2;++i)if(pairs[i]<0||pairs[i]>=n)return 2;
  for(int i=0;i<n;++i){
    Graph g(i,start,x,e,d);
    if(g.n<0||g.n>=32768||g.m<0||g.m>2*g.n)return 3;
    int edgecount=0,distcount=0;
    for(int j=0;j<g.n;++j){
      if(g.first(j)!=edgecount||g.node[j*6+5]!=distcount||g.weight(j)<=0||g.count(j)<0)return 4;
      edgecount+=g.count(j);distcount+=g.count(j)*g.count(j);
    }
    if(edgecount!=g.m||distcount!=start[i*3+5]-start[i*3+2])return 5;
    for(int j=0;j<g.n;++j)for(int r=g.first(j);r<g.first(j)+g.count(j);++r){
      if(g.dest(r)<0||g.dest(r)>=g.n||g.dest(r)==j||g.flip(r)<0||g.flip(r)>=g.m)return 6;
      if(g.flip(g.flip(r))!=r||g.origin(r)!=j)return 7;
    }
  }
  #pragma omp parallel num_threads(threads)
  {
    vector<int> cache,used;
    #pragma omp for schedule(dynamic,32)
    for(int k=0;k<np;++k){
      Graph a(pairs[k*2],start,x,e,d),b(pairs[k*2+1],start,x,e,d);
      int neutral=0,typed=0;
      J* answer=out+6*k;
      answer[0]=bag(a,b,false,used,neutral);answer[1]=bag(a,b,true,used,typed);
      answer[2]=Align<false,false>{a,b,cache}.run(neutral,answer[0]);
      answer[3]=Align<true,false>{a,b,cache}.run(typed,std::min(answer[1],answer[2]));
      answer[4]=Align<false,true>{a,b,cache}.run(neutral,answer[2]);
      answer[5]=Align<true,true>{a,b,cache}.run(typed,std::min(answer[3],answer[4]));
    }
  }
  return 0;
}
