"""Same-query and equal-study contrasts, with linked-component uncertainty."""
import rank_results18 as rt
from mix_results18 import *
from coactive18 import observations,quantities,contrast
import pandas as pd

NBOOT=2400
SEED0=317011
def paired_bounds(codes,weight,values):
 # Inputs are real-valued contributions with one common denominator.
 # Cluster weights therefore preserve the paired ratio, including ties.
 g=inverse(codes)
 ss=np.column_stack((values,weight))
 aggregate=np.column_stack([np.bincount(g,weights=x)for x in ss.T])
 n=len(aggregate)
 rng=np.random.default_rng(SEED0)
 out=[]
 for j in range(0,NBOOT,192):
  z=rng.standard_exponential((min(192,NBOOT-j),n))@aggregate
  out.append(z[:,:-1]/z[:,-1:])
 lo,hi=np.quantile(np.concatenate(out),[.025,.975],axis=0)
 return lo,hi,n

def attribution(q,y,r,n):
 a=np.flatnonzero((y==1)&(r>0))
 m=np.zeros((n,10),'i1')
 m[q[a],r[a]-1]=1
 hit=m.cumsum(1)
 count=np.bincount(q[y==1],minlength=n)
 out=np.zeros(len(y),'f8')
 out[a]=hit[q[a],r[a]-1]/r[a]/count[q[a]]
 return out

def compare(s,key,eligible,orders,tests):
 p=s.q[eligible];t=s.t[eligible];y=s.y[eligible]
 title=s.name
 cl=clusters(s,eligible)
 n=s.n
 a=y==1;w=~a
 valid=np.bincount(p[a],minlength=n)>0
 assert valid.any() and a.any()and w.any()
 den=int(valid.sum())
 docs=eligible[s.report_pair]
 rp=s.report_pair[docs];source=s.study[docs]
 _,uniq=np.unique(sc._groups(rp,source),return_index=True)
 ii=rp[uniq];paper=source[uniq]
 unit=sc._groups(s.q[ii],paper);_,u=np.unique(unit,return_index=True)
 group=paper[u];query=s.q[ii][u]
 report_positive=level(len(u),unit[s.y[ii]==1])>0
 dd=group[report_positive]
 source_group=inverse(dd);npub=int(source_group.max())+1
 doc_weight=1./np.bincount(source_group)[source_group]
 assert np.isclose(doc_weight.sum(),npub)
 component=cl[query][report_positive]
 assert len(np.unique(np.column_stack([component,source_group]),axis=0))==npub
 scores={};proteins={};pair_stats={};studies={}
 for k,v in orders.items():
  r=sc._pair_rank(v,s.q,s.t)
  x=r[eligible]
  z=sc._query_metrics(n,p,y,x)
  ap=z['map10_all'][valid]
  val=attribution(p,y,x,n)
  np.testing.assert_allclose(level(n,p,val)[valid],ap,rtol=1.e-6,atol=1.e-7)
  doc=sc._query_metrics(len(u),unit,s.y[ii],r[ii])['map10_all'][report_positive]
  assert np.isfinite(doc).all()
  scores[k]=ap
  studies[k]=doc
  proteins[k]=np.bincount(t,weights=val,minlength=AXIS)
  pair_stats[k]=x>0
 def col(data):return np.column_stack([data[a]-data[b]for a,b in tests])
 diff=col(scores)
 paper_diff=col(studies)*doc_weight[:,None]
 lo,hi,num=paired_bounds(cl[valid],np.ones(den),diff)
 qlo,qhi,ng=paired_bounds(component,doc_weight,paper_diff)
 _,axis,_,_=assets()
 rows=[]
 for j,(name,base)in enumerate(tests):
  v=diff[:,j]
  x=pair_stats[name];b=pair_stats[base]
  influence=proteins[name]-proteins[base]
  worst=int(np.argmax(abs(influence)))
  removed=level(n,p[(t==worst)&a])>0
  rest=v[~removed[valid]]
  material=level(npub,source_group,paper_diff[:,j]);paper_top=int(np.argmax(abs(material)))
  o=orders[name]
  base_v=orders[base]
  rows.append(dict(panel=title,scope=key,policy=name,reference=base,positive=den,components=num,
      active=count(a),weak=count(w),hitA=count(a&x),hitW=count(w&x),dA=count(a&x)-count(a&b),dW=count(w&x)-count(w&b),
      gainA=count(a&x&~b),lossA=count(a&b&~x),gainW=count(w&x&~b),lossW=count(w&b&~x),
      A_transfer=count(a&x&~s.direct[t]),A_direct=count(a&x&s.direct[t]),
      map10=scores[name].mean(),baseline=scores[base].mean(),delta=float(v.mean()),lo=lo[j],hi=hi[j],
      queries_up=count(v>1.e-11),queries_down=count(v< -1.e-11),changed_queries=count((o[valid]!=base_v[valid]).any(1)),
      studies=npub,study_queries=len(component),study_components=ng,
      study_map=studies[name]@doc_weight/npub,study_reference=studies[base]@doc_weight/npub,
      study_change=material.mean(),study_lo=qlo[j],study_hi=qhi[j],
      studies_up=count(material>1.e-11),studies_down=count(material< -1.e-11),
      study_critical=str(np.unique(dd)[paper_top]),study_critical_delta=material[paper_top],
      study_without_critical=(material.sum()-material[paper_top])/max(1,npub-1),
      largest_target=str(axis['acc'][worst])if influence[worst]else'',target_contribution=influence[worst]/den,
      without_target_queries=len(rest),without_target_change=float(rest.mean())if len(rest)else''))
 return rows

def load_group(s,m,ids,b,arm,runs):
 baseline=rt.METHODS[arm];name=s.name
 chosen=runs[arm*6:arm*6+5]if name in HELD else[runs[arm*6+5]]
 top=rt.reconstruct(s,m,ids,b,chosen)
 root=DEST/f'routed_{baseline}'
 f=root/(name+'.npz')
 info=sm.load(f.with_suffix('.json'))
 assert info['predictions']==sha(f) and info['scores']==sha(f.with_suffix('.tsv'))
 assert info['policy']==sha(H/'rank_role18.py')and info['code']==sha(H/'rank_role_results18.py')
 assert info['guard']==GATE_SHA and info['axis']==FULL and info['sources']['source']==s.source
 assert info['sources']['teacher']==[x[2]['receipt']for x in chosen]
 keys=['priority','preserve','confidence']
 if name in (SUP,'offaxis'):keys+=['distinct_preserve','overlay_preserve']
 x=load(f,*keys,'query_origin','source_sha','axis_sha256')
 sm.same(x.pop('query_origin'),s.back)
 assert str(x.pop('source_sha'))==s.source and str(x.pop('axis_sha256'))==FULL
 for k in ('coupled','consistent'):x[k]=top[rt.rr.POLICIES.index(k)]
 return x,dict(panel=name,method=baseline,receipt=sha(f.with_suffix('.json')),orders=sha(f))

def audit(name,m,runs):
 s,ids,b=validated_roster(m,name)
 linked,p=load_group(s,m,ids,b,0,runs)
 omitted,q=load_group(s,m,ids,b,1,runs)
 orders={'breadth':b,**linked,**{'omit_'+k:v for k,v in omitted.items()}}
 keys=('coupled','priority','preserve','confidence','consistent')
 tests=[(k,r)for k in keys for r in ('breadth','omit_'+k)]
 sub={PRIMARY(name):s.scopes[PRIMARY(name)]}
 truth=[];study=[]
 if name in HELD:
  clean=exposures.held_opposite(s)[1]
  sub.update(held_only=s.scopes['held_only'],direct_only=s.scopes['direct_only'],dual_study=dual_active(s),
      both_banks_unseen=clean['both_banks_unseen'],cross_component_unseen=clean['cross_component_unseen'],
      cross_component_clean=clean['cross_component_clean'])
  x=observations(s)
  for key in ('coupled','priority','preserve'):
   t=quantities(s,x,orders[key])
   for base in ('breadth','omit_'+key):
    study+=contrast(s,x,t,quantities(s,x,orders[base]),key,base)
 if name in (SUP,'offaxis'):
  f=PUB/f'results/atlas/policy/{name}.npz';journal('atlas_decision_'+name,f)
  orders['distinct']=load(f,'distinct')['distinct']
  for label in ('distinct_preserve','overlay_preserve'):
   tests.extend([(label,k)for k in ('breadth','distinct','omit_'+label)])
  if name=='offaxis':
   sub.update(exclude_grant=s.scopes['exclude_grant'],absent_and_novel=exposures.chronology(s)['absent_and_novel'])
  else:sub.update(exact=s.scopes['exact'],novel=s.scopes['novel'])
 for key,labels in sub.items():
  truth+=compare(s,key,labels,orders,tests)
  stamp(name,key,len(tests))
 return truth,study,[p,q]
def main():
 m=signature()
 runs=[rt.checked(rt.RANK_ROOT,i,m)for i in range(1,19)]
 rt.matching({i+1:v for i,v in enumerate(runs)})
 records=[];study=[];files=[]
 for n in NAMES:
  rows,paired,src=audit(n,m,runs);records+=rows;study+=paired;files+=src
  gc.collect()
 paths={}
 for k,x in [('scores',records),('studies',study),('runs',[r[2]for r in runs]),('inputs',files)]:
  f=H/f'role_{k}.tsv';tsv(f,x);paths[k]=sha(f)
 route=DEST/'teacher01_07_13_scores.tsv';dest=H/'role_all_teachers.tsv'
 write(dest,route.read_text('utf8'))
 paths['all_teachers']=sha(dest)
 logjson(H/'role_sources.json',dict(axis=FULL,guard=GATE_SHA,manifest=sm.CERT,projection=pp.PROJECTION,draws=NBOOT,
    worker=sha(H/'rank_worker18.py'),scorer=sha(Path(__file__)),code=sha(H/'rank_role18.py'),results=paths))
if __name__=='__main__':main()

