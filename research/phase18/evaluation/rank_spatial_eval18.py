"""Strict structural intersection. Only the two eligible 2024-25 development panels."""
from rank_spatial_input18 import *
import rank_structural18 as policy
import inspect

def predict(x,call=policy.comparisons,control=None,order=None):
 keys=tuple(inspect.signature(policy.facts).parameters)
 def run(q):
  y={k:(x[k]if k=='known'else x[k][q])for k in keys}
  if 'tagged' in inspect.signature(call).parameters:y['tagged']=x['tagged']
  if 'frequency' in inspect.signature(call).parameters:y['frequency']=x['frequency']
  if control is not None:
   y['site']=x[control][q]
   y['site_all']=x[control+'_all'][q]
  if order is not None:y['p']=order[q]
  return dict(call(**y))
 n=len(x['p']);out={}
 for i in range(0,n,1536):
  q=slice(i,i+1536)
  block=run(q)
  if not out:out={k:np.empty((n,10),'i4')for k in block}
  if set(block)!=set(out):raise ValueError('Missing policy')
  for k,v in block.items():
   if v.ndim!=2 or v.shape[1]!=10 or v.max()>=AXIS or v.min()<0:raise ValueError(k)
   if not (np.diff(np.sort(v,axis=1),axis=1)>0).all():raise ValueError(k)
   out[k][q]=v
 q=np.array([0,n//2,n-1,17,17])
 for k,v in run(q).items():sm.same(v,out[k][q])
 return out

def score(s,ix,x,ctrl,scopes,expected,methods):
 result=[];contributors=[]
 _,axis,_,_=assets()
 for tag,r in {**ctrl,**methods}.items():
  fullset=full(s,ix,r)
  rank=sc._pair_rank(fullset,s.q,s.t)
  use=~s.direct[r]
  for scope,mask in scopes.items():
   q=s.q[mask];t=s.t[mask];y=s.y[mask]
   a=y==1;w=~a
   z=rank[mask]
   v=sc._query_metrics(s.n,q,y,z)
   selector=v['active']>0
   hit=z>0
   n=count(selector)
   ap=float(v['map10_all'][selector].mean())
   raw=attribution(q,y,z,s.n)
   h=np.bincount(t[a&hit],minlength=AXIS)
   rows=level(AXIS,t[a]);weak=level(AXIS,t[w]);hw=level(AXIS,t[w&hit])
   contribution=level(AXIS,t,raw)/n
   assert abs(ap-contribution.sum())<1.e-6
   aa=rows>0
   if tag in ctrl and tag!='rank_priority':
    original=expected[(expected.method==tag)&(expected.scope==scope)].iloc[0]
    assert abs(ap-original.map10)<1.e-7 and original.active10==h.sum() and original.weak10==hw.sum()
   result.append(dict(panel=s.name,scope=scope,method=tag,queries=n,eligible=len(ix),positive=int(a.sum()),weak=int(w.sum()),
       A10=int(h.sum()),W10=int(hw.sum()),map10=ap,hit1=count(a&(z==1))/n,
       recall10=float((level(s.n,q[a&hit])[selector]/level(s.n,q[a])[selector]).mean()),
       macro=float((h[aa]/rows[aa]).mean()),targets=count(h),weak_targets=count(hw),
       known_first=count(~use[:,0]),transfer_slots=int(use.sum()),largest=int(h.max())))
   if s.name!='offaxis':continue
   first_hit=level(AXIS,t[a&(z==1)])
   for k in np.flatnonzero((h|hw)>0):
    contributors.append(dict(panel=s.name,scope=scope,method=tag,accession=str(axis['acc'][k]),active=int(rows[k]),
        weak=int(weak[k]),A10=int(h[k]),W10=int(hw[k]),first=int(first_hit[k]),map_contribution=contribution[k]))
 return result,contributors

def explore(call=policy.comparisons,stem='initial'):
 STORE.mkdir(parents=True,exist_ok=True)
 m=signature();rows=[];details=[]
 for n in ELIGIBLE:
  s,ix,x,ctrl,scope,proof,expected=challenge(n,m)
  if 'frequency' in inspect.signature(call).parameters:
   from rank_frequency_data18 import history
   x['frequency'],proof['origin']=history(x)
  methods=predict(x,call)
  result,contrib=score(s,ix,x,ctrl,scope,expected,methods)
  rows+=result;details+=contrib
  for r in result:
   if r['scope']=='identity'and r['method']in methods:
    stamp(n,r['method'],round(r['map10'],6),r['A10'],r['W10'],round(r['hit1'],5),round(r['macro'],5))
  del s,ix,x,ctrl,scope,methods;gc.collect()
 tsv(STORE/f'{stem}.tsv',rows)
 tsv(STORE/f'{stem}_target.tsv',details)
if __name__=='__main__':explore()
