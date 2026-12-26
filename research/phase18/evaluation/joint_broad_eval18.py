"""Outcome-side checks, deliberately separate from the library graph and calls."""
from joint_broad_loader18 import *
from alignment_gate18 import attach,materials as incoming
from score18 import _query_metrics,_pair_rank
import pandas as pd
def cohorts(a):
 out={}
 for i,k in enumerate(PANELS):
  d=attach(incoming(k));s=d.s
  ix=np.flatnonzero(a.sources==i)
  theory=np.unique(s.q[d.scopes['identity']])
  np.testing.assert_array_equal(theory,a.origin[ix])
  mapping=np.full(len(a.sources),-1,'i4');mapping[ix]=a.origin[ix]
  control=np.full(s.n,-1,'i4');control[theory]=ix
  mask=d.scopes['identity']
  assert (control[s.q[mask]]>=0).all()
  q=control[s.q].clip(min=0)
  scopes={label:mask&region for label,region in d.scopes.items()}
  scopes['chronology']=mask&a.novel[q]
  scopes['new_scaffold']=mask&a.strict[q]
  if i==0:
   scopes['chronology_excluded']=scopes['chronology']&scopes['no_leader']
   scopes['strict_excluded']=scopes['new_scaffold']&scopes['no_leader']
  out[k]=SimpleNamespace(s=s,index=ix,mapping=mapping,reverse=control,scope=scopes,name=k,proof=d.proof)
  del d;gc.collect()
 return out

def fast(s,scope,index,choices):
 rows=[]
 selected=np.full(len(s.mapping),-1,'i4');selected[index]=np.arange(len(index))
 panel=s.s
 q=selected[s.reverse[panel.q].clip(min=0)]
 g=s.scope[scope]&(q>=0)
 if not g.any():return rows
 qt=q[g];t=panel.t[g];y=panel.y[g]
 for k,r in choices.items():
  pos=_pair_rank(r,qt,t)
  m=_query_metrics(len(index),qt,y,pos)
  hit=(pos>0)&(y==1)
  active=m['active']>0
  rows.append(dict(panel=s.name,scope=scope,method=k,positive=int(active.sum()),active=int((y==1).sum()),
     weak=int((y==0).sum()),A=int(hit.sum()),W=int(((pos>0)&(y==0)).sum()),targets=len(np.unique(t[hit])),
     map10=float(m['map10_all'][active].mean()),first=float(m['hit1'][active].mean()),recall=float(m['recall10'][active].mean())))
 return rows
def trial():
 a=materials();both0=cohorts(a)
 with np.load(DEST/'pilot.npz',allow_pickle=False)as v:
  ix=v['index'];f={k:v[k]for k in v.files if '__'in k}
 for name,s in both0.items():
  scopes=('identity','no_leader')if name=='offaxis'else ('identity',)
  for scope in scopes:
   allrows=[]
   for base in BASES:
    picks={'original':a.fields[base][ix],**{k.split('__')[1]:x for k,x in f.items()if k.startswith(base+'__')}}
    rows=pd.DataFrame(fast(s,scope,ix,picks)).set_index('method')
    if base==BASES[0]:blocks=rows[['A','W','targets']].copy()
    blocks[base]=rows.map10
   print(name,scope,blocks.round(6).to_string(),flush=True)
if __name__=='__main__':trial()
