"""Conditional paired audit of candidate-level sign vetoes."""
from test_rank_guard18 import *
from rank_weighted_eval18 import discrimination,hit_uncertainty
from coactive18 import cluster
import time

def ledger(s,d,inputs,card):
 rec=next(a for a in card['panels']if a['panel']==s.name)
 assert rec['source']==s.source and rec['proof']==inputs
 f=DIR/f'{s.name}.npz'
 assert sha(f)==rec['orders']
 o=load(f)
 sm.same(o.pop('query_origin'),s.back)
 assert str(o.pop('source_sha'))==s.source and str(o.pop('axis_sha256'))==FULL
 assert rec['hashes']=={k:sm.stamp(v.astype('i4'))for k,v in o.items()}
 return dict(breadth=d['base'],teacher=d['p'],omission=d['omit'],**o)

def attribution_by_target(s,scope,mask,orders,tests):
 names=assets()[1]['acc']
 using={k:sc._pair_rank(v,s.q,s.t)>0 for k,v in orders.items()}
 res=[]
 for title,base in tests:
  diff=using[title].astype('i4')-using[base].astype('i4')
  for role,valid in [('supported',s.direct[s.t]),('transfer',~s.direct[s.t])]:
   eligible=valid&mask
   if not eligible.any():continue
   for active in (0,1):
    take=eligible&(s.y==active)
    if not take.any():continue
    t=s.t[take]
    gain=level(AXIS,t,diff[take]);cnt=level(AXIS,t)
    effect=gain[cnt>0]/cnt[cnt>0]
    idx=np.argsort(-np.abs(gain),kind='stable')
    res.append(dict(panel=s.name,scope=scope,role=role,active=active,method=title,reference=base,
      pairs=count(take),positive=count(diff[take]>0),negative=count(diff[take]<0),delta=int(gain.sum()),
      targets=len(effect),mean_change=effect.mean(),up=count(effect>0),down=count(effect<0),
      top=str(names[idx[0]])if gain[idx[0]]else'',first=int(gain[idx[0]]),after=int(gain.sum()-gain[idx[0]]),
      top2=str(names[idx[1]])if gain[idx[1]]else'',second=int(gain[idx[1]]),after2=int(gain.sum()-gain[idx[:2]].sum())))
 return res

def strict_dual(s,o,x,measures,tests):
 rows=[]
 for key,mask in exposures.held_opposite(s)[1].items():
  if key not in ('both_banks_unseen','cross_component_clean','cross_component_unseen'):continue
  absent=(s.y==1)&~s.direct[s.t]&~mask
  permitted=(level(s.n,s.q[absent])==0)&x.both
  j=x.dual&permitted[x.q]
  per_query={k:(level(s.n,x.q[j],v['both'][j])[permitted]>0).astype('f8') for k,v in measures.items()}
  for method,ref in tests:
   a=per_query[method];b=per_query[ref];grp=s.component[permitted]
   delta,lo,hi=cluster(a-b,grp,np.ones(len(a)))
   docs=inverse(x.study[j]);w=1./np.bincount(docs)[docs]
   change,l,h=cluster(measures[method]['both'][j]-measures[ref]['both'][j],x.component[j],w)
   rows.append(dict(panel=s.name,scope=key,method=method,reference=ref,queries=int(permitted.sum()),
       components=len(np.unique(grp)),papers=len(np.unique(docs)),result=int(a.sum()),base=int(b.sum()),gains=int((a>b).sum()),
       losses=int((a<b).sum()),delta=delta,lo=lo,hi=hi,study_change=change,study_lo=l,study_hi=h))
 return rows

def analyze(name,m,card,files):
 s,d,inputs=data(name,m)
 orders=ledger(s,d,inputs,card)
 del d
 tests=[(k,r)for k in EQUIV for r in ('breadth','teacher','omit_'+k)]
 tests.extend([('guard_balanced','guard_fixed'),('guard_active','guard_fixed_active'),('guard_active','guard_balanced')])
 scopes={PRIMARY(name):s.scopes[PRIMARY(name)]}
 if name in HELD:
  scopes.update(dual_study=dual_active(s),cross_component_clean=exposures.held_opposite(s)[1]['cross_component_clean'])
  x=observations(s)
  measures={k:quantities(s,x,v)for k,v in orders.items()}
  indices=[(k,r)for k in ('guard_fixed','guard_active')for r in ('breadth','teacher','omit_'+k)]
  files['strict']+=strict_dual(s,orders,x,measures,indices)
  for a,b in indices:
   files['dual']+=contrast(s,x,measures[a],measures[b],a,b)
  del measures,x
 for tag,valid in scopes.items():
  files['map']+=compare(s,tag,valid,orders,tests)
  files['hits']+=hit_uncertainty(s,tag,valid,orders,tests)
  files['targets']+=attribution_by_target(s,tag,valid,orders,tests)
  if tag==PRIMARY(name):
   files['sign']+=discrimination(s,tag,valid,orders,tests)[0]
   if name in HELD:
    files['sign']+=discrimination(s,'supported',valid&s.direct[s.t],orders,tests)[0]
  stamp(name,tag,len(tests))

if __name__=='__main__':
 m=signature()
 card=sm.load(H/'guard_parity.json')
 assert all(sha(H/k)==v for k,v in card['references'].items())
 files={k:[]for k in ('map','hits','targets','dual','strict','sign')}
 for name in NAMES:analyze(name,m,card,files);gc.collect()
 hashes={}
 for k,rows in files.items():
  f=H/f'guard_{k}.tsv';tsv(f,rows);hashes[k]=sha(f)
 logjson(H/'guard_sources.json',dict(axis=FULL,guard=GATE_SHA,parity=sha(H/'guard_parity.json'),
    code={k:sha(H/k)for k in ('rank_guard_ci18.py','rank_weighted_eval18.py','rank_contrasts18.py','coactive18.py')},
    tables=hashes))
