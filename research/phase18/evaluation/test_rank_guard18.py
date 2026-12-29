"""Parity, eligibility, stability and immutable transfer checks for four vetoes."""
from rank_guard_sample18 import *
from rank_guard18 import guard

DIR=DEST/'guard'
EQUIV={'guard_fixed':'held_pure','guard_balanced':'safe_pure','guard_fixed_active':'held_responsive','guard_active':'safe_responsive'}
def api(d,prior='p',keep=slice(None)):
 x=[d[prior][keep],d['known'],*(d[k][keep]for k in ('combined','sharp','ids','v','union','scores'))]
 return guard(*x)
def check_panel(n,m):
 s,d,proof=data(n,m)
 expected=candidates(s,d)
 got=api(d)
 assert set(got)==set(EQUIV)
 for key,val in got.items():
  sm.same(val,expected[EQUIV[key]])
  sm.same(s.direct[val].sum(1),s.direct[d['p']].sum(1))
  sm.same(val[~s.direct[val]],d['p'][~s.direct[d['p']]])
  if 'fixed'in key:
   sm.same(s.direct[val],s.direct[d['p']])
   sm.same(val[:,0],d['p'][:,0])
 omitted=api(d,'omit')
 for cut in (np.array([0,s.n-1,s.n//2,0,7]),np.array([s.n//2])):
  for k,v in api(d,keep=cut).items():sm.same(v,got[k][cut])
 for i in (0,1,4,7):
  args0=[d['p'][:3].copy(),d['known'].copy(),*(d[k][:3].copy()for k in ('combined','sharp','ids','v','union','scores'))]
  if i==1:args0[i]=~args0[i]
  elif i==0:args0[i][:,0]=args0[i][:,1]
  elif i==4:args0[i]=args0[i][:,:12]
  else:args0[i][0,0,0,0]=np.nan
  try:guard(*args0)
  except ValueError:pass
  else:raise RuntimeError('Expected bad input rejection')
 orders={**got,**{'omit_'+k:v for k,v in omitted.items()}}
 path=DIR/f'{n}.npz'
 sm.save(path,**orders,query_origin=s.back,axis_sha256=FULL,source_sha=s.source)
 rows=[]
 for k,v in dict(teacher=d['p'],breadth=d['base'],**orders).items():
  result=metrics(s,k,v,{PRIMARY(n):s.scopes[PRIMARY(n)]},'guard')[0]
  x=observations(s) if n in HELD else None
  if x:
   dual=quantities(s,x,v)['both']
   result['same_study_both']=count(level(s.n,x.q[x.dual],dual[x.dual])>0)
   result['same_study_queries']=count(x.both)
  else:result.update(same_study_both='',same_study_queries='')
  rows.append(result)
 record=dict(panel=n,proof=proof,source=s.source,queries=s.n,orders=sha(path),
           hashes={k:sm.stamp(v.astype('i4'))for k,v in orders.items()})
 stamp(n,s.n,[(r['policy'],round(r['map_all'],6),r['A10'],r['W10']) for r in rows[2:6]])
 return rows,record
if __name__=='__main__':
 DIR.mkdir(parents=True,exist_ok=True)
 m=signature();rows=[];source=[]
 for name in NAMES:
  a,b=check_panel(name,m);rows+=a;source.append(b);gc.collect()
 tsv(H/'guard_scores.tsv',rows)
 logjson(H/'guard_parity.json',dict(axis=FULL,guard=GATE_SHA,panels=source,scores=sha(H/'guard_scores.tsv'),
     references={k:sha(H/k)for k in ('rank_guard18.py','rank_guard_probe18.py','rank_guard_sample18.py',
           'test_rank_guard18.py','rank_conflict_data18.py','role_sources.json')}))
