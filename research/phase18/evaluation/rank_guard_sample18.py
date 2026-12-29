"""Development scoring of direct veto controls against signed prediction lists."""
from rank_conflict_data18 import *
import rank_guard_probe18 as test

def args(d,q):return(*(d[k][q] for k in ('p','combined','sharp','ids','v','union','scores')),d['known'])
def candidates(s,d,algo=test.evaluate):
 result={}
 for start in range(0,s.n,768):
  sl=slice(start,start+768)
  preds=algo(*args(d,sl))
  if not result:result={k:np.empty((s.n,10),'i4')for k in preds}
  assert result.keys()==preds.keys()
  for k,z in preds.items():result[k][sl]=z
 q=np.array([s.n-1,0,s.n//2,0,3])
 for k,z in algo(*args(d,q)).items():sm.same(result[k][q],z)
 return result

def quick():
 rows=[];m=signature()
 for name in ('prot0','family1','supported_late','offaxis','offaxis_natural','offaxis_c34_clean'):
  s,d,proof=data(name,m)
  v=candidates(s,d)
  if name in HELD:x=observations(s)
  results=[]
  for k,z in dict(teacher=d['p'],breadth=d['base'],**v).items():
   record=metrics(s,k,z,{PRIMARY(name):s.scopes[PRIMARY(name)]},'guard')[0]
   if name in HELD:
    hit=quantities(s,x,z)['both']
    record['strict_both']=int(np.sum(level(s.n,x.q[x.dual],hit[x.dual])>0))
   else:record['strict_both']=0
   results.append(record)
  rows+=results
  stamp(name)
  if name in ('prot0','family1','supported_late','offaxis'):
   print(pd.DataFrame(results).tail(16)[['policy','map_all','A10','W10','D_A10','T_A10','hit1','strict_both']].round(6).to_string(index=False))
  del s,d,v;gc.collect()
 tsv(DEST/'guard_probe.tsv',rows)
if __name__=='__main__':quick()
