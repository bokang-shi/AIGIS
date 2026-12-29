"""Ordering-only spatial correction followed by fixed memory admission.

Use ordered(candidate, smiles) where candidate is the experimental
position_live18.OriginalCandidate instance. It uses only that instance's
existing query-local outputs and frozen memory heads. It does not change
the legacy predictor, the review or previously reported operating points.
"""
from bench import *
from types import SimpleNamespace
def extend(stage,record):
 if not {'consensus','ordering','enter','balanced','screen'}.issubset(record.orders):
  raise ValueError('request the ordering control with the same scored molecules')
 leader=record.orders['ordering'];eligible=stage.engine.eligible
 validate(leader,eligible)
 out=stage.engine.memory.apply(record.memory,leader)
 if set(out)!={'enter','balanced','screen'}:raise ValueError('memory configuration')
 for k,v in out.items():
  validate(v,eligible)
  np.testing.assert_array_equal(v[:,:5],leader[:,:5])
 return out
def ordered(stage,smiles,*,progress=None):
 result=stage.predict(smiles,include_control=True,progress=progress)
 return SimpleNamespace(orders=extend(stage,result),previous=result)
def reference():
 from rank_replay18 import memory,exchange,MEMORY,fingerprint,STAMP,PIN,FROZEN
 from series_paths18 import compressed
 f=OUT/'spatial/portable_decisions.npz'
 assert sha(f)=='5946058b6ec193a89040b39fa37f39f6ac899704dea95d1584520c9cdfd82b25'and sha(STAMP)==PIN
 note=json.loads(STAMP.read_text());signed=[(k,v)for k,v in note['incoming'].items()if k.startswith('memory/')]
 assert len(signed)==8 and all(sha(FROZEN/k)==v for k,v in signed)
 a=bank();ids,src,scores=memory(a)
 orders={}
 arms=('graph','combined','null')
 names=[arm+'__'+tag for arm in arms for tag in ('ordering','consensus','enter','balanced','screen')]
 raw=read(f,*names)
 for arm in arms:
  for policy,rule in MEMORY.items():
   tag=arm+'__'+policy
   before=raw[arm+'__consensus'];origin=raw[arm+'__ordering']
   np.testing.assert_array_equal(exchange(a,ids,src,scores,before,rule),raw[tag])
   x=exchange(a,ids,src,scores,origin,rule)
   np.testing.assert_array_equal(x[:,:5],origin[:,:5])
   orders[tag]=x
 expected='a170ce795520a096fbafc2a774681af982dfd00f748fee515b2d5a17129c9bb9'
 assert fingerprint(orders)==expected
 return orders
def export():
 assert ON_CX3
 from series_paths18 import compressed
 from rank_replay18 import fingerprint
 orders=reference();f=compressed(OUT/'spatial/ordered_decisions.npz',**orders)
 done('position_orders',[f],candidate=sha(Path(__file__)),rules=sha(HERE/'rank_functions18.py'),source=sha(HERE/'rank_replay18.py'),
      archived_controls=9,corrected=9,query_rows=N,rank_hash=fingerprint(orders),
      notes='Different from combined__enter in spatial/portable_decisions.npz. An ordering-only contribution from the geometry features is followed by the exact same memory rules.')
 log('deployed new ordering-only comparison',sha(f))
if __name__=='__main__':export()
