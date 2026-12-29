"""Verify role, self exclusion and graph joins before rerunning masked controls."""
from joint_lineage_run18 import *
def joins():
 known=ledger(True)
 a=load_direct(True)
 group=read(custody(['chemistry'],True)['chemistry'],'info')['info'][:,2]
 for mode in CONDITIONS:
  g,k,tag=graph(a,mode)
  record=roots(True)[1]/f'direct/{mode}.json'
  verified=jsonread(record)
  assert verified['graph']==stamp(g)
  if verified['assignment']!=tag:
   assert mode.endswith(('_matched','_reassign'))and np.arange(1).dtype.itemsize==4
   from types import FunctionType
   def fixed(v):return stamp(v.astype('<i8'))
   portable=FunctionType(assignment.__code__,dict(assignment.__globals__,stamp=fixed),argdefs=assignment.__defaults__)
   reconstructed=FunctionType(graph.__code__,dict(graph.__globals__,assignment=portable))
   g2,k2,newtag=reconstructed(a,mode)
   np.testing.assert_array_equal(g,g2);np.testing.assert_array_equal(k,k2)
   assert verified['assignment']==newtag
   print('Verified full mapping after explicit int64 index serialization',mode,verified['graph'][:8])
  ids=np.arange(len(g),dtype='i4')
  if mode.startswith('forward'):
   ids=ids[a.novel]
   reps=a.prior_reps
   assert (a.first[reps]==2024).all()and(a.first[ids]==2025).all()
  else:reps=a.direct_reps
  live=g[ids];yes=live>=0
  assert np.isin(live[yes],reps).all()
  assert not ((a.cluster[live]==a.cluster[ids,None])&yes).any()
  if mode=='disjoint':
   assert np.array_equal(group,group[reps][a.cluster])
   assert not ((group[live]==group[ids,None])&yes).any()
  print(mode,len(ids),len(reps),yes.sum(),(k[ids]>.33).sum(),stamp(g)[:8])
if __name__=='__main__':joins()
