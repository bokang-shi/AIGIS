"""Per-molecule hypotheses. Inputs are rankings and donor confidence, never assay outcomes."""
import numpy as np
from fusion23 import first,supported_copy
def mass(h):
 v=h['union_scores'][:,0].astype('f')
 return (.5*v[:,:,0]*v[:,:,1]+.5*v[:,:,2]).max(1)
def gate(base,known,direct,spatial,full,empirical,chemical):
 """Generate comparisons at a fixed ten-target budget."""
 assert base.shape==chemical.shape==(len(spatial),10)
 assert np.all(known[chemical])and not np.any(known[spatial])
 u=spatial[:,:10]
 credible=(u[:,:5,None]==full[:,None,:10]).any(2)
 sparse=direct<.15
 scarce=direct<.05
 anchor=empirical[:,:1]
 agree=(u[:,:5]==anchor).any(1)
 allow=sparse&credible[:,0]
 a=first(np.column_stack([np.where((allow&agree)[:,None],anchor,-1),u]))
 yield 'protect',supported_copy(base,a,known)
 def offer(v,present):return np.where(present[:,None],v,-1)
 def place(x,extra,head=1):
  return first(np.column_stack([x[:,:head],extra,x[:,head:]]))
 yield 'pair',place(base,offer(u[:,:2],sparse))
 yield 'select',place(base,offer(u[:,:2],allow))
 head=offer(anchor,allow&agree)
 tail=np.where((credible&allow[:,None]),u[:,:5],-1)
 yield 'corroborate',first(np.column_stack([head,base[:,:1],tail[:,:2],base[:,1:4],tail[:,2:],base]))
 # Fixed maximum of two or five non-direct offers. Require full-surface
 # corroboration for the first, allow discovery even without template matches.
 rest=offer(u[:,2:5],scarce)
 start=np.column_stack([base[:,:1],offer(u[:,:2],sparse),base[:,1:3],rest,base[:,3:]])
 yield 'discovery',first(start)
 yield 'confirmed',first(np.column_stack([head,start]))
 head2=offer(u[:,:1],allow&(full[:,0]==u[:,0]))
 yield 'spatial_first',first(np.column_stack([head,head2,start]))
 # Historical chemistry retains every position except those allocated by
 # these query-local low-support rules. There are no target-specific gates.
 yield 'chemical',first(np.column_stack([head,chemical[:,:1],offer(u[:,:2],sparse),chemical[:,1:3],rest,chemical[:,3:]]))
 yield 'anchor',first(np.column_stack([head,base[:,:1],offer(u[:,:2],allow),base[:,1:3],offer(u[:,2:5],allow&scarce),base[:,3:]]))

