"""Unlabelled full-risk scoring and fixed-role admission.

This module is independent of all campaign receipts and evaluation outcomes.
The caller supplies one local and one or more series-level predictions.
No direct evidence identity or slot changes position.
"""
import numpy as np
from scipy.special import logsumexp
from series_fields18 import COLUMNS,blocked
BASES=('correct','agreement','broad','broad_spare')
LAUNCH=('single','event','centred','series','balanced','exposure','reverse','selective','collective','specialist','mixture')
FRONT=('collective','specialist','mixture','balanced')
def exact_top(values,depth):
 """Stable top by score and input order, including exact-cutoff ties."""
 n,k=values.shape
 if depth>=k:return np.argsort(-values,axis=1,kind='stable')
 # Partition the values (not indices) to minimize working storage.
 cutoff=np.partition(values,k-depth,axis=1)[:,k-depth].copy()
 higher=values>cutoff[:,None]
 retain=values>=cutoff[:,None]
 extra=retain.sum(1)-depth
 rows=np.flatnonzero(extra)
 if len(rows):
  ties=retain[rows]&~higher[rows]
  need=depth-higher[rows].sum(1)
  retain[rows]=higher[rows]|(ties&(np.cumsum(ties,axis=1)<=need[:,None]))
 take=np.nonzero(retain)[1].reshape(n,depth)
 order=np.argsort(-np.take_along_axis(values,take,axis=1),axis=1,kind='stable')
 return np.take_along_axis(take,order,axis=1)
class Stream:
 """Streaming exact nominations under the entire supplied risk set."""
 def __init__(self,rows,depth=24):
  self.score=np.empty((rows,0),'f');self.ids=np.empty((rows,0),'i2')
  self.total=np.full(rows,-np.inf,'f8');self.depth=int(depth)
 def include(self,values,axis):
  self.total=np.logaddexp(self.total,logsumexp(values,axis=1))
  merge=np.concatenate((self.score,values),axis=1)
  original=np.broadcast_to(axis[None],values.shape)
  ids=np.concatenate((self.ids,original),axis=1)
  ix=exact_top(merge,self.depth)
  self.score=np.take_along_axis(merge,ix,axis=1)
  self.ids=np.take_along_axis(ids,ix,axis=1).astype('i2',copy=False)
 def output(self):
  assert self.score.shape==self.ids.shape and self.ids.shape[1]>=10
  return self.ids,np.column_stack((self.score[:,0],self.score[:,0]-self.score[:,1],
          self.score[:,0]-self.score[:,9],self.score[:,0]-self.total)).astype('f')
def score(state,axis,coefs,width=128,depth=24,trace=None):
 if np.any(axis<0)or np.max(axis)>32767 or len(axis)!=state.k or not (np.diff(axis)>0).all():
  raise ValueError('Risk set must be sorted distinct recipient rows')
 names=tuple(coefs)
 weight=np.ascontiguousarray(np.array([coefs[k]for k in names],'f').T)
 assert weight.shape==(len(COLUMNS),len(names))
 cache={k:Stream(len(state.rows),depth)for k in names}
 for lo,hi,b in blocked(state,width):
  a=(b.reshape(-1,len(COLUMNS))@weight).reshape(len(state.rows),hi-lo,len(names))
  if not np.isfinite(a).all():raise ValueError('Invalid scores')
  for j,k in enumerate(names):cache[k].include(a[:,:,j],axis[lo:hi])
  del a,b
  if trace:trace(hi)
 out={};stats={}
 for k,item in cache.items():out[k],stats[k]=item.output()
 return out,stats
def roles(base,known,offer,keep=0):
 """Retain the first keep unfamiliar slots and refill all remaining ones."""
 active=~known[base]
 if not active.any():return base.copy()
 pos=active.cumsum(1)
 fixed=active&(pos<=keep)
 change=active&~fixed
 candidates=offer[:,:10]
 assert not np.any(known[candidates]) and candidates.shape==base.shape
 if keep:
  duplicate=np.any((candidates[:,None,:]==base[:,:,None])&fixed[:,:,None],axis=1)
  order=np.argsort(duplicate,axis=1,kind='stable')
  candidates=np.take_along_axis(candidates,order,axis=1)
 q,j=np.nonzero(change)
 value=base.copy()
 value[q,j]=candidates[q,pos[q,j]-1-keep]
 return value
def interleave(base,known,offer,mode):
 """Insert the leading alternative and preserve the rest in order.

  'lead' always changes the first unfamiliar seat if the leader differs.
  'inside' requires a second seat. It preserves the first unfamiliar choice.
  'pair' makes room for two independent offers with a first seat protected.
 """
 active=~known[base]
 chosen=base.copy()
 sequence=np.argsort(~active,axis=1,kind='stable')
 candidates=np.take_along_axis(base,sequence,axis=1)
 count=active.sum(1)
 for j in range(2 if mode=='pair' else 1):
  first=int(mode!='lead')+j
  target=offer[:,j]
  stage=target[:,None]==candidates
  update=(count>first)&~stage[:,:first+1].any(1)
  offset=np.where(stage.any(1),stage.argmax(1),10)
  take=np.arange(10)[None,:]
  move=(take>first)&(take<=offset[:,None])&update[:,None]
  rotated=np.take_along_axis(candidates,take-move,axis=1)
  rotated[update,first]=target[update]
  candidates=rotated
 q,t=np.nonzero(active)
 chosen[q,t]=candidates[q,(active.cumsum(1)-1)[q,t]]
 return chosen
def allocate(anchors,known,offers,eligible):
 out={k:x.copy()for k,x in anchors.items()}
 compare={}
 def push(key,ref,x):
  value=np.where(eligible[:,None],x,anchors[ref])
  direct=known[anchors[ref]]
  if not np.array_equal(known[value],direct)or not np.array_equal(value[direct],anchors[ref][direct]):
   raise AssertionError('Changed an established identity or position')
  if not(np.diff(np.sort(value,axis=1),axis=1)>0).all():raise AssertionError('Repeated identity')
  out[key]=value
  compare[key]=ref
 # Dense reordering and nomination are distinct hypotheses. Test both
 # against the same original high-recall and high-selectivity anchors.
 for ref in ('correct','broad'):
  for k in LAUNCH:push(ref+'_fill_'+k,ref,roles(anchors[ref],known,offers[k]))
 for ref in ('agreement','broad_spare'):
  for k in ('single',*FRONT):
   for mode in ('lead','inside','pair'):
    push(ref+'_'+mode+'_'+k,ref,interleave(anchors[ref],known,offers[k],mode))
 return out,compare
