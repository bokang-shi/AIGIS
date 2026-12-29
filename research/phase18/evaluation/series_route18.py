"""Corroborated upward moves among the same ten candidates.

'local' variants use the focal molecule only beyond the supplied anchor.
'peers' and 'endorsed' additionally consume caller-supplied references.
Do not report an adjustment of a Joint anchor as Independent Prediction.
"""
import numpy as np
LOCAL=('profile','site','local','crossed')
JOINT=('endorsed','peers')
def need(ok,reason):
 if not ok:raise ValueError(reason)
def valid(x,n,m,p):
 need(x.shape==(m,p)and x.dtype.kind in 'iu'and x.min()>=0 and x.max()<n,'Invalid protein positions')
 need(np.all(np.diff(np.sort(x,axis=1),axis=1)>0),'Repeated protein')
def match(base,new):
 return np.argmax(base[:,:,None]==new[:,None,:],axis=2)
def move(base,risk,first,second,permit_a,permit_b):
 mask=risk[base]
 i0=np.broadcast_to(np.arange(10),base.shape)
 x=np.where(mask&permit_a,first,i0)
 y=np.where(mask&permit_b,second,i0)
 request=np.minimum(np.minimum(x,y),i0)
 priority=request*2-(request<i0)
 direct=i0*2
 # Compress role positions before ordering. A direct slot is never assignable.
 order=np.argsort(np.where(mask,priority,30+direct),axis=1,kind='stable')
 r,c=np.nonzero(mask)
 a=base.copy();a[r,c]=base[r,order[r,mask.cumsum(1)[r,c]-1]]
 need(np.array_equal(risk[a],mask)and np.array_equal(base[~mask],a[~mask]),'Supported position drift')
 need(np.array_equal(np.sort(a,axis=1),np.sort(base,axis=1)),'Membership drift')
 return a
def state(base,direct,articles,risk,shared,site):
 """First three shared and physical-site identities come from the same query."""
 m=len(base);n=len(risk)
 need(m>0 and n==20429 and risk.dtype==bool,'Expected reviewed protein axis')
 valid(base,n,m,10)
 for k in (direct,articles):
  valid(k,n,m,10)
  need(np.array_equal(np.sort(base,1),np.sort(k,1))and np.array_equal(k[~risk[base]],base[~risk[base]]),'Role permutation required')
 for k in (shared,site):
  valid(k,n,m,3)
  need(risk[k].all(),'Unexpected direct indicator')
 return (base,risk,match(base,direct),match(base,articles)),(base[:,:,None]==shared[:,None]).any(2),(base[:,:,None]==site[:,None]).any(2)
def local(positions):
 args,witness,physical=positions
 off=np.zeros_like(witness)
 return dict(profile=move(*args,witness,off),site=move(*args,off,physical),local=move(*args,witness,physical),
             crossed=move(*args,physical,witness))
def joint(positions,peers,weights,reference_shared,reference_site,*,origin,group,reps):
 """Require two distinct permitted chemistry neighbours. No recursive voting."""
 args,witness,physical=positions
 base,risk=args[:2];n=len(base);m=len(reference_site)
 need(peers.shape==weights.shape==(n,12)and peers.dtype.kind in 'iu'and peers.min()>=-1 and peers.max()<m,'Neighbours')
 need(origin.shape==(n,)and origin.dtype.kind in 'iu'and origin.min()>=0 and origin.max()<m,'Origin')
 need(reps.ndim==1 and reps.dtype.kind in 'iu'and len(np.unique(reps))==len(reps),'Roster')
 need(not len(reps)or (reps.min()>=0 and reps.max()<m),'Roster boundaries')
 need(np.isfinite(weights).all()and weights.min()>=0 and weights.max()<=1,'Strength')
 valid_edges=(peers>=0)&(weights>.33)
 q,j=np.nonzero(valid_edges)
 allowed=peers[q,j]
 need(np.isin(allowed,reps).all()and not(allowed==origin[q]).any(),'Non-reference or self')
 sorted_ids=np.sort(np.where(valid_edges,peers,-1),axis=1)
 need(not((sorted_ids[:,1:]>=0)&(np.diff(sorted_ids,axis=1)==0)).any(),'Repeated reference')
 if group is not None:
  need(len(group)==m and not(group[allowed]==group[origin[q]]).any(),'Prohibited neighbour')
 def witnesses(v):
  valid(v,len(risk),m,3)
  need(risk[v].all(),'Unexpected support')
  frequency=np.zeros_like(base,dtype='i2')
  for i in range(0,len(q),8192):
   block=slice(i,i+8192)
   present=(base[q[block],:,None]==v[allowed[block],None,:]).any(2)
   np.add.at(frequency,q[block],present.astype('i2'))
  return frequency>=2
 a,b=witnesses(reference_shared),witnesses(reference_site)
 return dict(endorsed=move(*args,witness&a,physical&b),peers=move(*args,a,b))
