"""Frozen, molecule-local transfer placement. Inputs are precomputed factors or live factors."""
from __future__ import annotations
import numpy as np
def check(ok,why):
 if not ok:raise ValueError(why)
def raw(z,q,t):
 """Pairwise log intensities and measured-status logits, no cross-query operations."""
 q,t=np.asarray(q),np.asarray(t)
 check(q.ndim==t.ndim==1 and len(q)==len(t),'Mismatched query and target indices')
 check(not len(q)or(0<=q.min()and q.max()<len(z['molecule'])and 0<=t.min()and t.max()<len(z['recipient'])),'Invalid indices')
 score=np.empty((len(q),2),np.float32)
 for i in range(0,len(q),4096):
  sl=slice(i,i+4096)
  mol=z['molecule'][q[sl]].astype(np.float32)
  tar=z['recipient'][t[sl]].astype(np.float32)
  score[sl]=np.einsum('ijk,ijk->ij',mol,tar)*z['scale'][None]
 score[:,1]+=z['offset'][q]+z['bias'][t]
 check(np.isfinite(score).all(),'Nonfinite transfer scores')
 return score
def intensity(z,q,t):
 value=raw(z,q,t)
 return value[:,0]-np.logaddexp(0.,-value[:,1])
def evidence(z,origin,order,risk):
 i,j=np.where(risk[order])
 out=np.zeros(order.shape,dtype='f')
 out[i,j]=intensity(z,origin[i],order[i,j])
 return out
def rank(order,risk,bonus,*,penalty=3.):
 """Reorder within previously unfamiliar slots. Never change any identity or supported slot."""
 check(order.shape==bonus.shape and order.ndim==2 and order.shape[1]==10,'Expected ten columns')
 check(np.isfinite(bonus).all(),'Nonfinite evidence')
 check(risk.ndim==1 and risk.dtype==bool and order.dtype.kind in 'iu','Invalid rank metadata')
 check(not len(order)or(order.min()>=0 and order.max()<len(risk)),'Out of bounds')
 check((np.diff(np.sort(order.astype(np.int64),axis=1),axis=1)>0).all(),'Duplicate accession')
 mask=risk[order];i,j=np.where(mask)
 pos=mask.cumsum(1)-1
 center=np.where(mask,bonus,0.).sum(1)/mask.sum(1).clip(1)
 value=(bonus-center[:,None]).clip(-5,5)-penalty*np.log1p(pos.clip(0))
 idx=np.argsort(-np.where(mask,value,-1.e6),axis=1,kind='stable')
 pred=order.copy();pred[i,j]=order[i,idx[i,pos[i,j]]]
 check(np.array_equal(risk[pred],mask)and np.array_equal(np.sort(order,axis=1),np.sort(pred,axis=1)),'Placement failure')
 check(np.array_equal(order[~mask],pred[~mask]),'Supported rank changed')
 return pred
def predict(factors,origin,order,risk):
 total=0;bonus=np.zeros(order.shape,dtype=np.float64)
 for z in factors:
  bonus+=evidence(z,origin,order,risk);total+=1
 check(total>0,'Need at least one model')
 return rank(order,risk,bonus/total)
