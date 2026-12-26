"""Cross-role decision rules. Inputs carry no outcomes and there is no population selector."""
import numpy as np
def weave(first,fallback):
 # A single admission displaces at most one last-ranked item.
 unique=fallback!=first[:,None]
 j=np.argsort(~unique,axis=1,kind='stable')[:,:9]
 return np.column_stack((first,np.take_along_axis(fallback,j,1)))
def decide(known,seen,base,recent,signed,local):
 assert known.shape==seen.shape==(20429,)and known.dtype==seen.dtype==bool
 n=len(base)
 for v in [base,recent,signed,local]:
  assert v.shape==(n,10)and (v>=0).all()and (v<20429).all()and (np.diff(np.sort(v,1),axis=1)>0).all()
 cold=~known[base[:,0]]
 together=cold&~known[local[:,0]]
 confirm=(base[:,0]==local[:,0])&cold
 def offer(new,gate,f):
  return np.where(gate[:,None],weave(f,new),new)
 def gate(new):
  return offer(new,together,local[:,0])
 def challenge(new):
  # Disallow a promotion unsupported by any newly registered evidence.
  # Retain the relative order of the historical-only candidates.
  candidates=np.concatenate((new,base),1)
  kept=seen[new]
  extra=~((base[:,:,None]==new[:,None,:])&kept[:,None,:]).any(2)
  old=np.where(extra,np.arange(10)[None,:],100)
  earlier=np.where(kept,np.arange(10)[None,:],100)
  # Explicitly break a tie in favor of the old order.
  ix=np.argsort(np.concatenate([2*earlier+1,2*old],1),axis=1,kind='stable')[:,:10]
  return np.take_along_axis(candidates,ix,1)
 out={'shield':gate(recent),'signed_shield':gate(signed),
      'switch':np.where(together[:,None],local,recent),
      'confirm':offer(recent,confirm,base[:,0]),
      'challenger':offer(recent,cold&~seen[recent[:,0]],base[:,0]),
      'wait':np.where((cold&~seen[recent[:,0]])[:,None],base,recent),
      'front':offer(recent,cold,local[:,0]),
      'recent_only':challenge(recent)}
 for v in out.values():assert np.all(np.diff(np.sort(v,1),axis=1)>0)
 return out
