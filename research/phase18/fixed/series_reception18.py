"""A drop-in blockwise rank fusion for familiar receptors.

Both input lists come from methods trained on the screened history.
Only ranks open to the two methods are modified by the protected rule.
Each query is independent, and external identities retain their seats.
"""
import numpy as np

def valid(ids,known):
 assert ids.ndim==2 and ids.shape[1]==10 and ids.dtype.kind in 'iu'
 assert np.all((ids>=0)&(ids<len(known)))and np.all(known[ids])
 assert (np.diff(np.sort(ids,axis=1),axis=1)>0).all()

def compact(old,axis,available):
 # An absent mapping projects to -1. Do not use a negative Python index.
 assert np.all((old>=0)&(old<len(axis)))
 mapped=axis[old].astype('i4')
 assert mapped.max()<len(available)
 mask=(mapped>=0)&available[mapped.clip(min=0)]
 return np.where(mask,mapped,-1)

def exchange(reference,replacement,allowed):
 current=allowed[reference]
 z=reference.copy();i,j=np.where(current)
 z[i,j]=replacement[i,current.cumsum(1)[i,j]-1]
 assert np.array_equal(allowed[z],current)
 assert np.array_equal(z[~current],reference[~current])
 return z

def candidates(base,side):
 # Pad the supplemental ranking using distinct elements of the baseline.
 x=np.column_stack((side,base))
 hit=np.tril(x[:,:,None]==x[:,None,:],k=-1).any(2)
 use=(x>=0)&~hit
 x=np.where(use,x,-1)
 return x

def blend(base,side,alpha=.45):
 x=candidates(base,side)
 # Compare pairs within each view, including those ranks missing from the
 # other view. The reciprocal score mass decays quickly and preserves the
 # strength of a head nomination relative to multiple distant alternatives.
 scores=np.zeros(x.shape,'f')
 for rank,w in [(base,1.-alpha),(side,alpha)]:
  ok=rank>=0
  r=ok.cumsum(1)
  values=np.where(ok,w*1.7/(r+.7),0.)
  scores+=((x[:,:,None]==rank[:,None,:])*values[:,None,:]).sum(2)
 order=np.argsort(-np.where(x>=0,scores,-1.),axis=1,kind='stable')
 return np.take_along_axis(x,order[:,:10],axis=1)

def intervene(base,legacy,axis,known,available):
 """Return compatible substitution, rank blending, and two protected rules.

 base is a (rows, 10) array of supported target row IDs. legacy is the
 earlier chronological method's (rows, 10) list of fixed candidate IDs.
 known is a Boolean full-axis array for common-history supported rows.
 available is the intersection of known and the historical panel permission.
 """
 valid(base,known)
 assert np.all(~available|known)
 s=compact(legacy,axis,available)
 x=candidates(base,s);use=x>=0
 direct=x[use&(use.cumsum(1)<=10)].reshape(len(x),10)
 yield 'direct',direct
 yield 'blend',blend(base,s)
 # Preserve strict identities with no opportunity for a matched proposal.
 sub=np.where(available[base],base,-1)
 weighted=blend(sub,s)
 ordered=exchange(base,weighted,available)
 yield 'protected',ordered
 # A strict head is frozen, including its exact location if ineligible.
 output=ordered.copy()
 miss=output[:,0]!=base[:,0]
 lead=base[miss,:1]
 prior=output[miss];valid_rank=available[prior]
 ranks=valid_rank.cumsum(1)
 keep=(prior!=lead)&valid_rank
 # Move the protected head first among available slots, compensating
 # a missing strict identity by discarding the last compatible proposal.
 if len(prior):
  selected=(keep.cumsum(1)<valid_rank.sum(1)[:,None])&keep
  change=(ranks>1)&valid_rank
  assert selected.sum()==change.sum()
  prior[change]=prior[selected];prior[:,0]=lead[:,0]
  output[miss]=prior
 np.testing.assert_array_equal(output[:,0],base[:,0])
 yield 'anchored',output

def apply(base,legacy,axis,known,available):
 out={}
 for i in range(0,len(base),1024):
  sl=slice(i,min(i+1024,len(base)))
  for name,v in intervene(base[sl],legacy[sl],axis,known,available):
   valid(v,known)
   if name not in out:out[name]=np.empty_like(base)
   out[name][sl]=v
 return out

