"""Evidence-only ordering and anchored interventions for one molecule at a time."""
import numpy as np
def heads(x):
 retrieve,e,s,c=np.moveaxis(x,2,0)
 pos=-np.logaddexp(0.,-s)
 prob=-np.logaddexp(0.,-e)+pos
 joint=.52*retrieve+.48*(e+pos)
 return dict(retrieval=retrieve,observed=e,measured=s,factored=prob,competition=c,utility=joint+.38*c,
   selective=joint+.9*pos+.27*c)
def take(ids,score,ok,k=10):
 assert score.shape==ok.shape==ids.shape and np.all(ok.sum(1)>=k)
 order=np.argsort(-np.where(ok,score,-1.e8),axis=1,kind='stable')[:,:k]
 z=np.take_along_axis(ids,order,1)
 assert np.all(np.diff(np.sort(z,axis=1),axis=1)>0)
 return z
def supported(base,risk):
 mask=~risk[base]
 order=np.argsort(~mask,axis=1,kind='stable')
 return np.take_along_axis(base,order,1),mask.sum(1)
def lock(base,replacement,risk):
 # Every transfer protein keeps its original position and identity.
 sel=~risk[base]
 assert not risk[replacement].any()
 z=base.copy();q,j=np.where(sel);z[q,j]=replacement[q,sel.cumsum(1)[q,j]-1]
 assert np.array_equal(z[~sel],base[~sel])and (np.diff(np.sort(z,axis=1),axis=1)>0).all()
 return z
def anchored(base,ids,s,reference,ok,risk):
 # 1. Same-membership readout. 2. Replacement of supported slots.
 # 3. Trust the anchor but let new *incremental* evidence break ties.
 core,number=supported(base,risk);pos=np.arange(10)[None,:];used=pos<number[:,None]
 direct=ok&~risk[ids]
 recommended=take(ids,s,direct,10)
 idx=core[:,:,None]==ids[:,None,:64]
 inview=idx.any(2)&used
 col=idx.argmax(2)
 f=np.take_along_axis(s[:,:64],col,1)
 g=np.take_along_axis(reference[:,:64],col,1)
 # Keep unrepresented members exactly in place when reordering.
 def reorder(v):
  z=core.copy()
  i,j=np.where(inview)
  new=np.argsort(-np.where(inview,v,-1.e8),kind='stable',axis=1)
  z[i,j]=core[i,new[i,inview.cumsum(1)[i,j]-1]]
  w=base.copy();q,r=np.where(~risk[base]);w[q,r]=z[q,(~risk[base]).cumsum(1)[q,r]-1]
  assert np.array_equal(np.sort(w,axis=1),np.sort(base,axis=1))
  assert np.array_equal(w[risk[base]],base[risk[base]])
  return w
 yield 'order',reorder(f)
 yield 'change',reorder((f-g)-1.65*np.log1p(pos))
 yield 'replace',lock(base,recommended,risk)
 # Rank fusion including candidates missing from either shortlist. Lower
 # reciprocal rank weight for the historical challenger than the anchor.
 overlap=(core[:,:,None]==recommended[:,None,:])&used[:,:,None]
 orig=(1/(pos+2.5))+.72*(overlap/(pos[:,None,:]+2.5)).sum(2)
 extra=.72/(pos+2.5)
 both=np.column_stack([core,recommended])
 mix=take(both,np.column_stack([orig,np.broadcast_to(extra,orig.shape)]),np.column_stack([used,~overlap.any(1)]))
 yield 'fuse',lock(base,mix,risk)
def generate(base,ids,score,ref,ok,risk,chunk=1024):
 l={}
 for i in range(0,len(base),chunk):
  sl=slice(i,i+chunk)
  for key,a in anchored(base[sl],ids[sl],score[sl],ref[sl],ok[sl],risk):
   if key not in l:l[key]=np.empty_like(base)
   l[key][sl]=a
 return l
