"""Role-preserving restraint for semantic specialists. Unlabelled historical counts only."""
import numpy as np
from series_route18 import need,valid
METHODS=('fixed','deadline','saturated','inverse')
def rarity(site,cover):
 site=np.asarray(site);cover=np.asarray(cover)
 for v in (site,cover):
  need(v.shape==(20429,)and np.isfinite(v).all()and np.min(v)>=0 and np.max(v)<=16384 and np.all(v==np.rint(v)),'Expected historical top-32 counts')
  need(int(v.sum())==16384*32,'Wrong historical reference size')
 # Exact scale used in portfolio18.evidence. Clipping, sign and saturation
 # are inherited properties. Never derive the threshold from input data.
 return np.clip((7.-np.log1p(site.astype('f8')+cover))/3.,0.,1.)
def fixed(base,suggest,protect,cross):
 locked=np.take_along_axis(protect,cross,1)
 ids=np.argsort(locked,axis=1,kind='stable')
 q,j=np.nonzero(~protect)
 result=base.copy()
 result[q,j]=suggest[q,ids[q,(~protect).cumsum(1)[q,j]-1]]
 return result
def deadline(base,suggest,mask,protect,cross):
 # Every previously fixed identity that has not been emitted when its
 # original position is reached takes precedence. Earlier promotion is allowed.
 n=len(base);q=np.arange(n)
 out=base.copy();taken=~mask
 for k in range(10):
  first=np.take_along_axis(~taken,cross,1).argmax(1)
  j=np.where(protect[:,k]&~taken[:,k],k,cross[q,first])
  i=q[mask[:,k]]
  out[i,k]=base[i,j[i]]
  taken[i,j[i]]=True
 need(taken.all(),'Deadline assignment incomplete')
 promoted=(base[:,:,None]==out[:,None,:]).argmax(2)<=np.arange(10)
 need((promoted|~protect).all(),'Historical deadline violated')
 return out
def apply(order,suggestions,risk,prior):
 """Provide caller-selected named permutations. Every return retains ten distinct inputs."""
 n=len(order)
 need(n>0 and risk.shape==prior.shape==(20429,)and risk.dtype==bool,'Invalid roster')
 need(np.isfinite(prior).all()and prior.min()>=0 and prior.max()<=1,'Invalid infrequency')
 valid(order,len(risk),n,10)
 mask=risk[order]
 protected=mask&(prior[order]>0)
 controls=dict(fixed=protected,saturated=mask&(prior[order]>=1),inverse=mask&~protected)
 out={}
 for key,value in suggestions.items():
  valid(value,len(risk),n,10)
  need(np.array_equal(np.sort(value,1),np.sort(order,1))and np.array_equal(value[~mask],order[~mask]),'Source order mismatch')
  cross=np.argmax(value[:,:,None]==order[:,None,:],axis=2)
  views={k:fixed(order,value,lock|~mask,cross)for k,lock in controls.items()}
  views['deadline']=deadline(order,value,mask,protected,cross)
  for k,y in views.items():
   lock=controls.get(k,np.zeros_like(mask))|~mask
   need(np.array_equal(np.sort(y,1),np.sort(order,1))and np.array_equal(y[lock],order[lock]),'Target drift')
  out[key]=views
 return out

