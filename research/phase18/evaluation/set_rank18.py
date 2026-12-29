"""One-query competition rules operating on independent model outputs only."""
import numpy as np
from set_data18 import ROLES,L
RULES=('priority','expected','evidence','balanced','discovery','direct','chem_prior','anchored','same_roles','protect_direct',
       'protect_transfer','low_risk','agreement','conservative')
def log_sigmoid(x):return -np.logaddexp(-x,0.)
def order(ids,score,k=10):
 j=np.argsort(-np.where(ids>=0,score,-np.inf),axis=1,kind='stable')[:,:k]
 return np.take_along_axis(ids,j,1)

def decide(ids,prior,predicted,aux,baseline,direct):
 n=len(ids);valid=ids>=0
 assert predicted.shape==(n,L,4) and aux.shape==(n,5)
 assert np.isfinite(predicted).all() and np.isfinite(aux).all()
 assert np.array_equal(direct[ids[valid]],np.broadcast_to(ROLES,ids.shape)[valid])
 reported,conditional,recovered,priority=np.moveaxis(predicted.astype('f'),-1,0)
 agreement=(ids[:,:,None]==baseline[:,None,:])&valid[:,:,None]
 assert (agreement.sum(1)==1).all(), 'Breadth not covered by frozen candidate pool'
 index=agreement.argmax(2)
 anchor=np.where(agreement.any(2),1./np.sqrt(1.+index),0.)
 supp=ROLES[None,:]
 chemistry=1./np.sqrt(prior.astype('f'))
 # All learned quantities are within-method decision scores only.
 expected=np.logaddexp(log_sigmoid(reported)+log_sigmoid(conditional),log_sigmoid(recovered))-np.log(2.)
 weak=np.exp(log_sigmoid(-conditional))
 raw=.48*priority+.52*expected-.55*weak
 score=raw-.12*np.log(prior.astype('f'))
 role=aux[:,:1]-aux[:,1:2]
 sharp=np.where(supp,chemistry,.35*chemistry)
 seen=np.where(supp,.5,-.5)
 scaled=np.clip(role,-3.,3.)
 ranks={}
 def choice(key,v):ranks[key]=order(ids,v)
 choice('priority',priority)
 choice('expected',expected)
 choice('evidence',score)
 choice('balanced',score+1.12*sharp+.31*seen*scaled)
 choice('discovery',score-.8*seen+.55*sharp)
 choice('direct',score+1.1*seen+1.8*sharp)
 choice('chem_prior',score+2.8*sharp+.55*seen)
 choice('anchored',score+1.3*anchor+.7*sharp)
 choice('low_risk',score-1.65*weak+1.2*sharp+.5*anchor)
 choice('agreement',score+2.3*anchor+1.15*sharp)
 choice('conservative',score+4.5*anchor+.65*sharp)
 on=direct[baseline]
 def side(mask,score):
  # The two original groups each contain at least twelve nominees.
  output=order(ids,np.where(mask,score,-np.inf))
  return output
 known=side(supp,score+1.2*sharp+1.4*anchor)
 held=side(~supp,score+.3*sharp+.85*anchor)
 assert direct[known].all()and not direct[held].any()
 k=np.take_along_axis(known,(on.cumsum(1)-1).clip(0),1)
 h=np.take_along_axis(held,((~on).cumsum(1)-1).clip(0),1)
 ranks['same_roles']=np.where(on,k,h)
 ranks['protect_direct']=np.where(on,baseline,h)
 ranks['protect_transfer']=np.where(on,k,baseline)
 result=np.stack([ranks[key]for key in RULES]).astype('i2')
 assert result.min()>=0 and result.max()<len(direct) and (np.diff(np.sort(result,axis=2),axis=2)>0).all()
 return result

