"""Per-query independent co-activity scoring and deterministic policies."""
import numpy as np
from set_data18 import ROLES,L
from set_rank18 import order
POLICIES=('preserve','context','posterior','priority','combined','conditional','chemistry','joint_head','coherent','pair_reserve')
def posterior(pred):
 assert pred.shape[1:]==(12,12,5)
 assayed,sign,recovery,positive_d,positive_t=np.moveaxis(pred.astype('f'),3,0)
 confidence=.57*assayed*sign+.43*recovery
 conditional=positive_d*positive_t
 quality=.65*confidence+.35*assayed*conditional
 return confidence,quality,assayed

def members(ids,base):
 present=(ids[:,:,None]==base[:,None,:])&(ids[:,:,None]>=0)
 assert (present.sum(1)==1).all()
 return np.where(present.any(2),1./np.sqrt(1.+present.argmax(2)),0.).astype('f')

def marginal(v):
 left=.65*v.max(2)+.35*v.sum(2)
 right=.65*v.max(1)+.35*v.sum(1)
 return np.pad(np.column_stack([left,right]),((0,0),(0,24)))

def promote(order0,candidates,active,num=2):
 assert candidates.shape==(len(order0),2)
 pos=np.arange(len(order0))
 x=np.column_stack((candidates,order0))
 keep=np.column_stack((active[:,None].repeat(2,axis=1),
       ~((order0[:,:,None]==candidates[:,None,:]).any(2)&active[:,None])))
 selected=x[keep&(keep.cumsum(1)<=10)].reshape(-1,10)
 return selected

def decide(ids,prior,pred,base,direct):
 anchor=members(ids,base)
 prob,pair,seen=posterior(pred)
 supp=ROLES[None,:]
 shortlist=np.where(supp,1.,.32)/np.sqrt(prior.astype('f'))
 assert np.isfinite(pair).all()
 c=np.log1p(75*marginal(prob))
 score=np.log1p(75*marginal(pair))
 report=np.log1p(40*marginal(seen))
 old=np.pad(np.tile(1./np.sqrt(np.arange(1.,13.)),(len(ids),2)),((0,0),(0,24)))
 reference=4.3*anchor+.45*old+.85*shortlist
 choice={}
 choice['context']=order(ids,reference+.82*score)
 choice['posterior']=order(ids,3.1*anchor+.42*old+.72*shortlist+1.50*c)
 choice['priority']=order(ids,2.1*anchor+.31*old+.68*shortlist+1.85*score)
 choice['combined']=order(ids,3.5*anchor+.36*old+1.65*shortlist+.95*score)
 choice['conditional']=order(ids,reference+1.17*score-.42*report)
 transfer=order(ids,np.where(supp,-np.inf,reference+1.55*score))
 mask=~direct[base]
 proposed=np.take_along_axis(transfer,(mask.cumsum(1)-1).clip(0),1)
 choice['preserve']=np.where(mask,proposed,base)
 known=order(ids,np.where(supp,3.1*shortlist+.65*anchor+.48*score,-np.inf))
 choice['chemistry']=np.where(mask,proposed,np.take_along_axis(known,((~mask).cumsum(1)-1).clip(0),1))
 n=len(ids)
 peak=.57*pair+.43*prob
 best=(peak*(1.+.33*anchor[:,:12,None]+.33*anchor[:,None,12:24])).reshape(n,-1).argmax(1)
 q=np.arange(n);d=best//12;t=best%12
 p=peak[q,d,t]
 a=ids[q,d];b=ids[q,12+t];on=anchor[q,d]>=anchor[q,12+t]
 chosen=np.column_stack((np.where(on,a,b),np.where(on,b,a)))
 choice['joint_head']=promote(base,chosen,p>=.11)
 choice['coherent']=promote(choice['combined'],chosen,p>=.27)
 choice['pair_reserve']=promote(choice['context'],chosen,p>=.026)
 out=np.stack([choice[k]for k in POLICIES]).astype('i2')
 assert out.shape==(len(POLICIES),n,10)
 assert out.min()>=0 and out.max()<len(direct)and (np.diff(np.sort(out,axis=2),axis=2)>0).all()
 expected=direct[base]
 assert np.array_equal(direct[choice['chemistry']],expected)
 assert np.array_equal(direct[choice['preserve']],expected)
 assert np.array_equal(choice['preserve'][expected],base[expected])
 return out

