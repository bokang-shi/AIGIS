"""Prototype placement and matched control rules for Independent Prediction."""
import numpy as np
from rank_depth_probe18 import outer,keep_positions,require,take,audit
from rank_guard18 import gather

def masked(base,pool):
 live=(pool>=0)&~(pool[:,:,None]==base[:,None,:]).any(2)
 key=np.argsort(~live,axis=1,kind='stable')[:,:10]
 return np.where(take(live,key),take(pool,key),-1)
def existing(base,known,u,c):
 n=len(base);t=~known[base]
 a,b,d=np.moveaxis(c.reshape(n,24,3).astype('f'),2,0)
 predicted=.8*a*b+.2*d
 best=predicted.reshape(n,2,12).max(2)
 where=u.reshape(n,24)
 hit=gather(base,where,predicted,.0)
 sign=gather(base,where,b,.5)
 position=np.arange(1,11,dtype='f')[None,:]
 strongest=np.maximum(1,np.where(t&(hit>.016),t.cumsum(1),0).max(1))
 return t,hit,sign,best,position,strongest
def displace(base,items,fixed,risk,positions):
 # Remove the least-supported currently occupied slots under the lock,
 # then preserve the order of surviving nominees and admit valid newcomers.
 weakest=np.argsort(np.where(fixed,10.,risk),axis=1,kind='stable')
 needed=np.minimum((items>=0).sum(1),len(positions))
 sel=np.arange(10)[None,:]<needed[:,None]
 assert not (sel&take(fixed,weakest)).any()
 drop=np.zeros_like(fixed)
 np.put_along_axis(drop,weakest,sel,axis=1)
 intact=take(base,np.argsort(drop,axis=1,kind='stable'))
 return outer(intact,items,positions)
def transaction(base,known,u,c,roster,values,anchors,score=None):
 n=len(base);t,hit,sign,best,position,strongest=existing(base,known,u,c)
 s=masked(base,roster)
 r=masked(base,anchors)
 strength=best[:,1];top=best.max(1)
 weak=strength<.18
 hold_t=t&(t.cumsum(1)==1)
 hold_d=(~t)&((~t).cumsum(1)==1)
 lock=hold_d|hold_t
 simple=1./position**1.08
 risk=hit*(.54+.75*sign)*np.where(t,1.,1.18)+.037*simple
 select=lambda a,when:np.where(when[:,None],a,-1)
 all_choices={'several':s,'one':r}
 if score is not None:all_choices['bag']=masked(base,score)
 out={}
 for key,pool in all_choices.items():
  restricted=select(pool,weak)
  out[key+'_fixed']=keep_positions(base,known,pool,1,4)
  out[key+'_early']=keep_positions(base,known,restricted,strongest,3)
  out[key+'_first']=keep_positions(base,known,restricted,(strength>.025).astype(int),4)
  out[key+'_two']=outer(base,pool,(2,6))
  out[key+'_four']=outer(base,pool,(1,3,5,8))
  out[key+'_late']=outer(base,pool,(4,6,8,9))
  out[key+'_mix']=displace(base,restricted,lock|(position<=3),risk,(3,5,7,9))
  out[key+'_prompt']=displace(base,pool,lock|(position<=1),risk,(1,3,5,8))
  out[key+'_head']=displace(base,select(pool,top<.04),lock,risk,(0,2,5,7))
  out[key+'_many']=displace(base,pool,lock|(position<=2),risk,(2,3,5,6,8,9))
 if values is not None:
  check=(values[:,0]>.11)&weak
  out['sure']=keep_positions(base,known,select(s,check),strongest,4)
  out['maybe']=displace(base,select(s,check),lock|(position<=2),risk,(2,4,6,8))
 audit(base,known,out)
 return out
