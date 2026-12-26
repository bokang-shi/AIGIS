"""Apply all Joint Prediction decisions without observing any new interaction."""
import numpy as np
def proposals(current,known,t,allowed,neural,original):
 assert np.all((t[:,:18]>=0)) and t.shape[1]==24
 n=len(t)
 valid=t>=0;active=known[t]&valid;seats=known[current]
 inside=((t[:,:,None]==current[:,None,:])).any(2)
 assert (inside.sum(1)==10).all()
 prior=np.where(np.arange(24)<10,np.arange(24)+1,14.)**(-.31)
 def quantities(scores,p):
  r,a,c,w=scores.transpose(2,0,1)
  base=.5*(a+r*c)*p
  return base*(c+.05),base-.40*.5*(w+r*(1.-c))
 q,weak=quantities(neural,prior)
 qi,wi=quantities(original,prior[:18])
 ensemble=q.copy()
 ensemble[:,:18]=np.maximum(1.e-10,q[:,:18])**.65*np.maximum(1.e-10,qi)**.35
 penalty=weak.copy();penalty[:,:18]=.65*weak[:,:18]+.35*wi
 def selected(s,mode):
  free=mode=='free'
  legal=valid if free else active
  if mode=='order':legal=legal&inside
  if mode=='initial':legal=legal&(np.arange(24)<18)
  movable=(np.ones_like(seats)if free else seats)&allowed[:,None]
  assert (legal.sum(1)>=movable.sum(1)).all()
  idx=np.argsort(-np.where(legal,s,-np.inf),axis=1,kind='stable')[:,:10]
  out=current.copy()
  out[movable]=np.take_along_axis(t,idx,1)[np.arange(10)<movable.sum(1)[:,None]]
  assert (out>=0).all()and (np.diff(np.sort(out,axis=1),axis=1)>0).all()
  assert np.array_equal(out[~movable],current[~movable])
  if mode=='order':assert np.array_equal(np.sort(out,1),np.sort(current,1))
  if not free:assert np.array_equal(known[out],seats)
  return out
 return dict(full=selected(ensemble,'all'),order=selected(ensemble,'order'),initial=selected(ensemble,'initial'),
    free=selected(ensemble,'free'),neural=selected(q,'all'),cost=selected(penalty,'all'))
