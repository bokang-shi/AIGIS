"""Post-fit rescue rules for independent full-catalogue rankings.

The original registration, compound and source tables are never viewed by a
ranking function. The candidate pool consists of approved, precomputed
receiver nominees and crossed ranks for this query alone.
"""
import numpy as np
from rank_depth_cues18 import take,cues

def keep_positions(base,known,extra,hold=1,capacity=2):
 """Insert at most capacity new transfer IDs after hold existing transfers."""
 t=~known[base]
 size=t.sum(1)
 rank=t.cumsum(1)-1
 lock=np.minimum(np.broadcast_to(hold,size.shape),size)
 prefix=np.argsort(~t,axis=1,kind='stable')
 prior=take(base,prefix)
 valid=extra>=0
 num=np.minimum.reduce((size-lock,valid.sum(1),np.broadcast_to(capacity,size.shape)))
 assert np.all(num>=0)
 v=take(extra,np.argsort(~valid,axis=1,kind='stable'))
 where=rank-lock[:,None]
 use=(where>=0)&(where<num[:,None])
 incoming=take(v,where.clip(0,v.shape[1]-1))
 old=take(prior,np.where(where<0,rank,rank-num[:,None]).clip(0,9))
 result=np.where(t,np.where(use,incoming,old),base)
 assert np.array_equal(known[result],~t)and np.array_equal(result[~t],base[~t])
 return result

def outer(base,extra,positions=(3,7,9)):
 """Admit selected discoveries to occupied positions, compacting the tail."""
 assert extra.shape==base.shape
 n=len(base);columns=np.arange(10)
 dtype=np.result_type(extra,base)
 valid=extra>=0
 keys=take(extra,np.argsort(~valid,axis=1,kind='stable'))
 pick=np.zeros_like(valid)
 j=np.asarray(positions)
 pick[:,j]=np.arange(len(j))[None,:]<valid.sum(1)[:,None]
 return np.where(pick,take(keys,(pick.cumsum(1)-1).clip(0)),take(base,((~pick).cumsum(1)-1).clip(0))).astype(dtype)

def require(condition,msg):
 if not condition:raise ValueError(msg)
def audit(base,known,orders):
 transfer=~known[base]
 for k,z in orders.items():
  require(z.shape==base.shape and z.min()>=0 and z.max()<len(known),'Invalid '+k)
  require((np.diff(np.sort(z,axis=1),axis=1)>0).all(),'Repeated target '+k)
def reweight(x,kind):
 credit=x['agreement']
 rank=x['position']
 confidence=x['contact']
 sign=x['sign']
 gap=x['gap']
 present=confidence>0
 if kind=='vote':z=x['margin']
 elif kind=='rank':z=-np.log(rank)
 elif kind=='joint':
  z=.45*np.log1p(credit)-.87*np.log(rank)+.78*present+.74*(sign>.55)+.72*sign-.09*gap
 elif kind=='bio':
  z=.28*np.log1p(credit)-.62*np.log(rank)+1.35*present+1.12*(sign>.55)+1.05*sign-.10*gap
 elif kind=='confidence':
  z=.34*np.log1p(credit)-.42*np.log(rank)+.40*np.log1p(confidence*120)+.54*sign-.1*gap
 elif kind=='support':
  z=.35*np.log1p(credit)-.95*np.log(rank)+.84*(sign>.55)+.82*sign-.09*gap
 else:raise ValueError(kind)
 return take(x['choices'],np.argsort(-np.where(x['choices']>=0,z,-np.inf),axis=1,kind='stable'))

def raw_depth(d,method):
 """Use only receiver or historical ligand evidence beyond position 12."""
 valid=d['ids']>=0
 rank=np.arange(1.,185.)[None,:]
 active=d['positive'].astype('f');weak=d['weak'].astype('f')
 sign=(active+.04)/(active+weak+.08)
 target=-.9*np.log(rank)+.95*(sign>.55)+.72*sign
 if method=='bioslot':target+=.41*np.log1p(80*d['score'].astype('f'))
 return take(d['ids'],np.argsort(-np.where(valid&(rank>12),target,-np.inf),axis=1,kind='stable')[:,:10])
def agreement(x,z):
 match=z[:,:,None]==x['choices'][:,None,:]
 if not match.any(2).all():raise ValueError('Eligible source')
 k=match.argmax(2)
 return {name:take(x[name],k)for name in ('membership','agreement','contact','sign','position','at1','confirm')}
def candidate_count(base,known,union,c):
 mask=~known[base]
 where=base[:,:,None]==union[:,1,None,:]
 if np.any(mask&~where.any(2)):raise ValueError('Unexpected transfer prefix')
 y=c[:,1].astype('f')
 z=.8*y[:,:,0]*y[:,:,1]+.2*y[:,:,2]
 strength=take(z,where.argmax(2))
 return mask,np.where(mask,strength,0.)
def proposals(base,known,d,x,quick=False):
 rows=len(base)
 raw=d['ids'][:,12:22]
 ordered={k:reweight(x,k)for k in ('vote','rank','joint','bio','confidence','support')}
 vote=ordered['joint']
 t,values=candidate_count(base,known,d['union'],d['c'])
 budget=t.sum(1)
 signal=x['transfer']
 # Greater confidence in a currently retained target protects its prefix.
 cutoff=np.where(values>.012,t.cumsum(1),0).max(1)
 ordinary=signal<.18
 early=(signal<.012)&(x['direct']<.12)
 def restrict(y,when):
  return np.where(when[:,None]if when.ndim==1 else when,y,-1)
 out={}
 for k,v in {**ordered,'slot':raw,'historical':raw_depth(d,'basic'),'bioslot':raw_depth(d,'bioslot')}.items():
  p=restrict(v,ordinary)
  out[k+'_late']=keep_positions(base,known,p,np.maximum(2,cutoff),2)
  out[k+'_flex']=keep_positions(base,known,p,np.maximum(1,cutoff),3)
  out[k+'_extra']=outer(base,p,(3,6,9))
  out[k+'_last']=outer(base,p,(7,8,9))
 if quick:
  audit(base,known,out)
  return out
 p=restrict(vote,ordinary)
 best=agreement(x,vote)
 confirmed=(best['contact']>0)&(best['sign']>.55)
 active=(best['position']<=48)&confirmed&(best['membership']>=2)
 for k,y in [('confirmed',restrict(p,confirmed)),('local',restrict(p,active)),('plausible',p)]:
  out[k+'_test']=keep_positions(base,known,y,np.maximum(1,cutoff),3)
  out[k+'_lead']=keep_positions(base,known,y,np.maximum(~early,cutoff),2)
  out[k+'_all']=keep_positions(base,known,y,np.maximum(0,cutoff),3)
  out[k+'_open']=outer(base,y,(2,5,8))
  out[k+'_discovery']=outer(base,y,(1,4,8))
 audit(base,known,out)
 return out
