"""A role-preserving fusion of historical direct donor votes, conditional
partner lists and historical measurement propensity for Independent Prediction.
"""
import numpy as np
from partner_seats18 import PartnerRoles,_filtered
from partner_service18 import check,donor_credit,take,aggregate
from partner_policy18 import _top
from rank_depth_probe18 import keep_positions
VOTE_KEYS=('disjoint','balanced','similarity','matched','prior','blend','blend_matched','tandem','tandem_matched')
def donor_mix(route,ids,v):
 cov=donor_credit(v)['positive']
 rr=np.argsort(-cov,axis=1,kind='stable')[:,:6]
 act=take(cov,rr)
 seen=take(ids,rr)
 check((act[:,0]>0).all()and np.isfinite(act).all(),'Anchor mass')
 mix=act.astype('f8')/act.astype('f8').sum(1,keepdims=True)
 linked=route.main.driver[np.where(act>0,seen,0)]
 check((linked[act>0]>=0).all(),'Unrecognized donor')
 return np.where(act>0,linked,0),mix
def interleave(a,b):
 # Prior and conditional discoveries alternate. The conditional list has
 # priority and crossover discoveries may be nominated only once.
 n=len(a)
 x=np.stack([a,b],axis=2).reshape(n,-1)
 i=np.argsort(x,axis=1,kind='stable')
 valid=np.ones(x.shape,bool);valid[:,1:]=np.diff(take(x,i),axis=1)>0
 j=np.sort(np.where(valid,i,x.shape[1]),axis=1)[:,:24]
 return take(x,j)
def tally(a,index,mass):
 weights=mass[:,:,None]/np.arange(1.,25.)[None,None,:]**.82
 return aggregate(a[index,:24],weights,len(index),24)
def ballots(route,ids,v,keys=VOTE_KEYS):
 check(set(keys).issubset(set(VOTE_KEYS))and len(keys)==len(set(keys)),'Ballots')
 d=route.unlinked
 driver,mass=donor_mix(route,ids,v)
 n=len(ids)
 result={k:np.empty((n,24),'i2')for k in keys}
 check((d['prior']==d['prior'][0]).all(),'Static baseline')
 for start in range(0,n,512):
  sl=slice(start,start+512)
  bank=driver[sl];confidence=mass[sl]
  m=len(bank);idx={}
  static=np.broadcast_to(d['prior'][0,:24],(m,24))
  idx['prior']=static.copy()
  for key in ('disjoint','balanced','matched','similarity'):
   used=key in keys or(key in ('disjoint','matched')and any(k.startswith(('blend','tandem'))and k.endswith('matched')==(key=='matched')for k in keys))
   if not used:continue
   order,score=tally(d[key],bank,confidence)
   idx[key]=order
   if key not in ('disjoint','matched'):continue
   suffix=''if key=='disjoint'else'_matched'
   if 'tandem'+suffix in keys:idx['tandem'+suffix]=interleave(order,static)
   if 'blend'+suffix in keys:
    # The static vote has a fixed scale. A strong donor consensus can outrank
    # it and agreement between the two lists reinforces a nomination.
    prior=1./np.arange(1.,25.)**.75
    value=np.stack([score.astype('f8'),np.broadcast_to(.47*prior,(m,24))],axis=1)
    idx['blend'+suffix]=aggregate(np.stack([order,static],axis=1),value,m,24)[0]
  for k in keys:result[k][sl]=idx[k]
 for v0 in result.values():
  check((route.g[v0]==0).all()and(np.diff(np.sort(v0,axis=1),axis=1)>0).all(),'Invalid unlinked vote')
 return result
def save_slots(base,x,g,pool,method):
 ix,magnitude,positive,hit,confidence=x
 role=g==0
 on=role[base]
 position=on.cumsum(1)
 n=len(base)
 fixed=np.ones(n,int);size=3
 gate=np.ones(n,bool)
 if method=='two':fixed+=1
 elif method=='one':size=1
 elif method=='tail':fixed=np.maximum(1,on.sum(1)-2);size=2
 elif method in ('steady','reserve','focus'):
  check(hit is not None,'Context estimates')
  fixed=np.maximum(1,np.where(on&(hit>.016),position,0).max(1))
  gate=confidence<=.16
  if method=='reserve':fixed=np.maximum(fixed,on.sum(1)-2);size=2
  if method=='focus':gate&=(magnitude>.15)&(positive>.50)
 elif method!='first':raise ValueError('Unknown policy')
 eligible=_filtered(base,pool,np.broadcast_to(gate[:,None],pool.shape))
 result=keep_positions(base,~role,eligible,fixed,size)
 check(np.array_equal(result[~on],base[~on])and np.array_equal(g[base],g[result]),'Unlinked slots')
 return result
def independent(route,base,chemical_ids,features,union_ids=None,c=None,*,linked=('report','eligible'),unlinked=('blend','steady')):
 """A compact overlay. A historical-only call never supplies union_ids or c."""
 check(isinstance(route,PartnerRoles),'Partner seats')
 p,i,v,u,w=[np.asarray(t)if t is not None else None for t in (base,chemical_ids,features,union_ids,c)]
 x=route.inputs(p,i,v,u,w)
 out=p.astype('i4')
 if linked is not None:
  out=route.place(p,x,1,*linked)
 if unlinked is not None:
  rule,method=unlinked
  roster=ballots(route,i,v,(rule,))[rule]
  altered=save_slots(p,x,route.g,roster,method)
  out=np.where(route.g[p]==0,altered,out)
 _top(out,route.known)
 check(np.array_equal(route.g[p],route.g[out])and np.array_equal(out[route.known[p]],p[route.known[p]]),'Direct role')
 return out.astype('i4')
