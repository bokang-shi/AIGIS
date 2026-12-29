"""Evidence-dependent ordering for 12 direct and 12 transfer nominees.

Inputs are model outputs. The API never uses an outcome, query identifier,
fixed-axis index, benchmark identity or other queries. All ranks are ordinal.
"""
import numpy as np
from collections import OrderedDict
PARAMS=('offset','weak_d','weak_t','decay_d','decay_t','chemistry','reliability','conditional',
        'unknown_scale','high','cost','cap','reserve')
def spec(offset=.0,weak_d=1.,weak_t=.7,decay_d=.15,decay_t=.41,chemistry=.8,reliability=.75,
         conditional=.58,unknown_scale=1.,high=.2,cost=.17,cap=5,reserve=1):
 s=locals().copy();assert tuple(s)==PARAMS;return s
REFERENCE=OrderedDict([
 ('joint_evidence',spec(offset=.25)),
 ('light_transfer',spec(offset=-1.,cap=2,cost=.06,high=.035,reserve=2)),
 ('wide_transfer',spec(offset=.85,high=.34,cap=8,cost=.50)),
 ('rank_neutral',spec(offset=.25,weak_d=.2,weak_t=.2,decay_t=.1,chemistry=0.,cap=8,reserve=0)),
 ('transfer_selective',spec(offset=.71,weak_d=1.8,weak_t=2.,chemistry=.45,cap=7,reserve=0)),
 ('no_risk_cost',spec(offset=.53,weak_d=0.,weak_t=0.,conditional=1.,chemistry=1.,cap=8,reserve=0)),
 ('rank_chemistry',spec(offset=.53,weak_d=.6,weak_t=.5,chemistry=4.,reliability=1.25,cap=6)),
 ('sign_chemistry',spec(offset=.35,weak_d=2.7,weak_t=1.2,chemistry=2.7,reliability=1.4,cap=5)),
 ('strong_chemistry',spec(offset=.44,weak_d=.65,weak_t=.5,chemistry=10.,reliability=1.3,cap=5)),
 ('chronology',spec(offset=.85,weak_d=.1,weak_t=.4,chemistry=6.5,decay_t=.23,unknown_scale=.8,cap=4)),
 ('protect_unknown',spec(offset=.5,weak_d=1.,weak_t=.7,decay_t=1.5,chemistry=3.5,cap=6)),
])
def context(ids,sharp,combined):
 ids=np.asarray(ids);assert ids.shape[1:]==(2,12)
 def position(z):
  match=ids[:,0,:,None]==z[:,None,:]
  return (match*np.arange(1,1+z.shape[1])**(-.6)).sum(-1)
 return (.70*position(combined)+.30*position(sharp)).astype('f')
def prepare(scores,chem):
 obs,sign,recovered=np.moveaxis(np.asarray(scores),-1,0).astype('d')
 assert obs.shape[1:]==(2,12) and chem.shape==obs[:,0].shape
 assert np.isfinite(obs+sign+recovered).all() and np.all((sign>=0)&(sign<=1))
 mass=np.stack([obs*sign,recovered,obs*(1-sign),np.maximum(obs-recovered,0.)],3)
 return mass,chem
def build(mass,chem,config):
 c=config;w=c['conditional']
 p=w*mass[:,:,:,0]+(1.-w)*mass[:,:,:,1]
 penalty=w*mass[:,:,:,2]+(1.-w)*mass[:,:,:,3]
 ratio=penalty/(.003+p+penalty)
 pos=np.log(np.arange(1.,13.))
 v=np.log(p+.00004)
 direct=v[:,0]-c['weak_d']*ratio[:,0]-c['decay_d']*pos
 # Rank-only chemical support sharpens known ordering. Subtract the maximum
 # shift so that a chemistry rank alone cannot suppress transfer.
 chem_vote=chem.astype('d')
 direct+=c['chemistry']*chem_vote
 direct-=(direct.max(1)-(v[:,0]-c['weak_d']*ratio[:,0]-c['decay_d']*pos).max(1))[:,None]
 belief=p[:,0].max(1)
 unsupported=c['unknown_scale']*(v[:,1]+4.)-4.-c['weak_t']*ratio[:,1]-c['decay_t']*pos
 unsupported+=(c['offset']-c['reliability']*np.minimum(2.,belief*3.))[:,None]
 return np.stack([direct,unsupported],1),p
def select(mass,chem,config):
 priority,positive=build(mass,chem,config)
 n=len(mass);c=config
 # Stable first occurrence. Offer at most cap transfer candidates. Further
 # restrict by summed cross-fitted direct mass that would be displaced.
 side=np.argsort(-priority,axis=-1,kind='stable')
 direct=side[:,0,:10]
 estimate=np.take_along_axis(positive[:,0],direct,axis=1)
 budget=(np.cumsum(estimate[:,::-1],axis=1)<=c['cost']+1e-9).sum(1)
 cap=np.minimum(int(c['cap']),budget)
 reserved=np.minimum(int(c['reserve']),(estimate>=c['high']).cumprod(1).sum(1))
 cap=np.minimum(cap,10-reserved)
 ix=np.arange(n)[:,None]
 priority[ix,1,side[:,1]]=np.where(np.arange(12)[None,:]<cap[:,None],priority[ix,1,side[:,1]],-np.inf)
 priority[ix,0,direct]=np.where(np.arange(10)[None,:]<reserved[:,None],100000.-np.arange(10),priority[ix,0,direct])
 return np.argsort(-priority.reshape(n,24),axis=1,kind='stable')[:,:10]
def predict(ids,scores,sharp,combined,config):
 assert ids.shape[1:]==(2,12)
 x=prepare(scores,context(ids,sharp,combined))
 return np.take_along_axis(ids.reshape(len(ids),24),select(*x,config),axis=1)
def rerank_only(prior,ids,scores,sharp,combined,config,supported,replace_known=False):
 # Formal control. Retain every position assigned to the direct group.
 chem=context(ids,sharp,combined);raw,_=build(*prepare(scores,chem),config)
 rows=np.take_along_axis(ids,np.argsort(-raw,axis=2,kind='stable'),axis=2)
 assert supported.dtype==bool and supported[ids[:,0]].all()and not supported[ids[:,1]].any()
 transfer=~supported[prior]
 hold=np.take_along_axis(rows[:,1],(transfer.cumsum(1)-1).clip(0),axis=1)
 direct=(np.take_along_axis(rows[:,0],((~transfer).cumsum(1)-1).clip(0),axis=1)if replace_known else prior)
 return np.where(transfer,hold,direct)
