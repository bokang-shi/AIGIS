"""Matched 2 x 2 held feature contrasts for supported hypotheses.

All four fitted components use historical labels only. A missing reply in
the historical bank does not acquire an active or weak interpretation.
"""
import numpy as np
from joint_panel_evidence18 import assemble,gather
from joint_panel_policy18 import need
HEAD=('without','credit','isolated','activity')
FACTORS=('local_local','local_peer','peer_local','peer_peer')
def process(model,bank,ix,peers,weight):
 columns,x=assemble(bank,ix,peers[ix],weight[ix])
 n,k,_=x.shape
 need(k==112,'Direct offer width')
 raw={}
 reduced=None
 for tag in HEAD:
  predictor=model.boosters[tag]
  if tag in ('without','isolated'):
   fields=[h for h in columns if not h.startswith('peer_')]
   if reduced is None:reduced=np.ascontiguousarray(x[:,:,[columns.index(v)for v in fields]])
   u=reduced
  else:fields=list(columns);u=x
  need(fields==predictor.feature_name(),'Matched feature names')
  values=predictor.predict(u.reshape(n*k,-1),num_threads=model.nthreads,raw_score=True)
  need(np.isfinite(values).all(),'Nonfinite direct evidence')
  raw[tag]=values.reshape(n,k).astype('f')
 return raw
def score(values):
 f=lambda x:-np.logaddexp(0.,-x)
 return {**values,
   'local_local':values['without']+.26*f(values['isolated']),
   'local_peer':values['without']+.26*f(values['activity']),
   'peer_local':values['credit']+.26*f(values['isolated']),
   'peer_peer':values['credit']+.26*f(values['activity'])}
def orders(known,anchor,ids,raw):
 """Compare the same direct field sets on identical members and the same 112 slots."""
 n=len(anchor);valid=known[anchor]
 need(ids.shape==(n,112)and known[ids].all()and anchor.shape==(n,10),'Mismatched role')
 match=(anchor[:,:,None]==ids[:,None,:])
 present=match.any(2)
 need(not (present&~valid).any(),'Unknown in supported gallery')
 prior=match.argmax(2)
 rank=np.arange(10)[None,:]
 placed=valid.cumsum(1)-1
 candidate=score(raw)
 result={};diagnostic={}
 top={}
 for key in ('without','credit',*FACTORS):
  v=candidate[key]
  leading=np.argsort(-v,axis=1,kind='stable')[:,:12]
  hypothesis=gather(ids,leading)
  top[key]=hypothesis
  available=valid&present
  restricted=np.where(available,gather(v,prior),-np.inf)
  current=gather(anchor,np.argsort(-restricted,axis=1,kind='stable'))
  old=gather(current,(available.cumsum(1)-1).clip(0))
  lock=np.where(available,old,anchor)
  full=np.where(valid,gather(hypothesis,placed.clip(0)),anchor)
  need(np.array_equal(np.sort(anchor,axis=1),np.sort(lock,axis=1)),'Actual membership shift')
  result['members_'+key]=lock
  result['roles_'+key]=full
  diagnostic['offer_'+key]=hypothesis
 own=top['local_local'][:,0];peer=top['peer_peer'][:,0]
 def promote(offer,permit):
  # Move through supported slots only. Preserve the membership and all
  # transfer identities and positions, regardless of head confidence.
  member=(anchor==offer[:,None])&valid
  first=valid.argmax(1)
  want=member.argmax(1)
  skip=member.any(1)&permit&(want>first)
  previous=np.maximum.accumulate(np.where(valid,rank,0),axis=1)
  step=np.roll(previous,1,axis=1)
  shift=(rank<=want[:,None])&(rank>first[:,None])&valid
  switched=np.where(shift,gather(anchor,step),anchor)
  switched[np.arange(len(anchor)),first]=offer
  x=np.where(skip[:,None],switched,anchor)
  need(np.array_equal(np.sort(x,axis=1),np.sort(anchor,axis=1)),'Promoted outside top ten')
  return x
 def signal(label,proposal):
  choose=(ids==proposal[:,None]).argmax(1)
  return candidate[label][np.arange(n),choose]
 signed=signal('activity',peer);separate=signal('isolated',peer)
 weight=signal('credit',peer);vote=signal('without',peer)
 current=gather(anchor,valid.argmax(1)[:,None])[:,0]
 best=signal('activity',current);second=signal('isolated',current)
 complete=present[np.arange(n),valid.argmax(1)]
 early=complete&(signed>best)&(separate>second)&(weight>0.)
 secure=(signed>.8)&(weight>0.)&(peer==top['credit'][:,0])
 result.update(corroborated=promote(peer,secure&(peer==own)),sign=promote(peer,early),
  common=promote(peer,(peer==own)&(signed>0.)&(separate>0.)&(weight>-.4)&(vote>-.4)),
  witness=promote(peer,(peer==top['peer_local'][:,0])&early),conditional=promote(peer,secure))
 for k,x in result.items():
  need(np.array_equal(x[~valid],anchor[~valid])and np.array_equal(known[x],valid),'Changed unsupported position '+k)
  need((np.diff(np.sort(x,axis=1),axis=1)>0).all(),'Repeated target')
 return result,diagnostic
