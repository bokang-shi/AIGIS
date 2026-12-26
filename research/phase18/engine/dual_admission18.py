"""One-slot competition between raw and history-regularized structural lists.
The missing offer must come from the historical model output for this query.
No target index, study, test-set frequency, or ligand-neighbour graph is used.
"""
import numpy as np
from metric_policy18 import exchange,top
def weave(raw,shadow,known,body,cap,prefer=True):
 current=exchange(raw,known,body)
 proposal=exchange(shadow,known,body)
 # Only unseen-in-training receptors can acquire the additional position.
 changed=(~known[proposal])&(proposal!=current)
 priority=np.arange(10)[None,:]
 previous=(current[:,None]==proposal[:,:,None])&(priority[:,None,:]<=priority[:,:,None])
 possible=changed&~previous.any(2)
 row=np.arange(len(body));chosen=possible.argmax(1)
 old=proposal[row,chosen]
 slot=np.where(possible.any(1),chosen,10)
 def attempt(position,candidate=old,mask=None):
  a=np.where(slot!=10,position,10)
  if mask is not None:a=np.where(mask,a,10)
  # One insertion, stable deduplication and a hard ten-target cap.
  v=np.where(priority==a[:,None],candidate[:,None],-1)
  return top(np.stack([v,current],2).reshape(len(body),20))
 yield 'original',current
 yield 'prior',proposal
 yield 'natural',attempt(slot)
 yield 'patient',attempt(np.maximum(5,slot))
 yield 'leading',attempt(np.where(known[current[:,0]],2,1))
 yield 'rescue',attempt(np.where(known[current[:,0]],4,2),mask=slot<=6)
 yield 'preserve',attempt(np.maximum(1,slot),mask=slot<=5)
 # A lead from the empirical stream remains ahead of the additional candidate.
 fallback=attempt(np.maximum(2,slot))
 yield 'conditional',np.where((cap>1.10)[:,None],body,fallback)
 if not prefer:return
 for mode,ranking in [('raw',current),('add',attempt(np.maximum(1,slot))),('conserve',fallback),('bold',attempt(np.where(known[current[:,0]],2,1)))]:
  first=known[ranking[:,0]]
  protect=top(np.column_stack((body[:,:1],ranking)))
  # Confidence can protect one leading direct prediction without suppressing
  # the deep unsupported search across the rest of the query.
  keep_lead=np.where(((cap>.15)&~first)[:,None],protect,ranking)
  yield mode+'_balanced',np.where((cap>1.2)[:,None],body,keep_lead)
  yield mode+'_guarded',np.where((cap>.90)[:,None],body,ranking)
  yield mode+'_reserve',np.where((cap>-.50)[:,None],protect,ranking)
def run(raw,prior,known,ids,valid,pred,query,bodies):
 support=.55*query[:,0]+.25*np.where(valid,pred[:,:,3],-1.e5).max(1)+.20*(query[:,1]-1.)
 for label,body in bodies.items():
  for rule,out in weave(raw,prior,known,body,support):yield label+'_'+rule,out
