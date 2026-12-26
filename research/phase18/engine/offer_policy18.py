"""Conditional competing risks and score calibration in supported positions."""
import numpy as np
from field_policy18 import ranks,order,penalize,take
from metric_policy18 import top,exchange
def decision(ids,h,query,old,*,restrict=False):
 # Direct and extended candidates have a shared 10-position outcome.
 # A second decision combines with the existing supported panel.
 rank,exposure,sign,active,weak,px,local=h.transpose(2,0,1)
 values=(sign+.32*px)
 all_slots=np.arange(ids.shape[1])[None]
 inside=all_slots<64
 cost=penalize(values)
 suppression=penalize(-weak)
 condition=.56*active+.22*exposure+.22*rank
 score=condition-.50*cost-.14*suppression
 selective=condition-1.45*cost-.44*suppression
 assert np.isfinite(h).all()
 valid=np.broadcast_to(inside,ids.shape)if restrict else np.ones_like(ids,bool)
 def sort(x):return order(ids,x,valid)
 via=old['registered'];ref=old['strict_restricted']
 out={'recovery':sort(active),'rank':sort(rank),'forecast':sort(exposure-.56*cost),
  'balanced':sort(score),'specific':sort(selective),'existing':order(ids,score,np.broadcast_to(inside,ids.shape))}
 if not restrict:
  # Response can protect an established call against a plausible but
  # weak newcomer. A separate arm gives more weight to the extended pool.
  expansion=(.19*query[:,2]-.08*query[:,5]).clip(-1.,1.)[:,None]
  out['confident']=sort(score+np.where(inside,0.,1.45+expansion))
  out['tight']=sort(selective+np.where(inside,0.,.80-1.2*cost))
 out['main']=ranks(ref,out['balanced'],.64)
 out['handoff']=ranks(via,out['balanced'],.55)
 out['guard']=ranks(via,out['specific'],.56)
 if 'bridge'in old:
  bridge=old['bridge']
  out['refine']=ranks(bridge,out['balanced'],.48)
  out['sparing']=ranks(bridge,out['specific'],.5)
 # Estimate the chance of a known hit using each distinct bank,
 # avoiding softmax probabilities summed over differently sized pools.
 g=query[:,:3]
 coverage=.63*np.logaddexp.reduce(g,axis=1)+.37*np.where(valid,active,-1.e4).max(1)
 return out,coverage
def positions(orders,known,body,coverage):
 # One course can hold all unfamiliar placements; other settings may
 # favour a strong familiar leader. No gate is panel-dependent.
 stable=exchange(orders['strict_all_base'],known,body)
 inherited=exchange(orders['strict_all_prior_sure'],known,body)
 raw=exchange(orders['strict_all_prior'],known,body)
 yield 'fixed',stable
 yield 'sure',inherited
 yield 'discovery',raw
 head=top(np.column_stack((body[:,:1],raw)))
 yield 'cover',np.where((coverage>1.20)[:,None],body,raw)
 yield 'shield',np.where((coverage>.65)[:,None],head,raw)
 yield 'priority',np.where((coverage>-.55)[:,None],head,raw)
