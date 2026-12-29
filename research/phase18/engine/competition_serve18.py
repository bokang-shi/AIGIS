"""Per-query competitive allocation between two disjoint receptor distributions.

Raw scores are relative log mass within each branch. The gate is a log odds.
Each direct and first-study list is exact through k. Merging two lists of k
members suffices for the exact joint k, including ties using branch order.
"""
import torch
from torch.nn import functional as F
import numpy as np
def best(x,k):
 value,ix=x.topk(k+1,dim=1)
 same=value[:,k]==value[:,k-1]
 ids=ix[:,:k].sort(1).values
 ids=ids.gather(1,x.gather(1,ids).argsort(dim=1,descending=True,stable=True))
 if same.any():
  ids[same]=x[same].argsort(dim=1,descending=True,stable=True)[:,:k]
 return ids
def lists(x,y,ids,k):
 r=x.log_softmax(1)
 a=(x+F.logsigmoid(y)).log_softmax(1)
 # Margin over the distribution of measured signs, in log space.
 p=(r+F.logsigmoid(y)).logsumexp(1)
 out={'prior':p}
 for label,z in [('event',r),('active',a)]:
  idx=best(z,k)
  out[label+'_ids']=ids[idx].short()
  out[label+'_values']=z.gather(1,idx)
  out[label+'_response']=y.gather(1,idx)
 return out
def solution(g,z,mode,k=10):
 x,y,risk,u,v=z
 # The incidence arm is trained without a response loss. Exclude
 # random unused sign logits from the application of that arm.
 if mode=='incidence':
  y=torch.zeros_like(y);v=torch.zeros_like(v)
  risk=risk.clone();risk[:,[1,2,4,5]]=0.
 out={'risk':risk}
 for pref,pair,ids in [('direct',(x,y),g.donor),('first',(u,v),g.target)]:
  if pair[0]is not None:out.update({pref+'_'+l:w for l,w in lists(*pair,ids,k).items()})
 return out
def concatenate(segments):
 return {k:np.concatenate([p[k]for p in segments])for k in segments[0]}
def pack(d):
 return {k:t.detach().cpu().numpy()for k,t in d.items()}
def sigmoid(x):return np.exp(-np.logaddexp(0,-x))
def routes(z):
 # The response and report branches predict presence, not multiplicity.
 r=z['risk']
 event=r[:,0]
 positive=np.logaddexp(0.,-r[:,2])-np.logaddexp(0.,-r[:,1])
 only=r[:,3]
 return dict(report=event,positive=positive,first_only=only,admission=.50*event+.25*positive+.25*only,
    weighted=event+z.get('first_prior',0.)-z['direct_prior'])
def combine(z,offset,mode='active',k=10):
 keys=[g+'_'+mode+'_'for g in ('direct','first')]
 pos=np.concatenate([z[key+'ids']for key in keys],axis=1)
 s=np.concatenate([z[keys[0]+'values'],z[keys[1]+'values']+offset[:,None]],axis=1)
 loc=np.argsort(-s,axis=1,kind='stable')[:,:k]
 return np.take_along_axis(pos,loc,axis=1)
def outcomes(z,incidence=False):
 yield 'direct_report',z['direct_event_ids'][:,:10]
 if not incidence:yield 'direct',z['direct_active_ids'][:,:10]
 if 'first_event_ids'not in z:return
 yield 'first_report',z['first_event_ids'][:,:10]
 if not incidence:yield 'first',z['first_active_ids'][:,:10]
 q=routes(z)
 yield 'reported',combine(z,q['report'],'event')
 if incidence:return
 yield 'conditional',combine(z,q['weighted'])
 yield 'total_active',combine(z,q['positive'])
 yield 'shared',combine(z,q['admission'])
 # Prespecified stress test of admission odds rather than thresholds fitted
 # to the later benchmark. The largest stress multiplies the inferred odds by exp(6).
 for odds in (2,4,6):
  yield 'discovery_'+str(odds),combine(z,q['admission']+odds)

