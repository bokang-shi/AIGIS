"""Independent compatibility rules for the direct and extended receptor pools.
Predict from the current molecule only, with no batch normalization at inference.
"""
import numpy as np
from metric_policy18 import exchange,top
def take(x,loc):return np.take_along_axis(x,loc,axis=1)
def order(ids,score,valid=None,fallback=None):
 if valid is None:valid=np.ones_like(ids,bool)
 assert score.shape==ids.shape and np.isfinite(score).all()
 j=np.argsort(-np.where(valid,score,-1.e6),axis=1,kind='stable')[:,:10]
 y=np.where(take(valid,j),take(ids,j),-1)
 if y.min()<0:
  if fallback is None:raise ValueError('Incomplete candidate set')
  y=top(np.column_stack((y,fallback)))
 return y
def ranks(near,alternate,alpha=.47):
 # Score every distinct candidate by rank mass, preserving the established
 # list in exact ties. Each row is independent.
 out=np.empty_like(near)
 for i in range(0,len(near),640):
  sl=slice(i,i+640)
  a,b=near[sl],alternate[sl]
  ids=np.column_stack((a,b))
  ok=(ids>=0)&~np.tril(ids[:,:,None]==ids[:,None,:],k=-1).any(2)
  score=np.zeros_like(ids,dtype='f')
  for weight,x in [(1.-alpha,a),(alpha,b)]:
   rank=(x>=0).cumsum(1)
   score+=((ids[:,:,None]==x[:,None,:])*np.where(x>=0,weight/(rank+.7),0.)[:,None,:]).sum(2)
  out[sl]=order(ids,score,ok)
 return out
def condition(h):
 # Positive sign and continuous amount are measured-only quantities.
 z=h.astype('f',copy=False)
 return z[...,2]+.30*z[...,5]
def penalize(x):return np.logaddexp(0.,-x)
def tariff(h):
 return .78*penalize(condition(h))+.25*penalize(-h[...,4])
def priorities(h):
 h=h.astype('f',copy=False)
 rank,seen,sign,active,weak,continuous,local=h.transpose(2,0,1)
 # Rank logits are free up to a query-wide additive constant.
 return dict(recovery=active,ranking=rank,measured=seen-.8*penalize(condition(h)),
     balanced=.43*active+.30*rank+.27*seen-.42*tariff(h),
     selective=.65*active+.25*seen+.1*rank-1.35*tariff(h))
def controller(h,group,base):
 # Admission depends on cross-role evidence, then on support for the
 # leading active. There is no per-receptor table of allowed winners.
 return .48*group[:,0]+.35*np.where(base,h[...,3],-1.e4).max(1)+.17*group[:,1]
def alternatives(ids,base,h,group,near,native=False):
 scores=priorities(h)
 use=base if native else None
 out={k:order(ids,x,use,near)for k,x in scores.items()}
 if native:return out
 out['same_pool']=order(ids,scores['balanced'],base,near)
 # Ensure expanded proteins can win against the primary competition
 # without relying only on a query-wide prior for their low incidence.
 sig=condition(h);pre=scores['balanced']
 q=group[:,1,None]-.25*group[:,3,None]
 out['boost']=order(ids,pre+np.where(base,0.,(1.6+.28*q).clip(.0,1.95)))
 out['agreement']=ranks(near,out['balanced'])
 out['response']=ranks(near,out['selective'])
 return out
def trees(ids,base,data,near):
 # Active-retrieval and propensity use all observed events and a weighted
 # background. The sign and quantity models are fitted only on measurements.
 r=data['retrieval'];x=data['exposure'];s=data['sign']
 v=.68*r+.32*x
 z=.53*r+.47*x-.63*penalize(s+.45*data['potency'])
 score={'active':r,'boosted_rank':data['rank'],'exposure':x,'rare':data['rare'],'surface':data['broad'],
    'balance':z,'native':data['direct'],'sign':v-1.25*penalize(s),
    'shuffle':v-1.25*penalize(data['shuffle']),'null':v,
    'sensitive':v-1.25*penalize(s+.54*data['potency'])}
 lists={k:order(ids,x,base if k=='native'else None,near)for k,x in score.items()}
 lists['ensemble']=ranks(lists['balance'],lists['boosted_rank'],.32)
 lists['prior']=ranks(near,lists['balance'],.55)
 return lists
def fusion(ids,base,h,group,near,tree=None,series=None):
 score=priorities(h);s=condition(h);p=score['balanced']
 if tree is not None:
  v=.58*tree['retrieval']+.42*tree['exposure']
  p=.57*p+.43*v
  s=.50*s+.50*(tree['sign']+.38*tree['potency'])
 balanced=order(ids,p-.35*penalize(s))
 active=order(ids,p+.08*penalize(s))
 selective=order(ids,p-1.45*penalize(s)-.28*penalize(-h[...,4]))
 out=dict(balanced=balanced,active=active,selective=selective,main=ranks(near,balanced,.57),
     guard=ranks(near,selective,.62))
 if series is not None:
  out.update(handoff=ranks(series,balanced,.50),sparing=ranks(series,selective,.45))
 return out
def allocate(a,known,body,confidence):
 # Keep every unfamiliar slot. Separate alternatives allow the known
 # classifier to shield the head while keeping lower unseen offers.
 route=exchange(a,known,body)
 yield 'constant',route
 protected=top(np.column_stack((body[:,:1],route)))
 yield 'cover',np.where((confidence>1.3)[:,None],body,route)
 yield 'reserve',np.where((confidence>-.55)[:,None],protected,route)
 yield 'lead',np.where((confidence>.22)[:,None],protected,route)
