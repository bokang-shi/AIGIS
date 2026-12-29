"""Query-local history-only competition. Uses no labels, cohorts, identifiers, dates or outcomes."""
import numpy as np
import union_core as live
NAMES=('direct','legacy','agreement','opening','rare','confirmed','placebo','conflict','guarded')
PRICES=(-1.,-.5,0.,.5,1.)
def prior(site_counts,cover_standard_counts):
 # Count appearances among the first 32 historical nominations per method.
 for v in (site_counts,cover_standard_counts):
  live.insist(v.shape==(20429,)and v.min()>=0 and v.max()<=16384 and np.all(v==np.rint(v))and v.sum()==16384*32,'wrong historical counts')
 return np.clip((7.-np.log1p(site_counts.astype('f8')+cover_standard_counts))/3.,0.,1.)
def challenge(known,compatible,p,background):
 c=live.design(known,compatible,p)
 n=len(c['ids'])
 base,adjusted,preserved=(p[k]for k in ('base','prior','protected'))
 for arr in (base,adjusted,preserved):
  live.insist(arr.shape==(n,10),'body')
  live.check_ids(arr,n,np.ones(20429,bool))
 live.insist((known[preserved].all(1)|(adjusted==preserved).all(1)).all(),'protected role mismatch')
 live.insist(background.shape==(20429,)and np.all((background>=0)&(background<=1)),'wrong reference')
 queue=c['queue']
 lead=(base[:,0]==adjusted[:,0])&~known[base[:,0]]
 pos=live.first_rank(live.match(queue,base))
 ext=live.first_rank(live.match(queue,adjusted))
 protected=(~known[preserved])
 open0=.54*(~known[adjusted[:,0]])+.46*protected[:,0]
 pair=(pos*ext)**.5
 common=lead[:,None]*(queue==base[:,:1])
 rare=background[queue]
 first=rare[:,0];flag=first>0
 # Confidence of the same body as in the previous design.
 e=c['exposure']
 history=c['source']['historical']
 score=.76*c['source']['reference']+.24*history
 neutral=score/c['spread']**.5
 clear=(~protected.any(1)).astype('f8')
 first_proof=(c['r']['supplement'][:,0]==1)&c['covered'][:,0]
 header=first_proof*live.logistic(p['response'][:,0]-.69)*live.logistic(p['priority'][:,0]+2.)
 supported=neutral+.58*header+.18*c['agreement']+.43*clear
 transfer=1.35*pair+.55*common
 # The two historical heads matter more than an uncorroborated low confidence.
 support={
 'direct':(supported,np.zeros_like(pair)),
 'legacy':(2.1*e,6.*common),
 'agreement':(neutral,2.9*pair),
 'opening':(supported,3.1*pair+1.4*common),
 'rare':(supported,transfer+.64*common+1.6*rare*pair+.79*pair*(rare>0)),
 'confirmed':(supported,transfer+.78*pair*rare+.66*common+.71*pair*open0[:,None]+.62*pair*(rare>0)),
 'placebo':(supported,transfer+.64*common+1.6*(1.-rare)*pair+.79*pair*(rare==0)),
 'conflict':(neutral+.37*clear,transfer+1.1*common+pair*rare-.62*common*header[:,None]),
 'guarded':(supported+.56*header,transfer+.71*common+2.5*pair*rare+.96*pair*(rare>0))}
 return c,support
def price(body,odds,cost):
 # Rank-specific confidence competes at the common ten-place budget. The
 # admitted members of either role remain a prefix, including under ties.
 lead,booster=odds
 addresses,raw=body
 D=raw[:,:10]+lead[:,None]-np.log(2.)*cost
 U=np.minimum.accumulate(raw[:,10:]+booster,axis=1)
 key=np.column_stack((D,U))
 slots=np.argsort(-key,axis=1,kind='stable')[:,:10]
 return live.take(addresses,slots)
def forecast(known,compatible,inputs,background,*,rule='confirmed',cost=0.,body='combined'):
 live.insist(rule in NAMES and body in live.BODY and np.isfinite(cost),'bad protocol')
 c,odds=challenge(known,compatible,inputs,background)
 selection=price(live.ranked(c,body),odds[rule],cost)
 return live.take(np.column_stack((c['ids'],c['queue'])),selection)
def run(c,odds):
 body=live.ranked(c,'combined')
 for name,pair in odds.items():
  for k in PRICES:yield name+'_'+str(k),price(body,pair,k)
 for alt in ('free','refine','no_strict','no_temporal','unadjusted','strict'):
  route=live.ranked(c,alt)
  for key in ('opening','confirmed','rare'):
   yield key+'__'+alt,price(route,odds[key],0.)

