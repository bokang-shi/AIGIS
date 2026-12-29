"""First nomination and tail competition with a historical agreement preference."""
import numpy as np
import union_core as old
import leader_core as leading
MODES=('none','tail','chemical','assay','opposite','joint','direction','legacy','reserve','inverted','agree','cumulative','broad')
COST=(-1.5,-1.0,-.5,0.)
def select(known,compatible,x,rates):
 c,h=leading.challenge(known,compatible,x,rates)
 r=c['r'];lead,boost=h['conflict']
 opening=x['priority'][:,0].astype('f8');response=x['response'][:,0].astype('f8')
 sa=(r['supplement'][:,0]==1).astype('f8')
 sc=.5*(r['strict'][:,0]==1)+.5*(r['specific'][:,0]==1)
 positive=old.logistic(2.*(response-.69))*old.logistic(2.*(opening+3.))
 direct=sa*positive
 rank=np.where(c['covered'][:,0],old.first_rank(r['supplement'][:,0]),.5)
 multiple=(.5*rank+.5*sc)*old.logistic(1.45*(response-.69))*old.logistic(1.45*(opening+3.))
 strong2=old.logistic(2.*(x['specific_confidence']-.48))
 absent=1.-rates[x['queue'][:,0]]
 mark=(x['base'][:,0]==x['prior'][:,0])&~known[x['base'][:,0]]
 cert=old.logistic(1.75*(opening+2.35))*old.logistic(response-.69)
 robust=np.maximum(0.,np.minimum(1.,.74*multiple+.26*strong2))
 # Cost on later unfamiliar slots alone, plus a distinct supported lead credit.
 rules={'none':(0.,0.*direct),'tail':(.86,0.*direct),
    'chemical':(.86,1.84*strong2*sc),'assay':(.86,3.2*direct),
    'opposite':(.86,3.2*sa*(1.-positive)),
    'joint':(.86,2.7*direct+.88*robust),
    'direction':(.86,3.45*multiple+.38*strong2),
    'legacy':(.86,3.2*direct+1.1*cert),
    'reserve':(1.32,3.2*direct+1.32*multiple),
    'inverted':(.86,-1.34*direct),
    'agree':(.86,3.45*multiple+1.1*strong2*sc),
    'cumulative':(.86,3.45*multiple+.92*strong2*sc+.78*cert),
    'broad':(1.32,2.85*direct+1.28*multiple+1.3*strong2*sc)}
 return c,(lead,boost),rules
def adjusted(body,credit,condition):
 slots,scores=body
 a,v=condition;z=scores.copy()
 z[:,0]+=v
 z[:,:10]=np.minimum.accumulate(z[:,:10],axis=1)
 z[:,11:]-=a
 return (slots,z),credit
def run(c,h,rules):
 body=old.ranked(c,'combined')
 for name,condition in rules.items():
  curve=adjusted(body,h,condition)
  for cost in COST:yield name+'_'+str(cost),leading.price(*curve,cost)
 for body in ('free','no_strict','no_temporal','refine','strict'):
  b=old.ranked(c,body)
  for name in ('joint','reserve','cumulative'):yield name+'__'+body,leading.price(*adjusted(b,h,rules[name]),-1.)
def forecast(known,compatible,x,rates,*,mode='joint',body='combined',cost=-1.):
 old.insist(mode in MODES and body in old.BODY and np.isfinite(cost),'bad method')
 c,s,rules=select(known,compatible,x,rates)
 candidates=old.ranked(c,body)
 idx=leading.price(*adjusted(candidates,s,rules[mode]),cost)
 return old.take(np.column_stack((c['ids'],c['queue'])),idx)

