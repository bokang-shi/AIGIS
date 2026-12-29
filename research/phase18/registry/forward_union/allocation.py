"""Apply earlier-window utility models. No datasets, dates, labels or query groups."""
import numpy as np
import forward_features as evidence
import union_core as core
import first_core as first
import opportunity_core as prior
CANDIDATE=('reported','positive','conditional','control_sign','share','share_flat','rank_only','control_share')
PREFERENCE=('priority','direct','route','route_reduced','route_flat','route_without','route_shuffle')
BODIES=('raw','calibrated','response','exposure','opportunity','flat','rank','null_share','null_sign','uncharged',
        'weak','conservative','within','replace_first','no_protection','wide','issued')
COSTS=(-1.,-.5,0.,.5)
RULES=('original','utility','equal_role','main','without','reduced','flat','control','value_tail','direct_value')
def forecast(models,names,f):
 # X-axis hash and feature names are checked by the qualified loader.
 core.insist(f.candidate_keys==names['candidate']and f.query_keys==names['query'],'historical feature order')
 direct={};role={}
 for name in CANDIDATE:
  x=f.candidate[:,:11]if name=='rank_only'else f.candidate
  y=models[name].predict(x,num_threads=1)
  full=np.zeros_like(f.ids,dtype='f8');full[f.q,f.j]=y
  direct[name]=full
 for name in PREFERENCE:
  x=f.query[:,:f.direct_features]if name=='route_reduced'else f.query
  role[name]=models[name].predict(x,num_threads=1)
 for val in (*direct.values(),*role.values()):
  core.insist(np.all(np.isfinite(val))and np.all((val>=0)&(val<=1)),'invalid calibrated probability')
 return direct,role
def outcome(model,variant):
 seen=model['reported']
 positive=model['positive']
 conditional=model['control_sign']if variant=='null_sign'else model['conditional']
 weak=seen*(1.-conditional)
 gain=model['share']
 if variant=='response':return seen*conditional-.12*weak
 if variant=='exposure':return seen
 if variant=='opportunity':return gain
 if variant=='flat':return model['share_flat']
 if variant=='rank':return model['rank_only']
 if variant=='null_share':return model['control_share']
 if variant=='issued':return positive
 charge={'weak':.48,'uncharged':0.}.get(variant,.12)
 return .60*gain+.20*positive+.20*seen*conditional-charge*weak
def ordering(f,model,variant,slots=10):
 core.insist(variant in BODIES,'unknown rank variant')
 r=f.rank
 # Address of every currently projected historical nomination.
 order=core.match(f.original,f.ids)-1
 core.insist(order.min()>=0 and np.array_equal(core.take(f.ids,order),f.original),'unrepresented direct candidate')
 if variant=='raw':return order.astype('u1')
 available=core.take(f.exposed,order)
 offer=f.unique&f.exposed
 if variant in ('no_protection','wide'):
  available=np.ones_like(available);offer=f.unique
 if variant=='within':
  # Exact identity set for the actual supported count of each query.
  permit=np.asarray(slots).reshape(-1,1)
  available&=np.arange(10)[None,:]<permit
  offer&=(r>0)&(r<=permit)
 raw=outcome(model,variant)
 positive=raw.clip(min=0.)
 scale=positive.max(1,keepdims=True).clip(min=1.e-4)
 weight=.52 if variant=='conservative'else .28
 merit=weight*core.first_rank(r)+(1.-weight)*(positive/scale)
 if variant not in ('replace_first','wide'):
  pos=np.where(offer&(r>0),r,40).min(1)
  merit=np.where((r==pos[:,None])&(r>0),2.,merit)
 pick=np.argsort(-np.where(offer,merit,-1.),axis=1,kind='stable')
 core.insist((offer.sum(1)>=available.sum(1)).all(),'exhausted direct body')
 addr=np.where(available,core.take(pick,available.cumsum(1)-1),order)
 core.insist(core.unique_positions(core.take(f.ids,addr)).all(),'duplicate direct nomination')
 return addr.astype('u1')
def pressure(k,v,x,rates):
 raw=dict(x,base=x['strict_all_base'],prior=x['strict_all_prior'],protected=x['strict_all_prior_sure'])
 c,h,legacy=first.select(k,v,raw,rates)
 form=core.ranked(c,'combined')
 p=x['priority'].astype('f8')
 y=x['response'].astype('f8')
 w=np.exp(p-p[:,:1])*core.logistic(y-.69)*(x['supplement']>=0)
 visible=core.logistic(p[:,0]+np.log(20.))*(x['supplement'][:,0]>=0)
 value=np.clip(np.log1p(w[:,1:].sum(1))*visible-.12,-.2,.95)
 top=legacy['joint'][1];direction=legacy['direction'][1]
 lead=np.maximum(top,.58*direction)
 tail=.91+1.3*value
 return form,h,(lead,tail)
def relative(p):
 x=p.clip(.01,.99)
 return (np.log(x)-np.log1p(-x)).clip(-2.5,2.5)
def positions(base,q,rule,cost):
 core.insist(rule in RULES and np.isscalar(cost)and np.isfinite(cost),'invalid case charge')
 form,h,(lead,tail)=base
 credit=h[0];renewal=h[1]
 direct=.68*q['direct']+.32*q['priority']
 adjusted=np.log((direct+.035)/.435).clip(-2.5,1.25)
 key={'without':'route_without','reduced':'route_reduced','flat':'route_flat','control':'route_shuffle'}.get(rule,'route')
 odds=relative(q[key])
 delta=.58*odds+.42*adjusted
 if rule=='original':delta=np.zeros_like(delta)
 if rule=='utility':delta=.82*adjusted
 if rule=='equal_role':delta=.68*odds
 if rule=='value_tail':
  # When direct AP exceeds what its first position can earn alone,
  # preserve an extra fraction of the remaining direct competition.
  density=(q['direct']-q['priority']).clip(0.,.3)
  tail=tail+2.1*(density-.05)
 if rule=='direct_value':
  delta=.75*adjusted+.29*relative(q['priority'])
 return prior.layout((form,(credit+delta,renewal)),(lead,tail),cost)
def combine(f,layout,body):
 return prior.admit(layout,body)
def run(packet,models,names):
 k,m,x,rates,count=packet
 f=evidence.design(*packet)
 candidates,q=forecast(models,names,f)
 base=pressure(k,m,x,rates)
 control=positions(base,q,'original',-.5)
 slots=(control<30).sum(1)
 raw={}
 bodies={rule:ordering(f,candidates,rule,slots)for rule in BODIES}
 for name,body in bodies.items():
  raw['direct_'+name]=body
  raw['fixed_'+name]=combine(f,control,body)
 for rule in RULES:
  prices=COSTS if rule in ('original','main','without','control','utility')else (-.5,)
  for charge in prices:
   loc=positions(base,q,rule,charge)
   raw['adapt_'+rule+'_'+str(charge)]=combine(f,loc,bodies['calibrated'])
   if rule in ('main','original','without'):
    raw['order_'+rule+'_'+str(charge)]=combine(f,loc,bodies['raw'])
 return raw,candidates,q
def predict(packet,models,names,*,variant='calibrated',rule='main',cost=-.5):
 k,m,x,rates,count=packet
 f=evidence.design(*packet)
 candidates,q=forecast(models,names,f)
 base=pressure(k,m,x,rates)
 pos=positions(base,q,rule,cost)
 body=ordering(f,candidates,variant,(pos<30).sum(1))
 addr=combine(f,pos,body)
 result=core.take(np.column_stack((f.ids,x['queue'])),addr)
 return result

