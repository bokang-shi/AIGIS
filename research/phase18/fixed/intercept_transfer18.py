"""Independent Prediction interventions from fixed role logits.

The incumbent preserves the placement and membership of unmodelled addresses.
Do not use this module to infer the total contribution of biological evidence.
"""
import numpy as np
from scipy.special import log_expit
from intercept_policy18 import posterior_order,direct
from intercept_basis18 import TASKS,ROUTES

def link(c):
 assert c.shape[-1]==len(TASKS)
 return {k:c[...,j]for j,k in enumerate(TASKS)}
def logprob(s):
 return log_expit(s['report'])+log_expit(s['sign'])
def differences(new,old):
 register=log_expit(new['report'])-log_expit(old['report'])
 sign=log_expit(new['sign'])-log_expit(old['sign'])
 joint=register+sign
 np.testing.assert_allclose(joint,logprob(new)-logprob(old),atol=1.e-12,rtol=1.e-12)
 proposal={'sign':sign,'report':register,'joint':joint}
 for key in ('duel','selection','choice','mass'):
  if key in old:proposal[key]=new[key]-old[key]
 return proposal
def ranked(ids,top,raw,frozen):
 # Contributions are substituted at their fitted scale. Each transfer is
 # paired against a zero change to verify recovery of the same displayed ten.
 frames={key:link(data)for key,data in raw.items()}
 methods={};p=frames['anchor'];prior=logprob(p)
 for offer in (True,False):
  np.testing.assert_array_equal(posterior_order(ids,top,prior,prior*0.,offer),top)
 for label in ('anchor','all','rotate','balance'):
  current=frames[label]
  for task in ('joint','choice'):
   logits=logprob(current)if task=='joint'else current[task]
   methods[label+'__direct_'+task]=direct(ids,logits)
 # Swap reporting and conditional assumptions separately at the native
 # operating point. These are modifications of the final occupied slots.
 for label in ('anchor','all','rotate','balance'):
  gains=differences(frames[label],frozen)
  for name in ('sign','report','joint'):
   for mode,offer in [('order',False),('new',True)]:
    methods[label+'__native_'+mode+'_'+name]=posterior_order(ids,top,logprob(frozen),gains[name],offer)
 # The same feature design, split and objective on both sides. This
 # intervention specifically transfers information beyond the core curves.
 for label in ('response','chemistry','placebo','ordinary','omission','context_paper','all','rotate','balance'):
  relative=differences(frames[label],p)
  allowed=('sign','report','joint','duel','selection','choice','mass')if label in ('all','rotate','balance')else ('sign','joint')
  for task in allowed:
   current=p[task]if task in ('selection','choice')else log_expit(p['mass'])if task=='mass'else prior
   methods[label+'__role_order_'+task]=posterior_order(ids,top,current,relative[task])
   if label in ('all','rotate','balance')and task in ('sign','joint','choice','mass'):
    methods[label+'__role_new_'+task]=posterior_order(ids,top,current,relative[task],True)
 assert len(methods)==77
 return methods
def fixture():
 rng=np.random.default_rng(203)
 q=32;ids=np.vstack([rng.choice(33,18,replace=False)for j in range(q)]).astype('i2')
 top=np.vstack([rng.choice(33,10,replace=False)for j in range(q)]).astype('i2')
 raw={k:rng.normal(size=(q,18,len(TASKS)))for k in ROUTES}
 frozen={k:rng.normal(size=(q,18))for k in ('report','sign')}
 ref=ranked(ids,top,raw,frozen)
 i=np.array([2,0,9,28,2,16]);rev=ranked(ids[i],top[i],{k:v[i]for k,v in raw.items()},{k:v[i]for k,v in frozen.items()})
 operator=ranked(ids,top,dict.fromkeys(ROUTES,raw['anchor']),link(raw['anchor']))
 for k,rank in ref.items():
  np.testing.assert_array_equal(rev[k],rank[i])
  if 'direct'not in k:np.testing.assert_array_equal(operator[k],top)
 print(len(ref),'actions verified under reordered queries, repeats and null substitution')
if __name__=='__main__':fixture()
