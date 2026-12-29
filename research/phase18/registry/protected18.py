"""Preserve every supported donor and rank before reassigning unsupported positions."""
import torch
import numpy as np
from receiver18 import Receiver,slots
from prior18 import Exposure
POLICIES={
 # channel, within-group coefficient, exposure coefficient for unobserved slots,
 # fixed preference for a domain-linked recipient when other evidence is equal.
 'linked':('full',0.,0.,.30),
 'full_linked':('full',.18,0.,.30),
 'full_high_linked':('full',.36,0.,.30),
 'full_both':('full',.18,.10,0.),
 'full_high_both':('full',.36,.10,0.),
 'dated_both':('early',.18,.10,0.),
 'network_both':('network',.18,.10,0.),
 'coverage_both':('coverage',.18,.10,0.),
 'shuffled_both':('shuffled',.18,.10,0.)
}
def adjust(model,exposure,e,policy):
 if policy not in POLICIES:raise ValueError('Unsupported protected policy')
 source,a,b,c=POLICIES[policy];q=exposure.q[source]
 v=dict(e);v['original_template']=e['template']
 v['within']=e['within']+(a*model.scale)*q if a else e['within']
 v['template']=e['template']+b*q+c*(model.g==1)
 return v
@torch.inference_mode()
def protected(model,e,k):
 if type(k)!=int or not 1<=k<=512:raise ValueError('k must be an integer in 1..512')
 original,first=e['original_template'].topk(k,dim=1)
 donor=model.g[first]==2
 # Unsupported recipients compete in a common pool for positions not
 # occupied by a measured donor. The original slot values stay in order.
 alt=e['template'].masked_fill(model.g[None,:]==2,-torch.inf)
 incoming=alt.topk(k,dim=1).indices
 j=(~donor).cumsum(1)-1
 receipt=model.g[incoming.gather(1,j.clamp_min(0))]
 g=torch.where(donor,2,receipt)
 rank=sum((g==z)*(g==z).cumsum(1)for z in (0,1,2))-1
 slot=g*k+rank
 inside=slots.inside_groups(e['within'],model.parts,k)
 return inside.gather(1,slot),original,slot,inside
class ProtectedReceiver(Receiver):
 """Original measured-source order and slots are preserved for each query.

 Reordering never accesses membership of an evaluation set. The optional
 prior is held out at the receptor's sequence-group level during its fit.
 """
 def __init__(self,bundle,molecule_bank,propensity,policy,device='cpu',**kw):
  super().__init__(bundle,molecule_bank,device=device,**kw)
  if policy not in POLICIES:raise ValueError('Unknown protected receiver policy')
  self.policy=policy;self.exposure=Exposure(self,propensity)
 def evidence(self,*args):
  return adjust(self,self.exposure,super().evidence(*args),self.policy)
 def ranked(self,evidence,k):return protected(self,evidence,k)
 def predict(self,*args,**kw):
  out=super().predict(*args,**kw)
  out.update(policy=np.asarray(self.policy),propensity_sha256=np.asarray(self.exposure.sha),protected=out['group']==2)
  return out

