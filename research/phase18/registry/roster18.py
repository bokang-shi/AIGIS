"""Diagnostic control with all observed/new and evidence positions fixed.

This uses roster membership solely to freeze original budgets. A measured
donor stays at its exact original rank. It is for studying mechanisms, not
for choosing a preferred population of historical targets at deployment.
"""
from receiver18 import Receiver,slots
from prior18 import Exposure
import torch
import numpy as np
POLICIES={'full_high':('full',.36),'full':('full',.18),'early':('early',.36),
          'network':('network',.18),'shuffled':('shuffled',.36)}
class Roster:
 def __init__(self,model):
  self.tensor=model.tensor;self.device=model.device
  self.group=model.group.astype(np.int64)*2+(model.legacy<0)
  self.g=self.tensor(self.group,torch.long)
  self.parts=slots.partition_indices(self.g)
  if not np.array_equal(np.unique(self.group),np.arange(5)):raise ValueError('Unexpected support or history partition')
 def positions(self,top):
  g=self.g[top]
  rank=sum((g==z)*(g==z).cumsum(1)for z in range(5))-1
  return g*top.shape[1]+rank
 def rank(self,within,position):
  inside=slots.inside_groups(within,self.parts,position.shape[1])
  return inside.gather(1,position),inside
class RosterControl(Receiver):
 """Frozen-roster measurement-prior diagnostic with no outcome access."""
 def __init__(self,bundle,molecule_bank,propensity,policy='full_high',device='cpu',**kw):
  super().__init__(bundle,molecule_bank,device=device,**kw)
  if policy not in POLICIES:raise ValueError('Unknown roster policy')
  self.policy=policy;self.exposure=Exposure(self,propensity);self.roster=Roster(self)
 def evidence(self,*args):
  ev=super().evidence(*args)
  key,factor=POLICIES[self.policy]
  ev['original_within']=ev['within']
  ev['within']=ev['within']+factor*self.scale*self.exposure.q[key]
  return ev
 def ranked(self,evidence,k):
  original,allocation,_,_=super().ranked(dict(evidence,within=evidence['original_within']),k)
  pos=self.roster.positions(original)
  top,inside=self.roster.rank(evidence['within'],pos)
  return top,allocation,pos,inside
 def predict(self,*args,**kw):
  out=super().predict(*args,**kw)
  out.update(policy=np.asarray(self.policy),propensity_sha256=np.asarray(self.exposure.sha),
     roster_group=self.roster.group[out['top']],protected=out['group']==2)
  return out
