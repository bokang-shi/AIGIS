"""Inference from denominator-weighted singleton and pair credits, no label inputs."""
from __future__ import annotations
from dataclasses import dataclass
from itertools import combinations
from scipy.special import expit
import numpy as np
from mapdp18 import order
def take(m,k):return np.take_along_axis(m,k,axis=1)
def squared(v,k):
 i,j=np.triu_indices(k,1)
 m=np.zeros((len(v),k,k),'f')
 m[:,i,j]=v;m[:,j,i]=v
 return m
@dataclass
class Posterior:
 unit:np.ndarray
 pair:np.ndarray
 @classmethod
 def reconstruct(cls,any_credit,agreement,forward,anchor=None,share=.0):
  n,t=any_credit.shape;k=int(.5+np.sqrt(.25+2*t))
  i,j=np.triu_indices(k,1);assert len(i)==t
  # E[Y_i/D]=E[I_any/D] times P_D(i active | any). The latter is
  # estimated with training weights 1/D for every positive event.
  pair=any_credit*agreement
  oriented=np.zeros((n,k,k),'f')
  oriented[:,i,j]=pair+(any_credit-pair)*forward
  oriented[:,j,i]=pair+(any_credit-pair)*(1.-forward)
  recovered=oriented.sum(2)/(k-1)
  unit=recovered if anchor is None else (1.-share)*recovered+share*anchor
  return cls(unit,squared(pair,k))
 def restrict(self,k):
  return Posterior(self.unit[:,:k],self.pair[:,:k,:k])
 def feasible(self):
  p=self.unit
  return Posterior(p,np.minimum(self.pair,np.minimum(p[:,:,None],p[:,None,:])))
 def guarded(self,weight,risk=None):
  # Retain the fitted magnitude and place its order statistics on the
  # baseline ranks. The tiny monotone component resolves exact ties.
  u=self.unit
  scale=u.sum(1,keepdims=True).clip(1.e-5)
  reference=np.sort(u,axis=1)[:,::-1]+scale*.004/np.arange(1,u.shape[1]+1)[None,:]
  mixed=(1.-weight)*u+weight*reference
  if risk is not None:mixed=mixed*np.exp(-.7*np.clip(risk,0.,1.))
  return Posterior(mixed,self.pair)
 def optimize(self,protect=0,depth=10):
  return order(self.unit,self.pair,depth,protect=protect)
 def duo(self,locked=False):
  n,k=self.unit.shape
  i,j=np.triu_indices(k,1)
  if locked:j=j[i==0];i=i[i==0]
  best=self.pair[:,i,j].argmax(1)
  first=i[best];second=j[best]
  # Put the two selected members first, preserving their original relative order.
  pos=np.arange(k)[None,:]
  key=np.where(pos==first[:,None],-2,np.where(pos==second[:,None],-1,pos))
  return np.argsort(key,axis=1,kind='stable')[:,:10]
def reconstruct(z):
 def prob(name):return expit(z[name])
 unit=prob('unit');any_hit=prob('any_credit')
 factored=prob('coverage_given_any')*prob('both_given_coverage')
 simple=prob('joint_given_any')
 direction=prob('direction')
 joint=.35*simple+.65*factored
 raw=prob('exposure')*prob('conditional')
 g=Posterior.reconstruct(any_hit,joint,direction)
 posterior=Posterior.reconstruct(any_hit,joint,direction,unit,.52)
 return {'unit':Posterior(unit,np.zeros_like(posterior.pair)),'adjusted':posterior,
  'pair':g,'single':Posterior(g.unit,np.zeros_like(g.pair)),
  'joint_only':Posterior.reconstruct(any_hit,simple,direction,unit,.52),
  'factored':Posterior.reconstruct(any_hit,factored,direction,unit,.52),
  'legacy':Posterior.reconstruct(prob('any_response'),raw,prob('priority')),
  'legacy_simple':Posterior.reconstruct(prob('any_response'),prob('joint'),prob('priority'))}
def deploy(ids,models,risk,extended=True):
 assert ids.shape[1]==12 and np.all(ids>=0)and np.all(np.diff(np.sort(ids,1),axis=1)>0)
 for tag,model in models.items():
  for locked in (False,True):
   idx=model.restrict(10).duo(locked)
   yield tag+'_duo'+str(int(locked)),take(ids,idx)
 for tag,model in models.items():
  width=10;limit=0
  prefix=1 if tag=='legacy_simple'else 0
  idx=model.restrict(width).optimize(prefix)
  yield tag+'_open'+str(prefix),take(ids,idx)
  if tag in ('adjusted','pair','unit','legacy','factored'):
   x=model.restrict(10)
   if tag in ('adjusted','legacy'):yield tag+'_protect',take(ids,x.optimize(1))
   for lam,protect in [(.70,1),(.85,0)]:
    idx=x.guarded(lam).optimize(protect)
    yield tag+'_prior'+str(int(round(100*lam)))+'_'+str(protect),take(ids,idx)
 if not extended:return
 for tag in ['adjusted','legacy','unit']:
  x=models[tag].feasible()
  configs=[(.0,3,False),(.58,3,False),(.72,1,False)]
  if tag=='adjusted':configs.extend([(.0,0,False),(.78,0,False),(.68,1,True),(.42,4,True)])
  for lam,protect,avoid in configs:
   candidate=x.guarded(lam,risk if avoid else None)
   idx=candidate.optimize(protect)
   assert np.all(idx[:,:protect]==np.arange(protect)[None,:])
   key=tag+'_wide'+str(int(round(100*lam)))+'_'+str(protect)+('_risk'if avoid else '')
   yield key,take(ids,idx)

