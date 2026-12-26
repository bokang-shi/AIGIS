"""Portable interleaving rules for the role network.

Predictions at 10 are a competition between familiar and unfamiliar
receptors. These are ranking scores, not calibrated binding probabilities.
"""
import numpy as np
def normal(x):
 return x-np.logaddexp.reduce(x,axis=1,keepdims=True)
def logp(z):return -np.logaddexp(0.,-z)
def combine(h,q,valid,seen):
 assert np.isfinite(h).all()and np.isfinite(q).all()
 r,known,active,role,a=np.moveaxis(h.astype('f'),-1,0)
 assert r.shape==seen.shape==valid.shape and np.all(valid.sum(1)>=10)
 # A mixture of observed relevance and the probability of active credit.
 balanced=.58*r+.42*a+.35*logp(active)
 role_prior=np.where(seen,logp(q[:,0:1]),logp(q[:,2:3]))
 within=role.copy()
 for mask in (valid&seen,valid&~seen):
  score=normal(np.where(mask,role,-1.e4))
  within[mask]=score[mask]
 hierarchical=within+role_prior+.42*logp(active)
 # Known and unseen cases have different proportions in the counterfactual.
 # The costs below are *scenarios* applied without case labels.
 return dict(order=r,reported=known,active=a,select=known+logp(active),balanced=balanced,
    role=hierarchical,blend=.48*hierarchical+.52*balanced,
    supported=balanced-1.75*(~seen),discovery=balanced+1.25*(~seen))
def choose(ids,valid,score,k=10):
 masked=np.where(valid,score,-1.e5)
 ix=np.argsort(-masked,axis=1,kind='stable')[:,:k]
 o=np.take_along_axis(ids,ix,1)
 assert o.min()>=0 and o.max()<20429 and np.all(np.diff(np.sort(o,axis=1),axis=1)>0)
 return o
def decisions(z,steps=(2,6,11)):
 outputs={}
 for e in steps:
  label=str(e)
  v=combine(z['heads'+label].astype('f'),z['query'+label].astype('f'),z['valid'],z['seen'])
  for key,w in v.items():outputs[key+'_'+label]=choose(z['ids'],z['valid'],w)
 return outputs

