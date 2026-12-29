"""Single-molecule, fixed-slate ranking. Does not use a test population."""
import numpy as np
def logp(x):return -np.logaddexp(0.,-x)
def from_log(x):return x-np.log(-np.expm1(x))
def decide(ids,activation,ranking,boost,measure,sign,ordered):
 shape=ids.shape
 assert ids.ndim==2 and shape[1]>=10
 assert all(np.isfinite(x).all()and x.shape==shape for x in (activation,ranking,boost,measure,sign,ordered))
 assert ids.min()>=0 and np.all(np.diff(np.sort(ids,axis=1),axis=1)>0)
 def select(gate,position):
  j=np.argsort(-gate,axis=1,kind='stable')[:,:10]
  k=np.argsort(-np.take_along_axis(position,j,axis=1),axis=1,kind='stable')
  return np.take_along_axis(ids,np.take_along_axis(j,k,axis=1),axis=1)
 native=ranking+boost
 gate=from_log(logp(measure)+logp(sign))
 belief=.5*(gate+ordered)
 posterior=native+belief
 seat=activation+belief
 return {'original':select(activation,native),
  'content':select(belief,belief),'conditional':select(gate,gate),'reports':select(measure,measure),
  'ordered':select(ordered,ordered),'admit':select(seat,native),'reorder':select(activation,posterior),
  'combine':select(seat,posterior),
  'signed':select(activation+logp(sign),native+logp(sign))}
def raw(z,heads):
 return decide(z['native'],z['activation'],z['ranking'],z['boost'],**heads)
