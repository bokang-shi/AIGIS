"""Functional Independent Prediction and Joint Prediction decisions for the same calibrated support."""
import numpy as np
def independent(reference,cold,known,fixed=0):
 use=known[reference[:,0]]
 if fixed:
  assert fixed<10
  cold=weave(reference,cold,fixed)
 return np.where(use[:,None],cold,reference)
def weave(head,tail,freeze):
 ans=head.copy()
 ok=~(tail[:,:,None]==head[:,None,:freeze]).any(2)
 ans[:,freeze:]=tail[ok&(ok.cumsum(1)<=10-freeze)].reshape(len(head),10-freeze)
 return ans
def corroboration(ids,peer,edge,known,choices):
 # One vote per eligible chemistry component. Peer coordinates are relative to this library.
 votes=np.zeros(choices.shape,dtype='i2')
 for j in range(peer.shape[1]):
  v=peer[:,j];ok=(v>=0)&(edge[:,j,0]>.33)
  picks=ids[np.maximum(0,v)][:,[0,1,2,10,11]]
  votes+=ok[:,None]&(picks[:,None,:]==choices[:,:,None]).any(2)
 return votes
def compose(reference,cold,known,choices,votes,valid):
 old=independent(reference,cold,known)
 assert votes.shape==choices.shape
 leader=~known[reference[:,0]]
 seen=(~known[choices])&(votes>=2)
 confirm=seen.any(1)&valid
 preferred=(np.where(known[choices],0,votes).max(1)>=4)&valid
 def adopt(q,order):
  z=np.where(q[:,None],order,old)
  assert np.all(z>=0)and np.all(np.diff(np.sort(z,1),axis=1)>0)
  return z
 # When there is no graph all Joint Predictions coincide with the safeguarded Independent order.
 result=dict(primary=adopt(leader&confirm,choices),leader=adopt(leader&valid,choices),
    consensus=adopt(confirm,choices),strict=adopt(preferred,choices),
    protected=adopt(leader&confirm,weave(reference,choices,1)))
 # Up to three previously omitted offers. Retain all of the first five positions.
 missing=~(choices[:,:,None]==old[:,None,:]).any(2)
 offered=missing&(votes>=2)&valid[:,None]
 offercold=offered&~known[choices]
 def additions(offer,limit):
  joined=np.column_stack((choices,old[:,5:]))
  allow=np.column_stack((offer&(offer.cumsum(1)<=limit),np.ones_like(old[:,5:],bool)))
  z=old.copy()
  z[:,5:]=joined[allow&(allow.cumsum(1)<=5)].reshape(len(old),5)
  assert (np.diff(np.sort(z,axis=1),axis=1)>0).all()
  return z
 result.update(tail=additions(offered,3),tail_one=additions(offered,1),cold_only=additions(offercold,1))
 result.update(rescue=adopt(leader&confirm,choices))
 result['rescue'][~(leader&confirm)]=additions(offercold,1)[~(leader&confirm)]
 for z in result.values():assert np.array_equal(z[~valid],old[~valid])
 return result
