"""Predetermined interfaces for optional weak-interaction warnings and substitutions.

All actions retain every incumbent position in the first five. No user-supplied
activity, assay metadata or future measurements are needed at prediction time.
"""
import numpy as np
from scipy.special import expit
from model import VIEWS,W
HELD=('local','native','support','prior','programme','binary','null0','null1','null2')
MASK=('protect','trade')
def eligible(ids,current,partners):
 assert ids.shape[1]==W and current.shape==(len(ids),10)
 assert np.all(np.diff(np.sort(ids,axis=1),axis=1)>0)
 assert np.all(np.diff(np.sort(current,axis=1),axis=1)>0)
 present=ids[:,:,None]==current[:,None,:]
 assigned=np.where(present.any(2),present.argmax(2),-1).astype('i2')
 permitted=(assigned>=5)&(partners>0)
 outside=assigned<0
 assert np.all(outside.sum(1)>=W-10)
 return assigned,permitted,outside
def classify(registration,active_if_reported):
 m=expit(registration.astype('d'))
 a=expit(active_if_reported.astype('d'))
 return m*a,m*(1.-a),a
def decide(current,ids,partners,registered,conditional):
 assigned,closable,outside=eligible(ids,current,partners)
 expected,weak,conditional_positive=classify(registered,conditional)
 # The advisory flag uses only measured-sign odds, not absence in the record.
 flag=(partners>0)&(conditional_positive<=1./3.)
 candidate=flag&closable
 alternative=outside&(conditional_positive>=.5)
 cost=weak[:,:,None]-weak[:,None,:]
 gain=expected[:,None,:]-expected[:,:,None]
 possible=candidate[:,:,None]&alternative[:,None,:]
 # A reserve must at least halve the expected measured-weak rate. The
 # second policy permits loss of one expected active per four avoided weak.
 possible&=(cost>0.)&(2.*weak[:,None,:]<=weak[:,:,None])
 outputs={}
 for key,feasible in [('protect',gain>=0.),('trade',cost>=-4.*gain)]:
  score=np.where(possible&feasible,cost+4.*gain,-np.inf).reshape(len(ids),W**2)
  ix=np.argmax(score,1)
  rows=np.flatnonzero(np.isfinite(score.max(1)))
  at,to=np.divmod(ix[rows],W)
  slot=assigned[rows,at]
  assert np.all((slot>=5)&(slot<10)&(assigned[rows,to]<0))
  modified=current.copy();modified[rows,slot]=ids[rows,to]
  assert np.all(np.diff(np.sort(modified,axis=1),axis=1)>0)
  assert np.array_equal(modified[:,:5],current[:,:5])
  assert np.array_equal((modified!=current).sum(1)>0,np.isfinite(score.max(1)))
  outputs[key]=dict(order=modified,queries=rows,old=at,new=to,slot=slot,
        benefit=cost[rows,at,to],capture=gain[rows,at,to])
 return outputs,dict(weak_warning=flag,positions=assigned,can_drop=candidate,active=expected,
      measured_weak=weak,sign=conditional_positive)
def diagnostics(current,ids,partners,reg,estimates):
 calls={};advisors={}
 for name,z in estimates.items():
  action,advisory=decide(current,ids,partners,reg,z)
  for key,entry in action.items():calls[name+'__'+key]=entry
  advisors[name]=advisory
 return calls,advisors
