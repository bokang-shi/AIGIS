"""Portable per-query routing for experimental historical protein partners.

Historical donor predictions and the ordered reviewed registry must be
compatible with this bank. This opt-in proposal is an Independent Prediction
operation on one molecule at a time. There are no outcome or library inputs.
"""
from pathlib import Path
import json
import numpy as np
from partner_service18 import N,AXIS,GUARD,check,digest,take,donor_credit
from partner_rules18 import existing,masked,displace
from rank_depth_probe18 import keep_positions

KEYS=('coactive','report','recovery','similarity','sequence','exposure','unweighted','multiview','screened','matched')
def _top(base,known):
 check(base.ndim==2 and base.shape[1]==10 and len(base)>0 and base.dtype.kind in 'iu','Mixed order')
 check(base.min()>=0 and base.max()<len(known),'Unknown nominee')
 check(np.all(np.diff(np.sort(base.astype('i4'),axis=1),axis=1)>0),'Repeated nominee')
def _validate(base,known,ids,v,u,c):
 _top(base,known)
 n=len(base)
 check(v.shape==(n,24,18)and ids.shape==(n,24),'Atlas of donor evidence')
 check(np.isfinite(v).all()and v.dtype.kind=='f'and v[:,:,:3].min()>=0 and v[:,:,4:7].min()>=0
      and v[:,:,4:7].max()<=1,'Donor bounds')
 good=v[:,:,0]>0
 check(ids.dtype.kind in 'iu'and good[:,0].all()and ids[good].min()>=0 and ids[good].max()<N and known[ids[good]].all(),'Wrong donor')
 sorted_ids=np.sort(np.where(good,ids.astype('i4'),-1),axis=1)
 check(np.all((np.diff(sorted_ids,axis=1)>0)|(sorted_ids[:,1:]<0)),'Repeated donor')
 if c is not None:
  check(u.shape==(n,2,12)and c.shape==(n,2,12,3)and np.isfinite(c).all()and c.min()>=0 and c.max()<=1,'Role scores')
  check(u.dtype.kind in 'iu'and u.min()>=0 and u.max()<N and known[u[:,0]].all()and not known[u[:,1]].any(),'Reversed role')
  check((np.diff(np.sort(u.astype('i4'),axis=2),axis=2)>0).all(),'Repeated calibration nominee')
def _block(base,known,proposal,chem,u,c,policy):
 # Existing nominations cannot be counted a second time. All matched arms
 # issue exactly the same number of invitations. All nominee identities are
 # transfer candidates and all donors stay attached to their own compounds.
 offers=masked(base,proposal)
 check(np.all(offers>=0),'Insufficient nominations')
 if policy=='historical':
  return keep_positions(base,known,offers,2,3)
 t,hit,sign,best,pos,strong=existing(base,known,u,c)
 condition=best[:,1]<=.16
 if policy=='extended':
  local=.48*chem[:,0,4]+.31*chem[:,0,5]+.21*chem[:,0,6]
  condition=(chem[:,0,0].astype('f')**2>.15)&(local>.50)&(best[:,1]<.075)
 accepted=np.where(condition[:,None],offers,-1)
 if policy in ('keep','extended'):
  return keep_positions(base,known,accepted,strong,3)
 check(policy=='exchange','Unknown policy')
 # Protect the first four nominations plus the first member of each role.
 # Every remaining nomination has the same risk rule across partner sources.
 lock=(t&(t.cumsum(1)==1))|(~t&((~t).cumsum(1)==1))|(pos<=4)
 prior=hit*(.54+.75*sign)*np.where(t,1.,1.18)+.037/pos**1.08
 return displace(base,accepted,lock,prior,(4,6,8))

class Routing:
 """Load a compact verified table. The immutable file hash is an argument."""
 def __init__(self,table,expected,bank_sha,active_known):
  data=Path(table)
  known=np.asarray(active_known)
  check(digest(data)==expected and len(expected)==64,'Table digest')
  check(known.dtype==bool and known.shape==(N,),'Support mask')
  self.direct=known.copy()
  with np.load(data,allow_pickle=False)as z:
   check(set(z.files)==set(KEYS)|{'axis_sha256','fit_sha256','donors','direct'},'Fields')
   check(str(z['axis_sha256'])==AXIS and str(z['fit_sha256'])==bank_sha,'Bank alignment')
   check(np.array_equal(known,z['direct']),'Wrong exposure')
   d=z['donors']
   check(np.array_equal(np.sort(d),np.flatnonzero(known)),'Donor ordering')
   self.driver=np.full(N,-1,'i4');self.driver[d]=np.arange(len(d))
   self.tables={}
   for k in KEYS:
    ids=z[k]
    check(ids.shape==(len(d),32)and ids.dtype.kind=='i'and ids.min()>=0 and ids.max()<N,'Proposal bounds')
    check((np.diff(np.sort(ids,axis=1),axis=1)>0).all()and not known[ids].any(),'Duplicate or known nominee')
    self.tables[k]=ids

 def rank(self,base,chemical_ids,chemical_features,union_ids=None,c=None,*,policy='exchange',method='coactive'):
  """Return ten reviewed indices per compound. See PARTNER.md for policy roles.

  exchange and keep use the corrected teacher plus the reported, measured
  activity and recovery scores. extended uses the depth-four teacher.
  historical uses the pre-calibration mixed ranking and no estimated c.
  """
  check(method in KEYS and policy in ('historical','exchange','keep','extended'),'Unknown route')
  p,i,v=map(np.asarray,(base,chemical_ids,chemical_features));n=len(p)
  if policy=='historical':check(c is None and union_ids is None,'Historical-only mode')
  else:
   check(c is not None and union_ids is not None,'Missing calibrated scores')
   c=np.asarray(c);union_ids=np.asarray(union_ids)
  _validate(p,self.direct,i,v,union_ids,c)
  best=donor_credit(v)['positive'].argmax(1)
  anchors=self.driver[take(i,best[:,None])[:,0]]
  check((anchors>=0).all(),'Zero support')
  output=np.empty((n,10),'i4')
  for lo in range(0,n,1024):
   sl=slice(lo,lo+1024)
   proposal=self.tables[method][anchors[sl]]
   scores=None if c is None else c[sl]
   union=None if c is None else union_ids[sl]
   output[sl]=_block(p[sl],self.direct,proposal,v[sl],union,scores,policy)
  _top(output,self.direct)
  check(np.array_equal(p[:,0],output[:,0]),'First recommendation')
  if policy=='exchange':check(np.array_equal(p[:,:4],output[:,:4]),'Four-place lock')
  else:
   direct=self.direct[p]
   check(np.array_equal(self.direct[output],direct)and np.array_equal(output[direct],p[direct]),'Lost direct support')
  return output
