"""Experimental Independent Prediction policies downstream of fitted AIGIS scores.

No response labels, group memberships, development row indices or held masks
are accepted. Each row is resolved independently. Pass the existing select,
solve10 adapter and competition exchange functions, plus the row-aligned
Evidence instance from the existing refinement module.
"""
from __future__ import annotations
from dataclasses import dataclass,fields
import numpy as np
from scipy.special import expit,log_expit
from admit import Rule,take

ROLES=('active','measured','weak','confirmed','companion','rescue','trust_anchor')
RETAINED=('base_joint__protect','chem_conditioned__protect','chem_conditioned__hard_weak',
 'base_confidence__protect','review__protect','review__hard_weak')
@dataclass(frozen=True)
class CandidateBatch:
 # The original three 72-column scores and the competition gate.
 ids:np.ndarray
 entry:np.ndarray
 priority:np.ndarray
 challenge:np.ndarray
 # Forty-five upper-triangle effects and duel scores, in dose_ids order.
 dose_ids:np.ndarray
 dose:np.ndarray
 chemical_direction:np.ndarray
 chemical_joint:np.ndarray
 base_response:np.ndarray
 # The nine reviewed-leader versus displayed-companion scores.
 review_ids:np.ndarray
 review_joint:np.ndarray
 # Local project candidate union, provenance codes and seven raw score heads.
 nominees:np.ndarray
 source:np.ndarray
 roles:dict
 def part(self,rows):
  rows=np.atleast_1d(rows)
  return CandidateBatch(**{f.name:({k:v[rows]for k,v in self.roles.items()}if f.name=='roles'else getattr(self,f.name)[rows]) for f in fields(self)})
 def check(self,eligible):
  n=len(self.ids)
  if n<1:raise ValueError('empty batch')
  def shape(x,w):
   if np.shape(x)!=(n,w)or not np.isfinite(x).all():raise ValueError('invalid score shape or nonfinite input')
  def unique(x,w,pad):
   shape(x,w)
   if x.dtype.kind not in 'iu'or x.min()<(-1 if pad else 0)or x.max()>=len(eligible):raise ValueError('out-of-range candidate')
   ok=x>=0
   if not np.all(eligible[x[ok]]):raise ValueError('ineligible candidate')
   y=np.sort(x,axis=1)
   if np.any((y[:,1:]>=0)&(np.diff(y,axis=1)==0)):raise ValueError('duplicate candidate')
  unique(self.ids,72,True);unique(self.review_ids,10,False);unique(self.dose_ids,10,False)
  unique(self.nominees,208,True)
  if not np.array_equal(self.ids,self.nominees[:,:72]):raise ValueError('native nominee order changed')
  if self.source.shape!=self.nominees.shape or not np.array_equal(self.nominees>=0,self.source>0):raise ValueError('nominee provenance')
  if self.source.dtype.kind not in 'iu'or self.source.min()<0 or self.source.max()>8:raise ValueError('invalid source code')
  for x in (self.entry,self.priority,self.challenge):shape(x,72)
  for x in (self.dose,self.chemical_direction,self.chemical_joint,self.base_response):shape(x,45)
  shape(self.review_joint,9)
  if set(self.roles)!=set(ROLES):raise ValueError('role head names')
  for x in self.roles.values():shape(x,208)
def role_scores(p):
 joint=log_expit(p['trust_anchor'])+log_expit(p['companion'])
 alternative=log_expit(-p['trust_anchor'])+log_expit(p['rescue'])
 role=np.logaddexp(joint,alternative)
 recorded=log_expit(p['active'])
 factor=log_expit(p['measured'])+log_expit(p['confirmed'])
 weak=.64*log_expit(p['weak'])+.36*(log_expit(p['measured'])+log_expit(-p['confirmed']))
 mixed=.45*recorded+.20*factor+.35*role
 penalty=np.logaddexp(0.,weak+3.6)
 confidence=log_expit(p['confirmed']).clip(-6.,0.)
 return {'reported':recorded,'siblings':role,'confirmed':p['confirmed'],'triage':mixed,'weak':weak,
  'combo':.66*role+.34*factor+.17*confidence-.2*penalty,
  'defensive':mixed+.42*confidence-.59*penalty}
def predict(batch,*,evidence,select,solve,exchange,return_intermediate=False):
 """Reproduce the fitted pre-proteome branch with original production callbacks.

 The solver adapter maps (selected_priority, pair_effect, local_positions, beta)
 to an ordered matrix of native 72-slot positions. The production coefficient of
 4.5 is part of this callback. A key mismatch fails before a decision is used.
 """
 b=batch
 b.check(evidence.eligible)
 ids,loc,score=select(b.ids,b.entry,b.priority)
 if not np.array_equal(ids,b.dose_ids):raise ValueError('dose input and selected IDs disagree')
 def rank(v):
  positions=solve(score,v,loc,1.)
  selected=exchange(positions,b.challenge,protect=4,limit=3,cost=.46)
  return take(b.ids,selected)
 incumbent=rank(b.dose)
 reviewed=evidence.independent(incumbent).astype('i2')
 if not np.array_equal(reviewed,b.review_ids):raise ValueError('review input and pair scores disagree')
 affinity=.55*np.log(.015+expit(b.review_joint))-np.log(np.arange(2,11))[None,:]
 neighbor=take(reviewed[:,1:],np.argsort(-affinity,axis=1,kind='stable'))
 together=np.column_stack((reviewed[:,0],neighbor))
 signal=4.5*b.dose
 confirm=(b.chemical_direction*b.dose>0)|(expit(b.chemical_joint)>.35)
 conditional=signal*np.where(confirm,1.,.14)
 confidence=signal*np.where(np.sign(b.dose)==np.sign(b.base_response),1.,.24)
 chem=evidence.independent(rank(conditional/4.5)).astype('i2')
 response=evidence.independent(rank(confidence/4.5)).astype('i2')
 scalars=role_scores(b.roles)
 protected=Rule('combo',6,1,.35,guard='dual')
 filtered=Rule('defensive',5,2,.20,guard='weak')
 def carry(x,policy):return policy.apply(b.nominees,b.source,x,scalars)
 out={'base_joint__protect':carry(together,protected),'chem_conditioned__protect':carry(chem,protected),
  'chem_conditioned__hard_weak':carry(chem,filtered),'base_confidence__protect':carry(response,protected),
  'review__protect':carry(reviewed,protected),'review__hard_weak':carry(reviewed,filtered)}
 if return_intermediate:
  out.update(incumbent=incumbent,review=reviewed,base_joint=together,chem_conditioned=chem,base_confidence=response)
 return out

