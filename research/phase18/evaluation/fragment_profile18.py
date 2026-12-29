"""Directional fragment profiles for retrospective human Independent Prediction."""
import hashlib
from pathlib import Path
import numpy as np
from partner_service18 import digest,check,AXIS,GUARD,N
FPRINT='0fdb28888a1c0287a736f178d7fed647da24cb4f6f6d49fdbee0994325aed334'
VIEW=('r2','feat','path','pairs','torsion')
SCALE=(.31,.23,.13,.18,.15)
def validate(five):
 a=np.asarray(five)
 check(a.ndim==3 and len(a)>0 and a.shape[1:]==(5,256)and a.dtype==np.uint8,'Packed five-view fingerprints')
 check((a.reshape(len(a),-1).max(1)>0).all(),'Empty fingerprints')
 return a
def fragment_scores(packed,center,coeff,active,conditional):
 """Native bit-support scores. All preprocessing constants are training-only."""
 a=validate(packed)
 n=len(a)
 raw=np.zeros((n,len(active)),'f')
 sign=np.zeros_like(raw)
 for v,scale in enumerate(SCALE):
  x=np.unpackbits(a[:,v],axis=1,bitorder='little').astype('f')
  x-=center[v]
  x*=coeff[v]
  x*=(scale/np.sqrt(np.einsum('ij,ij->i',x,x).clip(.0001)))[:,None]
  raw+=x@active[:,v].T
  sign+=x@conditional[:,v].T
 return raw,sign
class FragmentProfiles:
 """Aligned donor evidence. Sign is an observed-pair residual."""
 def __init__(self,path,expected,fit):
  check(digest(path)==expected and len(expected)==64,'Profile digest')
  with np.load(path,allow_pickle=False)as a:
   check(str(a['axis'])==AXIS and str(a['guard'])==GUARD and str(a['fit'])==fit,'Incompatible receiver')
   check(str(a['fingerprints'])==FPRINT and tuple(a['views'])==VIEW,'Bit convention')
   self.d=a['donors'];self.group=a['group'];self.fit=fit
   check(self.group.shape==(N,)and set(np.unique(self.group))=={0,1,2},'Roles')
   check(np.array_equal(np.sort(self.d),np.flatnonzero(self.group==2)),'Donor rows')
   self.center=a['center'];self.coeff=a['coeff']
   self.active=a['active'].astype('f');self.conditional=a['conditional'].astype('f')
   self.mu=a['mu'];self.sd=a['sd'];self.eligible=a['eligible']
   check(self.mu.shape==self.sd.shape==(2,len(self.d))and (self.sd>0).all(),'Training normalization')
   check(self.eligible.dtype==bool and self.eligible.shape==self.d.shape,'Sign coverage')
   check(self.center.shape==self.coeff.shape==(5,2048)and(self.coeff>0).all(),'Feature scales')
   check(self.active.shape==self.conditional.shape==(len(self.d),5,2048),'Profile shape')
   for x in (self.mu,self.sd,self.center,self.coeff,self.active,self.conditional):check(np.isfinite(x).all(),'Invalid estimate')
 def score(self,packed):
  raw=fragment_scores(packed,self.center,self.coeff,self.active,self.conditional)
  a,w=[((v-self.mu[j])/self.sd[j]).clip(-4.,16.)for j,v in enumerate(raw)]
  w[:,~self.eligible]=0.
  return a,w
