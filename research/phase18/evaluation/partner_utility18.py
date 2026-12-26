"""Candidate-wise confidence in historical and recipient-specific admission."""
import numpy as np
from partner_rules18 import existing,displace,keep_positions,outer,masked,take,audit,gather
def advocate(base,known,u,c,roster,signals,chem_features):
 t,hit,sign,best,position,strong=existing(base,known,u,c)
 d=(~t)
 lock=(t&(t.cumsum(1)==1))|(d&(d.cumsum(1)==1))
 # A candidate receives credit only if at least one donor nominates it.
 # All soft gates below use query-local scores.
 new=masked(base,roster)
 strength=gather(new,roster,signals,0.)
 confidence=best[:,1]
 qchem=chem_features[:,0].astype('f')
 good=.48*qchem[:,4]+.31*qchem[:,5]+.21*qchem[:,6]
 rate=qchem[:,0]**2
 quantitative=rate*(.2+.8*good)
 early=(best.max(1)<.18)&(confidence<.05)
 targeted=(rate>.25)&(good>.65)&early
 selective=(rate>.15)&(good>.50)&(confidence<.075)
 good0=(confidence<.16)
 predicted=gather(base,roster,signals,0.)
 detached=(predicted<=0)&t
 prior=hit*(.54+.75*sign)*np.where(t,1.,1.18)+.037/position**1.08
 risk=prior+.0032*predicted+.006*detached
 ordinal=np.arange(10)[None,:]
 out={}
 def subset(when):
  return np.where(when[:,None],new,-1)
 for tag,reason in [('broad',good0),('support',selective),('strict',targeted)]:
  candidate=subset(reason)
  out[tag+'_exchange']=displace(base,candidate,lock|(position<=4),prior,(4,6,8))
  out[tag+'_retain']=keep_positions(base,known,candidate,strong,3)
  out[tag+'_post']=keep_positions(base,known,candidate,np.maximum(strong,t.sum(1)-2),2)
  out[tag+'_limited']=displace(base,candidate,lock|(position<=3),prior,(3,6))
  out[tag+'_sensitive']=displace(base,candidate,lock|(position<=3),risk,(3,5,8))
 # An assessment of where the public scores are sufficiently discriminating
 # to abstain. The same constants are applied to every method and molecule.
 for tag,k in [('sure',.23),('fair',.12),('wide',.06)]:
  mask=(strength>k)&(confidence<.12)[:,None]&(good>.37)[:,None]
  candidate=np.where(mask,new,-1)
  out[tag+'_retain']=keep_positions(base,known,candidate,strong,3)
  out[tag+'_provide']=displace(base,candidate,lock|(position<=3),prior,(3,5,7))
 # Replace only lower-risk tail positions relative to the incoming ten.
 for tag,k in [('soft',.017),('strong',.055)]:
  allowed=(strength*quantitative[:,None]*k>prior.min(1,keepdims=True))
  mask=allowed&(confidence<.12)[:,None]
  out[tag+'_learn']=displace(base,np.where(mask,new,-1),lock|(position<=3),prior,(3,6,8))
 audit(base,known,out)
 return out
