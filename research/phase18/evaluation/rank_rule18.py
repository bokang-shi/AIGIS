"""Independent candidate competition with query-local calibration.

The ranking model and the measured-sign model can disagree. The fixed
controls isolate support placement, cross-role ordering and diagnosis of
rare cases. No outcome-dependent candidate is injected at decision time.
"""
import numpy as np
from set_mix18 import take,credit,merge,head,role_head,D,K,L,sigmoid

POLICIES=('cross','observed','retrieval','coupled','recover','discriminate','consistent','evidence','confident',
          'mixed','broad','guard','anchors','transfer','response','sharp','chemistry','rescue','preserve')
def signals(ids,prior,logits,base):
 assert ids.shape==prior.shape==logits.shape[:2]and logits.shape[2]==5
 assert np.isfinite(logits).all()
 valid=ids>=0
 report,sign,retrieval,ranking,side=np.moveaxis(logits.astype('f'),2,0)
 seen,active,recover=map(sigmoid,(report,sign,retrieval))
 expected=.64*seen*active+.36*recover
 weak=1.-active
 strength=np.where(valid,expected,0.)
 prob=np.log(np.maximum(expected,1.e-6))
 direct=np.where(D[None,:],strength,0.).max(1,keepdims=True)
 transfer=np.where(~D[None,:],strength,0.).max(1,keepdims=True)
 rank=prior.astype('f').clip(1)
 known=np.where(D[None,:],1./np.sqrt(rank),0.)
 early=1./np.sqrt(rank)
 anchor=credit(ids,base,.63)
 def per_role(z):
  m=np.where(valid&D[None,:],z,-np.inf).max(1,keepdims=True)
  u=np.where(valid&~D[None,:],z,-np.inf).max(1,keepdims=True)
  return z-np.where(D[None,:],m,u)
 rel=per_role(side)
 bonus=known*(.6+1.2*sigmoid((direct-.18)*12.))
 common=.48*per_role(prob)+.28*per_role(ranking)+.24*rel
 # Compare roles with mixed-query teacher evidence. Relative calibration
 # within each role controls the impact of a highly ranked chemical hit.
 main=.58*prob+.42*ranking
 long=main-per_role(main)+common
 joint=.65*main+.35*long
 risk=weak*np.where(D[None,:],1.25,.45)
 lead=np.clip((np.log(transfer+.003)-np.log(direct+.003))+.86,-2.,2.)
 return locals()

def predict(ids,prior,logits,base,direct):
 v=signals(ids,prior,logits,base)
 d=D[None,:]
 known,anchor,early,bonus=[v[k]for k in ('known','anchor','early','bonus')]
 risk,joint,common,main=[v[k]for k in ('risk','joint','common','main')]
 per=v['per_role']
 support=v['direct']
 bias=np.where(d,0.,1.4-np.minimum(1.65,3.*support))
 score=joint-.68*risk+.43*early
 def blend(chem=1.,seen=1.,discover=0.,penalty=.0):
  a=score+chem*bonus+seen*anchor-penalty*risk
  return score+per(a)-per(score)+bias*discover
 def pick(z):
  return take(ids,head(np.where(v['valid'],z,-np.inf)))
 out={'cross':pick(v['ranking']),'observed':pick(v['prob']-.52*risk),
      'retrieval':pick(v['retrieval']),'coupled':pick(joint),'recover':pick(score+bias),
      'discriminate':pick(score-1.45*risk+.45*bias),
      'consistent':pick(score+1.6*anchor+.45*early+.30*bias),
      'evidence':pick(blend(.84,.37,.65,.16)),
      'confident':pick(blend(2.35,.8,-.12,.0)),
      'mixed':pick(blend(1.45,.8,.86,.12)),
      'broad':pick(blend(1.05,.45,1.4,.30)),
      'guard':pick(blend(3.0,.60,.15,.2)+np.where(d,.42,0.)),
      'anchors':pick(blend(1.7,2.5,.85,.2))}
 active=direct[base];u=role_head(np.where(v['valid'],common-.38*risk+.46*early+.6*anchor,-np.inf),~d)
 def direct_order(weight):
  return role_head(np.where(v['valid'],common+weight*bonus+1.4*anchor-.8*risk,-np.inf),d)
 out['transfer']=np.where(active,base,take(take(ids,u),((~active).cumsum(1)-1).clip(0)))
 out['response']=merge(active,ids,direct_order(.65),u)
 out['sharp']=merge(active,ids,direct_order(3.),u)
 chem=role_head(np.where(v['valid'],known,-np.inf),d)
 out['chemistry']=merge(active,ids,chem,u)
 candidates=out['mixed']
 uncertain=(v['transfer']<.055)&(support<.16)
 out['rescue']=np.where(uncertain,candidates,base)
 out['preserve']=np.where((support>=.37)&(v['transfer']<.075),out['guard'],out['response'])
 result=np.stack([out[k]for k in POLICIES]).astype('i2')
 assert result.min()>=0 and result.max()<len(direct) and (np.diff(np.sort(result,axis=2),axis=2)>0).all()
 assert all(np.array_equal(direct[out[k]],active)for k in ('transfer','response','sharp','chemistry'))
 assert np.array_equal(out['transfer'][active],base[active])
 return result

