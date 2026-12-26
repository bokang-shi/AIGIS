"""Independent partner placement options screened on the protein split."""
import numpy as np
from partner_rules18 import existing,displace,keep_positions,outer,masked,take,audit

def suggest(base,known,u,c,roster,chem_ids,features):
 t,hit,sign,best,pos,strong=existing(base,known,u,c)
 hold=(t&(t.cumsum(1)==1))|(~t&((~t).cumsum(1)==1))
 p=masked(base,roster)
 reliable=(best[:,1]>.16)
 early=(best.max(1)<.18)&(best[:,1]<.05)
 weak=best[:,1]<.075
 qchem=.48*features[:,0,4]+.31*features[:,0,5]+.21*features[:,0,6]
 sharp=features[:,0,0].astype('f')**2
 aware=(sharp>.15)&(qchem>.50)&weak
 confident=(sharp>.25)&(qchem>.65)&early
 near=~reliable&(sharp>.10)&(qchem>.42)
 prior=hit*(.54+.75*sign)*np.where(t,1.,1.18)+.037/pos**1.08
 def choose(ok):return np.where(ok[:,None],p,-1)
 def seat(sub,width):
  before=np.maximum(strong,t.sum(1)-width)
  return keep_positions(base,known,choose(sub),before,width)
 rules={}
 for label,flag in [('broad',~reliable),('moderate',weak),('eligible',aware),('targeted',confident)]:
  masked0=choose(flag)
  rules[label+'_tail']=seat(flag,2)
  rules[label+'_reserve']=seat(flag,4)
  rules[label+'_early']=keep_positions(base,known,masked0,strong,3)
  rules[label+'_new']=displace(base,masked0,hold|(pos<=4),prior,(4,6,8))
  rules[label+'_boost']=displace(base,masked0,hold|(pos<=2),prior,(2,4,6,9))
  rules[label+'_narrow']=displace(base,masked0,hold|(pos<=3),prior,(3,6))
  rules[label+'_two']=displace(base,masked0,hold|(pos<=1),prior,(1,3))
  rules[label+'_first']=displace(base,masked0,hold,prior,(0,3))
  rules[label+'_late']=outer(base,masked0,(5,7,8,9))
 audit(base,known,rules)
 return rules
