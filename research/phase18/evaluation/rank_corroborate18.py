"""Weak-risk corroboration when an unsupported nominee leads the top ten.

This module adds no fitted weights or features. It cannot add a transfer
candidate or change a transfer position. The chemistry-only nomination
test refers to admission through a ligand list absent from the 12 staged
direct nominees. It is distinct from all-chemistry model ablation.
"""
import numpy as np
from rank_guard18 import check,gather,guard

def _swap(p,known,chem,v,union,c):
 direct=known[p]
 j=direct.argmax(1)
 i=np.arange(len(p))
 target=p[i,j,None]
 after=direct.any(1)&(j>0)
 supported=union[:,0]
 chemistry=np.where(v[:,:,0]>0,chem,-1)
 measure=.36*v[:,:,4]+.42*v[:,:,5]+.22*v[:,:,6]
 local=gather(target,chemistry,measure,.5).ravel()
 reviewed=(target==supported).any(1)
 weak=(~reviewed)&(local<.35)
 a,b,y=np.moveaxis(c,-1,0)
 score=.8*a*b+.2*y
 confidence=score[:,1].max(1)
 high=confidence>.20
 outside=~(supported[:,:,None]==p[:,None,:]).any(2)
 check(outside.any(1).all(),'Insufficient independent alternatives')
 candidate=supported[i,np.where(outside,score[:,0],-np.inf).argmax(1)]
 change=after&weak&high
 corrected=p.copy()
 corrected[i[change],j[change]]=candidate[change]
 return corrected,confidence

def confirm(primary,known,chem_ids,chem_features,union_ids,c,fixed,fixed_active):
 """Use already validated arrays from rank_guard18. Keep all transfer slots."""
 output={k:np.empty((len(primary),10),'i4')for k in
      ('corroborate','corroborate_local','corroborate_paired','corroborate_active','corroborate_strict')}
 for start in range(0,len(primary),768):
  sl=slice(start,start+768)
  p=primary[sl];f=fixed[sl]
  inputs=(known,chem_ids[sl],chem_features[sl].astype('f'),union_ids[sl],c[sl].astype('f'))
  correction,t=_swap(p,*inputs)
  post,_=_swap(f,*inputs)
  direct=known[p[:,0]]
  # The two roles may both be credible when a transfer leads the ranking.
  # Protect the rest of the teacher under that condition. A contrary
  # chemistry-only first direct nominee must be independently corroborated.
  output['corroborate'][sl]=np.where(direct[:,None],f,correction)
  output['corroborate_paired'][sl]=np.where((direct|(t<.025))[:,None],f,correction)
  output['corroborate_active'][sl]=np.where(direct[:,None],fixed_active[sl],correction)
  output['corroborate_strict'][sl]=post
  output['corroborate_local'][sl]=correction
 d=known[primary]
 for key,ranking in output.items():
  check(np.array_equal(ranking[:,0],primary[:,0]),'Absolute lead')
  check(np.array_equal(known[ranking],d)and np.array_equal(ranking[~d],primary[~d]),'Transfer positions')
  check((np.diff(np.sort(ranking,axis=1),axis=1)>0).all(),'Duplicate nominee')
 return output

def corroborate(rank_priority,active_known,chemical_combined,chemical_sharp,chem_ids,chem_features,union_ids,c):
 """Return corroboration policies on top of the verified cross-role teacher."""
 arrays=tuple(map(np.asarray,(rank_priority,active_known,chemical_combined,chemical_sharp,chem_ids,chem_features,union_ids,c)))
 out=guard(*arrays)
 return confirm(*arrays[:2],*arrays[4:],out['guard_fixed'],out['guard_fixed_active'])
