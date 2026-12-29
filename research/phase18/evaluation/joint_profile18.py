"""Split sign specialists into coupled-library and single-molecule roles."""
import numpy as np
from joint_panel_policy18 import need
POLICIES=('corroborated','signed_reorder','risk_swap','weak_reorder','tail_strong','tail_swap','joint_sign')
def regime(p,s):
 need(p.shape==s.shape and p.ndim==2 and p.shape[1]==12,'Peer shape')
 usable=(p>=0)&(s>.33)
 n=usable.sum(1)
 # This fixed investigation uses independent thresholds for a minimal
 # quorum and close neighbours. Neither threshold depends on dataset size.
 best=np.where(usable,s,0.).max(1)
 return np.where(n==0,0,np.where((n>=4)&(best>=.55),2,1))
def decide(orders,p,s):
 exposure=regime(p,s)
 out={}
 base=orders['anchor'];ok=exposure>0;low=exposure==1
 choose=lambda g,j,h:np.where(g[:,None],orders[j],orders[h])
 for key in POLICIES:
  out[key]=choose(ok,key,'anchor')
 for key in ('signed_reorder','joint_sign','tail_swap'):
  out['sparse_'+key]=np.where(low[:,None],orders[key],out['corroborated'])
 for k,v in out.items():need(np.array_equal(v[~ok],base[~ok]),'Idle Joint Prediction')
 return out

