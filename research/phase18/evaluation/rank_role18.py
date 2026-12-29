"""Query-local choice among independently produced ranking proposals.

No cohort, research split, target class name or measured response is supplied.
The interface takes frozen top-ten orderings, an indicator of donor coverage,
and the original three cross-fitted evidence heads on the two twelve-seat lists.
"""
import numpy as np

def choose(mask,a,b):return np.where(mask[:,None],a,b)
def remainder(head,prior,k):
 """Fill the final places from the prior, skipping every retained protein."""
 prefix=head[:,:k]
 candidate=np.column_stack([prior,head[:,k:]])
 # The old ten always supply at least 10-k entries absent from the prefix.
 keep=~(candidate[:,:,None]==prefix[:,None,:]).any(2)
 tail=candidate[keep&(keep.cumsum(1)<=10-k)].reshape(len(prior),10-k)
 return np.column_stack([prefix,tail])

def routed(orders,base,scores,known):
 if base.ndim!=2 or base.shape[1]!=10 or scores.shape!=(len(base),2,12,3):raise ValueError('Input layout')
 if not np.isfinite(scores).all()or scores.min()<0 or scores.max()>1:raise ValueError('Invalid primary scores')
 report,sign,returned=np.moveaxis(scores.astype('f'),3,0)
 d,u=(.8*report*sign+.2*returned).max(2).T
 co=(u>.025)&(d>.045)
 emphasis=(u>d*.31)|(u>.075)
 stable=~emphasis&~co
 first=~known[base[:,0]]
 major=orders['coupled']
 fixed=orders['response']
 sharp=orders['sharp']
 agree=orders['consistent']
 # The first rule is identical to the previously logged confidence rule.
 prev=choose(stable,sharp,major)
 adjusted=choose(first&~co,fixed,prev)
 all_first=choose(first,fixed,prev)
 protection=choose(stable|first,sharp,major)
 aligned=choose(first&~co,agree,prev)
 signal=choose(first&~co&~known[orders['broad'][:,0]],orders['broad'],adjusted)
 out=dict(confidence=prev,priority=all_first,selective=adjusted,preserve=protection,
          agreement=aligned,broader=signal,anchor=choose(first,base,prev),
          reserve5=remainder(adjusted,base,5),reserve3=remainder(adjusted,base,3))
 for k,v in out.items():
  if v.shape!=base.shape or v.min()<0 or v.max()>=len(known)or not (np.diff(np.sort(v,axis=1),axis=1)>0).all():
   raise ValueError(k)
 return out

