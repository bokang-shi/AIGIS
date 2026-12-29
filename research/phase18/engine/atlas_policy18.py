"""Independent Prediction. Density contrast and conditional entry.

Inputs are query-local ten-place established and mixed rankings, a structural
shortlist (including non-direct proteins), and best historical five-print
Tanimoto search. No target identities, outcomes or cohort IDs drive these rules.
Thresholds were compared exploratorily on the two development panels.
"""
import numpy as np
RULING={
 'availability':(.8,1.,0.,.55,.71,.70,.25,.0,.88),
 'distinct':(.74,.65,0.,1.10,.72,.62,.50,.60,1.01),
 'conservative':(.53,.63,.40,1.70,.70,.61,.60,.60,1.01)}
def insert(x,mask,at,ch):
 assert x.shape==(len(mask),10)and 0<=at<10
 if not mask.any():return x.copy()
 a=x[mask];c=ch[mask,None]
 assert a.shape[0]==len(c)
 keep=a!=c
 retained=a[keep&(keep.cumsum(1)<=9)].reshape(-1,9)
 f=x.copy()
 f[mask]=np.c_[retained[:,:at],c,retained[:,at:]]
 return f
def rule(chemical,mixed,observed,closest,contact,kind='distinct'):
 """Return the integrated ranking, pre-entry ranking, decisions and evidence."""
 r,c,t,gap_gate,fraction,limit,min_gap,min_fraction,bypass=RULING[kind]
 cand=contact['unsupported'][:,0]
 levels=contact['extra_values'][:,:2].astype('f')
 border=levels[:,0]/contact['values'][:,0].astype('f').clip(.15)
 gap=levels[:,0]-levels[:,1]
 assert np.all(observed[chemical]) and not np.any(observed[cand])
 assert len(chemical)==len(mixed)==len(cand)==len(closest)
 assert np.all(np.isfinite(border))and np.all((border>=0)&(border<=1.001))
 allow=(~observed[mixed[:,0]])&(border<r)&(closest<c)&(contact['nearest']>t)
 strong=(gap>gap_gate)&(border>fraction)&(closest<limit)
 mild=((gap>min_gap)&(border>min_fraction))|(border>bypass)
 base=np.where(allow[:,None],mixed,chemical)
 front=insert(base,strong,0,cand)
 pred=insert(front,mild&~strong,4,cand)
 assert np.all(np.diff(np.sort(pred,axis=1),axis=1)>0)
 return pred,base,dict(mixed=allow,first=strong,mid=mild&~strong,relative=border,margin=gap)

