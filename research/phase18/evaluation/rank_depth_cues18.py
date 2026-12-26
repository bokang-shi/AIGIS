"""Per-molecule extraction of crossed consensus across the 184-wide slate.

Only operational ranking outputs and label-free features are used. Neither
the identity of a measured receptor block nor a development label enters.
"""
import numpy as np
SIZE=20429
XFR=('consensus','composite','relative_mixed')
SUP=('report','sign','active','listwise','conditional','guarded','relative','relative_no_sign','relative_guarded')
def take(x,j):return np.take_along_axis(x,j,axis=1)
def rank_score(ids,known,z):
 """Map scores to the raw slate without using any post-selection label."""
 n,k=ids.shape
 valid=(z>=0)&~known[z]
 query=np.arange(n,dtype='i4')[:,None,None]
 code=query*SIZE+z.astype('i4')
 rows=query[:,:,0]*SIZE+ids.astype('i4')
 enabled=ids>=0
 ix=np.flatnonzero(enabled)
 order=np.argsort(rows[enabled])
 pool=rows[enabled][order]
 j=np.searchsorted(pool,code.clip(max=pool[-1]))
 if np.any(valid&(pool[j]!=code)):raise ValueError('Unknown transfer candidate')
 flat=ix[order[j]]
 rank=valid.cumsum(2)
 def collapse(weight):
  return np.bincount(flat[valid],weights=weight[valid],minlength=n*k).reshape(n,k).astype('f')
 return rank,collapse
def cues(d,known):
 ids=d['ids'];n=len(ids)
 view=d['top'].shape[1];heads=d['heads'].shape[1]
 if ids.shape!=(n,184) or (view,heads)not in ((2,6),(3,9))or d['top'].shape!=(n,view,10)or d['heads'].shape!=(n,heads,10):raise ValueError('Evidence shape')
 if (ids[:,:160]<0).any()or known[ids[ids>=0]].any():raise ValueError('Candidate coverage')
 r,f=rank_score(ids,known,d['top'])
 h,g=rank_score(ids,known,d['heads'])
 v=f(r>0);at1=f(r==1);at3=f((r>0)&(r<=3))
 other=g(h>0);confirmed=g(h==1)
 a=f((.5+r)**(-.76))
 # Scores from the protected rankings are conditional on the reference
 # occupying enough transfer positions. Absence is uninformative here.
 w=np.array([.85,.45,.85,1.,.75,.8,.9,1.,.7])[None,:,None]
 b=g((.5+h)**(-.75)*w[:,:heads])
 hits=d['positive'].astype('f');miss=d['weak'].astype('f')
 # Signed donor evidence comes from a historical bank, not these outcomes.
 sign=(hits+.04)/(hits+miss+.08)
 oriented=d['score'].astype('f')
 contrast=d['slot'].astype('f')
 attenuation=np.maximum(.0,contrast[:,:1]-contrast)
 gap=np.pad(attenuation,((0,0),(0,24)),constant_values=6.)
 index=np.arange(184)[None,:]
 signal=a*(3./view)+.32*(9./heads)*b
 merit=signal+.05*np.log1p(10*oriented)+.07*sign-.04*gap-.04*np.log1p(index)
 order=np.argsort(-np.where((ids>=0)&(index>=12)&(v>0),merit,-np.inf),axis=1,kind='stable')[:,:10]
 report,cond,returned=np.moveaxis(d['c'].astype('f'),3,0)
 local=.8*report*cond+.2*returned
 direct,transfer=local.max(2).T
 signals=dict(membership=v,at1=at1,at3=at3,other=other,confirm=confirmed,agreement=signal,
      margin=merit,sign=sign,contact=oriented,gap=gap,position=index+np.zeros_like(ids)+1,order=order)
 out={k:take(z,order)for k,z in signals.items()if k!='order'}
 out['choices']=np.where((out['membership']>0)&(out['position']>12),take(ids,order),-1)
 out['direct']=direct;out['transfer']=transfer
 out['firstscore']=contrast[:,0]
 out['headroom']=contrast[:,0]-contrast[:,11]
 return out

def full(d,known):
 result={}
 for start in range(0,len(d['ids']),1024):
  sl=slice(start,start+1024)
  block=cues({k:x[sl]for k,x in d.items()},known)
  if not result:result={k:np.empty((len(d['ids']),)+v.shape[1:],v.dtype)for k,v in block.items()}
  for k,v in block.items():result[k][sl]=v
 return result
