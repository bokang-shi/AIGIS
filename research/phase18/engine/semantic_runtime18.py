"""CPU query path for the dated, study-balanced alignment snapshots.

Predict only from a frozen representation, historical surface, and fixed
model parameters. No chemistry or evidence is shared across input rows.
"""
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as fn
MODES=('weighted_direct','weighted_articles')
SEEDS=(912372,18324,343671,551203,612325)
FACTORS=np.array([.3,.3,.3,5,5,5,5,3,5,5,5,5,5,10,1,1,10,1,10,1,15,1,3,1,2],'f')
def require(test,condition):
 if not test:raise ValueError(condition)
def bundle(p):
 with np.load(p,allow_pickle=False)as z:return {k:z[k]for k in z.files}
def matrix(z):return torch.from_numpy(np.ascontiguousarray(z))
class Query:
 def __init__(self,f,direct):
  z=bundle(f)
  self.ref={k:z.pop(k)for k in ('recipient','bias','scale')}
  self.w={k:matrix(v)for k,v in z.items()};self.direct=direct
  require(self.ref['recipient'].shape==(20429,2,80),'Wrong receptor dimension')
 def dense(self,x,key):
  return fn.linear(x,self.w[key+'.weight'],self.w.get(key+'.bias'))
 def project(self,x,key):
  h=self.dense(x,key+'.0')
  y=fn.layer_norm(h,(h.size(-1),),self.w[key+'.1.weight'],self.w[key+'.1.bias'])
  return self.dense(fn.silu(y),key+'.4')
 def block(self,m,ids,a):
  x=self.project(m,'query')
  bias=self.dense(x,'offset')[:,0]
  z=fn.normalize(x.reshape(-1,2,80),dim=2)
  if not self.direct:
   h=a.amax(1,keepdim=True)
   g=self.w['order'][None,:,None].expand(len(a),-1,-1)
   u=self.project(torch.cat((a,a-h,g),2),'gate')
   att=u[:,:,:2]+(.8*a[:,:,13].clamp_min(.0001).log()+1.8*a[:,:,8])[:,:,None]
   p=att.softmax(1);alpha=(u[:,:,2:]*p).sum(1)
   v=(self.w['donors'][ids]*p[:,:,:,None]).sum(1)
   v=self.dense(v,'relate')*self.w['mix'].tanh()[None,:,None]+v
   z=fn.normalize(z+fn.softplus(self.w['gain']+.5*alpha).clamp_max(2.5)[:,:,None]*v,dim=2)
  return z.half().numpy(),bias.numpy()
 def predict(self,m,t,v):
  parts=[];offset=[]
  for i in range(0,len(m),192):
   n=min(192,len(m)-i);j=i+torch.arange(192)%n
   y,b=self.block(m[j],t[j],v[j]);parts.append(y[:n]);offset.append(b[:n])
  r=dict(self.ref,molecule=np.concatenate(parts),offset=np.concatenate(offset))
  require(np.isfinite(r['offset']).all()and np.isfinite(r['molecule']).all(),'Nonfinite model output')
  return r
class Transfer:
 def __init__(self,root,known):
  root=Path(root);z=bundle(root/'anchor.npz')
  self.risk=z['risk'];self.u=z['mean'];self.a=z['sd']
  require(self.risk.dtype==bool and self.risk.shape==(20429,)and np.array_equal(self.risk,~known),'Review axis does not match')
  self.donor=np.full(len(known),-1,'i8');self.donor[known]=np.arange(known.sum())
  self.models={key:[Query(root/(key+'_'+str(i)+'.npz'),key==MODES[0])for i in SEEDS]for key in MODES}
 @torch.inference_mode()
 def project(self,molecule,donors,field):
  m,t,x=map(np.asarray,(molecule,donors,field));n=len(m)
  require(n>0 and m.shape==(n,384)and t.ndim==2 and len(t)==n and t.shape[1]>=8 and x.shape==(*t.shape,25),'Invalid query block')
  t=t[:,:8];x=x[:,:8]
  require(t.dtype.kind in 'iu'and t.min()>=0 and t.max()<len(self.risk)and not self.risk[t].any(),'Invalid historical donor')
  m=((m.astype('f')-self.u)/self.a).clip(-6.,6.).astype('f2').astype('f')
  x=(x.astype('f2').astype('f')*FACTORS).astype('f2').astype('f')
  require(np.isfinite(m).all()and np.isfinite(x).all(),'Nonfinite input')
  m,t,x=matrix(m),matrix(self.donor[t]),matrix(x)
  return {key:[q.predict(m,t,x)for q in self.models[key]]for key in MODES}

