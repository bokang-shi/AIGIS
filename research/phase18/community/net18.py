"""Folded Joint Prediction. Neither target identity nor assay outcome is a feature."""
from types import SimpleNamespace as NS
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
N=20429
WIDTH=18
EXTRA=6
K=WIDTH+EXTRA
MIN_SIM=.33
DEPTH=12
def inputs(t,v,known,x,early,recent):
 assert t.shape[1]==WIDTH and v.shape[1:]==(5,10)
 assert np.all((0<=t)&(t<N))and np.all(np.diff(np.sort(t,axis=1),axis=1)>0)
 assert np.array_equal(t[:,:10],v[:,0])
 parts=[]
 def add(a):parts.append(np.asarray(a,dtype='f'))
 def contrast(a):
  best=np.max(a,axis=1,keepdims=True)
  second=np.partition(a,-2,axis=1)[:,-2:-1]
  add(a-np.where(a==best,second,best))
 for j in range(5):
  at=(t[:,:,None]==v[:,None,j])
  r=np.where(at.any(2),at.argmax(2)+1,0)
  add((r>0));add((r==1));add(np.where(r>0,np.maximum(1,r)**(-.55),0.))
 add(known[t]);add(np.broadcast_to(np.arange(18)<10,t.shape))
 w=x.astype('f').copy();w[:,:,5:8]=np.log1p(w[:,:,5:8]);w[:,:,8:]*=.19
 for j,a in enumerate(w.transpose(2,0,1)):
  add(a)
  if j in (0,1,2,4,5,6,7):contrast(a)
 for data in (early,recent):
  a,b,c,d,e,f,g,h,i=data[:,:,:9].astype('f').transpose(2,0,1)
  for u in (a/6,b,c,d/3,e*2.,f*.6,g,h*2.,i*3.,b+h,(a>0)):add(u)
  for u in (e*3.,h*2.,b+h):contrast(u)
 out=np.stack(parts,axis=2)
 assert np.isfinite(out).all()
 return out
def attach(t,peer,similarity,known,device='cuda',chunk=256):
 # Use integer consensus to avoid order-dependent summation in proposal ties.
 tv=torch.as_tensor(t,device=device,dtype=torch.long)
 p=torch.as_tensor(peer,device=device,dtype=torch.long)
 edge=torch.as_tensor(similarity,device=device,dtype=torch.float32)
 adj=(edge[:,:,0]>MIN_SIM)&(p>=0)
 n=len(tv)
 vs=torch.as_tensor(known,device=device)
 dt=torch.tensor([1.,.55,.36,.22,.17,.12,.10,.08,.07,.06,.65,.45,.30,.21,.16,.12,.10,.08],device=device)
 nom=[];matched=[]
 for start in range(0,n,chunk):
  j=slice(start,min(start+chunk,n));ne=p[j].clamp_min(0);targets=tv[ne]
  s=edge[j];ok=adj[j]
  val=(.65*s[:,:,0]+.35*s[:,:,1]).square()*ok
  weights=(65536.*val[:,:,None]*dt).round().int()
  mass=torch.zeros((len(ne),N),device=device,dtype=torch.int32)
  mass.scatter_add_(1,targets.flatten(1),weights.flatten(1))
  mass.scatter_(1,tv[j],0)
  # Unique integer keys favor lower accession-row indices only in exact ties.
  keys=mass.long()*(N+1)-torch.arange(N,device=device)
  take=torch.topk(keys,EXTRA,dim=1).indices
  more=torch.where(torch.gather(mass,1,take)>0,take,-1)
  local=torch.cat([tv[j],more],1);nom.append(local)
  y=(targets[:,None]==local[:,:,None,None])&ok[:,None,:,None]
  which=y.int().argmax(3)+ne[:,None,:]*WIDTH
  matched.append(torch.where(y.any(3),which,-1).int())
 ids=torch.cat(nom);ix=torch.cat(matched);valid=ids>=0
 assert ((ix[:,WIDTH:]>=0).any(-1)==valid[:,WIDTH:]).all()
 assert (ids[:,:WIDTH]==tv).all()
 return NS(t=ids,ix=ix,mask=valid,sim=edge,active=adj,known=vs[ids.clamp_min(0)]&valid)
def targets(q,tt,yy,n,ids):
 # Only called on the 2024 prefix. Integer target ID is a join key, never a covariate.
 key=np.asarray(q,'i8')*N+tt;order=np.argsort(key)
 assert q.max()<n and q.min()>=0 and len(np.unique(key))==len(key)
 y=ids[:n].cpu().numpy();want=np.arange(n)[:,None]*N+y
 ix=order[np.minimum(np.searchsorted(key[order],want),len(order)-1)]
 return np.where((key[ix]==want)&(y>=0),yy[ix].astype('i1')*2-1,0)
def mlp(a,b,c,drop=0.):
 return nn.Sequential(nn.Linear(a,b),nn.SiLU(),nn.Dropout(drop),nn.Linear(b,c))
def normalize(v,mask,axis):
 r=v.masked_fill(~mask,-1.e6).softmax(axis)*mask
 return r/r.sum(axis,keepdim=True).clamp_min(.001)
class Joint(nn.Module):
 def __init__(self,width,kind,hidden=48):
  super().__init__()
  self.kind=kind
  assert kind in ('self','gated','attention')
  self.stem=nn.Sequential(nn.Linear(width,hidden),nn.LayerNorm(hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU())
  self.extra=nn.Parameter(torch.zeros(1,1,hidden))
  self.slot=nn.Linear(2,hidden)
  if self.kind!='self':
   self.q=nn.Linear(hidden,12)
   self.k=nn.Linear(hidden,12)
   self.v=nn.Linear(hidden,16)
   self.impact=mlp(12*3+4,32,5)
   self.combine=mlp(4*4+16,48,hidden,.055)
  self.pre=nn.Sequential(nn.Linear(hidden,hidden),nn.LayerNorm(hidden),nn.SiLU())
  self.att=nn.Linear(hidden,2)
  self.fuse=mlp(hidden*4,96,hidden,.1)
  self.pred=mlp(hidden,48,4,.075)
 def forward(self,x,graph,i,silence=False):
  actual=(self.kind!='self'and not silence)
  mask=graph.mask[i].clone()
  if not actual:mask[:,WIDTH:]=False
  own=self.stem(x[i])
  more=self.extra.expand(len(i),EXTRA,-1)
  start=torch.cat([own,more],1)
  cov=torch.stack([graph.known[i],torch.arange(K,device=x.device).expand(len(i),-1)<WIDTH],2).float()
  h=start+self.slot(cov)
  if actual:
   loc=graph.ix[i].long();ok=loc>=0
   sim=graph.sim[i];s=sim[:,:,0]
   edge=torch.stack([s,sim[:,:,1],s.square(),(s-.5)*5.],2)
   nh=self.stem(x.flatten(0,1)[loc.clamp_min(0)])
   q=self.q(h)[:,:,None,:].expand(-1,-1,DEPTH,-1)
   k=self.k(nh);v=self.v(nh)
   pair=torch.cat([q,k,k*q,edge[:,None,:,:].expand(-1,K,-1,-1)],-1)
   g=self.impact(pair)
   weight=normalize(g[:,:,:,:4],ok[:,:,:,None],2)
   mass=(s[:,None]*ok)**2
   if self.kind=='gated':
    gate=mass*g[:,:,:,4].sigmoid()
    pooled=(gate[:,:,:,None]*v).sum(2)/(1.+gate.sum(2,keepdims=True))
   else:pooled=(weight[:,:,:,:1]*v).sum(2)
   shares=(weight[:,:,:,:,None]*v.reshape(len(i),K,DEPTH,4,4)).sum(2).flatten(2)
   peak=(s[:,None]*ok).max(2).values
   prior=mass.sum(2)
   denom=graph.active[i].sum(1).clamp_min(1).float()[:,None]
   strength=torch.stack([peak,prior.log1p(),ok.float().sum(2)/denom,
     (s[:,None].square()*g[:,:,:,4].sigmoid()*ok).sum(2).log1p()],-1)
   join=torch.cat([shares,pooled[:,:,4:8]],2) if self.kind=='attention'else torch.cat([pooled,shares[:,:,:4]],2)
   context=torch.cat([strength,join,
      (weight.square().sum(2)),(weight*mass[:,:,:,None]).sum(2)],-1)
   h=h+self.combine(context)
  z=self.pre(h)
  pool=normalize(self.att(z),mask[:,:,None],1)
  summary=torch.bmm(pool.transpose(1,2),z).flatten(1)
  avg=summary[:,None].expand(-1,K,-1)
  first=z[:,:1].expand_as(z)
  z=z+self.fuse(torch.cat([z,z-first,avg],2))
  return self.pred(z),mask
def loss(output,y,correction):
 logit,valid=output
 a=(y>0)&valid;r=(y!=0)&valid;w=(y<0)&valid
 def term(j,target,at):
  l=F.binary_cross_entropy_with_logits(logit[:,:,j],target.float(),reduction='none')
  return (l*at).sum(1)
 many=a.sum(1).clamp_min(1).float()
 fixed=correction/many**.40
 obj=term(0,r,valid)+term(1,a,valid)+1.4*term(2,a,r)+.95*term(3,w,valid)
 rank=logit[:,:,1]+.45*F.logsigmoid(logit[:,:,2])
 share=-(a*rank.masked_fill(~valid,-1.e6).log_softmax(1)).sum(1)/many
 return ((obj+1.75*share)*fixed).sum()/fixed.sum().clamp_min(.1)

