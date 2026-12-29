"""Multiview, multitask slate learner over the screened donor bank.

Inputs are local statistics for an independently scored molecule. Unknown
pairs contribute only to retrieval competition, never to sign supervision.
No protein names, document IDs, panel IDs or empirical test frequencies.
"""
import numpy as np, torch
from torch import nn
import torch.nn.functional as F
VIEWS=3;LENGTH=20;ATTRS=25;TOTAL=VIEWS*LENGTH;WIDTH=32
def match(ids):
 # Round-robin by native rank, fuse all copies before trimming. Context
 # makes each view accountable for omissions and its other nominations.
 n=len(ids)
 a=ids.transpose(1,2).reshape(n,-1)
 order=torch.argsort(a,dim=1,stable=True)
 same=a.gather(1,order)
 unique=torch.ones_like(same,dtype=torch.bool);unique[:,1:]=same[:,1:]!=same[:,:-1]
 keep=torch.zeros_like(unique).scatter_(1,order,unique)&(a>=0)
 pos=torch.arange(TOTAL,device=ids.device)[None,:].expand(n,-1).masked_fill(~keep,TOTAL)
 slot=pos.sort(1).values[:,:WIDTH]
 cover=a.gather(1,slot.clamp(max=TOTAL-1)).masked_fill(slot>=TOTAL,-1)
 candidates=(cover[:,:,None,None]==ids[:,None,:,:])&(cover[:,:,None,None]>=0)
 value,loc=candidates.to(torch.uint8).max(3)
 address=torch.where(value.bool(),loc,torch.full_like(loc,LENGTH)).to(torch.uint8)
 return cover,address,keep.sum(1)
def gather(v,indices):
 n=len(v);loc=indices.long();ok=(loc<LENGTH)
 width=loc.size(1)
 values=v.gather(2,loc.clamp_max(LENGTH-1).transpose(1,2).unsqueeze(3).expand(n,VIEWS,width,ATTRS))
 values=values.transpose(1,2).float()*ok.unsqueeze(3)
 return values,ok
class Blend(nn.Module):
 def __init__(self,width=96,depth=2,dropout=.12,attention=False,views=(0,1,2)):
  super().__init__()
  d=width;h=48
  self.register_buffer('use',torch.tensor([j in views for j in range(VIEWS)],dtype=torch.bool))
  self.view=nn.Sequential(nn.Linear(36,h),nn.SiLU(),nn.Linear(h,h),nn.LayerNorm(h),nn.SiLU())
  self.context=nn.Sequential(nn.Linear((ATTRS+1)*VIEWS,d),nn.SiLU(),nn.Linear(d,h))
  self.expert=nn.Sequential(nn.Linear(h*2,32),nn.SiLU(),nn.Linear(32,1))
  self.combine=nn.Sequential(nn.Linear(h*(VIEWS+2)+8,d),nn.LayerNorm(d),nn.SiLU(),nn.Dropout(dropout),nn.Linear(d,d))
  self.rerank=nn.ModuleList(Competition(d,dropout,attention) for _ in range(depth))
  self.head=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d),nn.SiLU(),nn.Dropout(dropout),nn.Linear(d,6))
  self.confidence=nn.Sequential(nn.Linear(h+2*d,h),nn.LayerNorm(h),nn.SiLU(),nn.Linear(h,3))
 def forward(self,feat,loc,valid):
  v,ok=gather(feat,loc)
  ok=ok&self.use[None,None,:]
  v=v*ok[:,:,:,None]
  n,k=loc.shape[:2]
  r=loc.float()+1
  features=torch.stack([ok.float(),r.reciprocal(),r.log(),(r==1.).float(),v[...,14]*v[...,6],
    v[...,12]-v[...,13],v[...,10]-v[...,0],v[...,17]*v[...,18],
    *(x[None,None,:].expand(n,k,-1)for x in torch.eye(VIEWS,device=v.device))],3)
  x=self.view(torch.cat([v,features],3))*ok[...,None]
  ctx=self.context(torch.cat((feat[:,:,0].float(),(feat[:,:,:,6]>0).float().mean(2,keepdim=True)),2).mul(self.use[None,:,None]).flatten(1))
  prior=ctx[:,None,None,:].expand(-1,k,VIEWS,-1).to(x.dtype)
  soft=self.expert(torch.cat((x,prior),3)).squeeze(3).float().masked_fill(~ok,-100.)
  w=soft.softmax(2)
  mixed=(x*w[:,:,:,None]).sum(2)
  support=ok.sum(2).clamp_min(1)
  extra=torch.stack((ok.sum(2).float()/VIEWS,(ok/r).max(2).values,(ok/r).sum(2),v[...,6].mean(2),v[...,24].amax(2),v[...,12].amax(2),
    v[...,13].amax(2),v[...,14].sum(2)/support),2)
  z=self.combine(torch.cat((x.flatten(2),mixed,ctx[:,None,:].expand(-1,k,-1),extra),2))
  for block in self.rerank:z=block(z,valid)
  top=z.masked_fill(~valid[:,:,None],-1.e4).amax(1)
  agg=(z*valid[:,:,None]).sum(1)/valid.sum(1,keepdim=True).clamp_min(1)
  return self.head(z).float(),self.confidence(torch.cat((top,agg,ctx),1)).float()
class Competition(nn.Module):
 def __init__(self,d,p,attention):
  super().__init__()
  self.attention=attention;self.norm=nn.LayerNorm(d)
  if attention:self.att=nn.MultiheadAttention(d,4,batch_first=True,dropout=p)
  else:self.learn=nn.Linear(d,4)
  self.feed=nn.Sequential(nn.Linear(d*(2 if attention else 3),d*2),nn.GELU(),nn.Dropout(p),nn.Linear(d*2,d),nn.Dropout(p))
 def forward(self,z,valid):
  u=self.norm(z)
  if self.attention:ctx=self.att(u,u,u,key_padding_mask=~valid,need_weights=False)[0];pre=torch.cat((z,ctx),2)
  else:
   n,k,d=u.shape
   a=self.learn(u).float().masked_fill(~valid[:,:,None],-1.e4).softmax(1)
   ctx=(u.reshape(n,k,4,d//4)*a[:,:,:,None]).sum(1).reshape(n,1,d)
   top=u.masked_fill(~valid[:,:,None],-1.e4).amax(1,keepdim=True)
   pre=torch.cat((z,ctx.expand_as(z),top.expand_as(z)),2)
  return z+self.feed(pre)
def loss(v,truth,valid,outcome,cfg):
 h,q=v
 rank,observed,sign,active,weak,relative=h.unbind(2)
 yes=(truth==1)&valid;no=(truth==0)&valid;known=yes|no
 def mean(x,w):return (x*w).sum()/w.sum().clamp_min(1.)
 def bce(x,t,w):return mean(F.binary_cross_entropy_with_logits(x,t.float(),reduction='none'),w)
 def contest(x,credit):
  return mean(-F.log_softmax(x.masked_fill(~valid,-1.e4),1),credit/credit.sum(1,True).clamp_min(.01))
 value=yes.float()+cfg['weak']*no
 # The weak observations convey target plausibility but do not receive active credit.
 ordering=contest(rank,value)+.5*contest(relative,yes.float())
 reporting=bce(observed,known,torch.where(known,1.,.25)*valid)
 recover=bce(active,yes,torch.where(yes,1.,.3)*valid)
 reject=bce(weak,no,torch.where(no,1.,.22)*valid)
 measured=bce(sign,yes,known)
 constraint=mean(F.softplus(.20-sign[:,:,None]+sign[:,None,:]),yes[:,:,None]&no[:,None,:])
 capture=bce(q,outcome,torch.ones_like(outcome))
 inside=mean(F.softplus(.15-rank[:,:,None]+rank[:,None,:]),yes[:,:,None]&no[:,None,:])
 total=ordering+2.5*reporting+2.4*recover+1.3*reject+cfg['sign']*(measured+.24*constraint+.11*inside)+.52*capture
 return total,torch.stack((total,ordering,reporting,recover,reject,measured,constraint,capture,inside)).detach()
def priorities(x):
 a,b,c,d,e,f=x.astype('f').transpose(2,0,1)
 risk=-np.logaddexp(0.,-c)
 return dict(mixed=a,observed=b,sign=b+risk,active=d,order=f,penalised=d-.44*np.logaddexp(0.,e),
    consensus=.35*a+.25*f+.40*d+.25*risk,stable=.40*b+.35*d+.25*a+.55*risk)
