"""Feature and scoring definitions for multichannel Independent Prediction."""
import torch
import numpy as np
from torch import nn
import torch.nn.functional as fn
WIDTHS=(20,10,6,8,4,6)
TOTAL=sum(WIDTHS)
def mask_repeated(ids):
 # Keep the first instance in the pooled row. Multiple evidence streams
 # still contribute to its features. Input order breaks boundary ties.
 order=ids.argsort(dim=1,stable=True)
 sorted_ids=ids.gather(1,order)
 x=torch.ones_like(ids,dtype=torch.bool);x[:,1:]=sorted_ids[:,1:]!=sorted_ids[:,:-1]
 return (ids>=0)&torch.zeros_like(x).scatter_(1,order,x)
def expand(a,b,direct,observed,keep,mode):
 # No labels, IDs, assay category or observation frequency outside the query.
 # Input scores and receptor-side physical support are sufficient.
 size=len(a);n=a.shape[1]
 x=a.float();d=direct.float();ob=observed.bool()
 base,measured,null,contact,mix,r2,count,surprise=x.unbind(2)
 score=[base,measured,null,contact,mix,r2,count,surprise,base-null,measured-base]
 if mode=='no_spatial':
  score=[torch.zeros_like(t)if i in (0,1,2,7,8,9)else t for i,t in enumerate(score)]
 if mode=='no_template':
  score=[torch.zeros_like(t)if i in (3,4,5,6)else t for i,t in enumerate(score)]
 block=torch.stack(score,2)
 center=x.new_tensor([6.,6.,5.,2.,.23,.21,.6,1.2,.3,.2])
 scale=x.new_tensor([1.4,1.4,1.8,1.8,.14,.15,1.2,1.1,1.5,.90])
 levels=((block-center)/scale).clip(-6.,6.)
 u=keep&~ob
 def maximum(m):return levels.masked_fill(~m[:,:,None],-9.).amax(1,keepdim=True)
 head=maximum(keep);hidden=maximum(u);visible=maximum(keep&ob)
 # Relative features are centered on the two role-specific leaders.
 margins=(levels-head).clip(-5.,0.)
 local=levels-torch.where(ob[:,:,None],visible,hidden)
 relative=local.clip(-5.,5.)
 info=torch.cat((levels,margins,relative),dim=-1)
 # Only fixed-position nominated slots carry analogue vote features.
 pad=fn.pad(d,(0,0,0,n-WIDTHS[0]))
 if mode=='no_response':
  pad=pad.clone()
  pad[:,:,[12,13,14,15,16,17,18,19,21,22]]=0.
 top=pad[:,0:1,[0,1,2,3,4,6,7,10,11,14,15,17,18,24]]
 context=torch.cat([*[(hidden-visible)[:,:,[j]].clip(-5.,5.)for j in (0,1,3)],top],2)
 flags=torch.stack((ob.float(),(pad[:,:,6]>0).float(),(count>0).float()),2)
 v=torch.cat([info,flags,pad,context.expand(-1,n,-1)],dim=2)
 return v.masked_fill(~keep[:,:,None],0.),context.squeeze(1)
class Block(nn.Module):
 def __init__(self,w,drop,attention):
  super().__init__()
  self.attention=attention
  if attention:self.qkv=nn.MultiheadAttention(w,4,dropout=drop,batch_first=True)
  else:self.mix=nn.Sequential(nn.Linear(w*3,w),nn.SiLU(),nn.Linear(w,w))
  self.r=nn.LayerNorm(w);self.f=nn.LayerNorm(w)
  self.body=nn.Sequential(nn.Linear(w,w*2),nn.GELU(),nn.Dropout(drop),nn.Linear(w*2,w),nn.Dropout(drop))
 def forward(self,v,mask,observed):
  q=self.r(v)
  if self.attention:
   z=self.qkv(q,q,q,key_padding_mask=~mask,need_weights=False)[0]
  else:
   def pool(use):
    return q.masked_fill(~(use&mask)[:,:,None],-1.e4).amax(1,keepdims=True).clamp_min(-5.).expand_as(v)
   z=self.mix(torch.cat((q,pool(observed),pool(~observed)),dim=2))
  x=v+z
  return x+self.body(self.f(x))
class Gate(nn.Module):
 def __init__(self,width=80,mode='joint',layers=2,dropout=.13,attention=False):
  super().__init__()
  self.mode=mode
  self.start=nn.Sequential(nn.Linear(75,width),nn.LayerNorm(width),nn.SiLU(),nn.Dropout(dropout),nn.Linear(width,width))
  self.block=nn.ModuleList(Block(width,dropout,attention)for _ in range(layers))
  self.head=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width),nn.SiLU(),nn.Dropout(dropout),nn.Linear(width,5))
  self.role=nn.Sequential(nn.Linear(width*3+17,width),nn.LayerNorm(width),nn.SiLU(),nn.Dropout(dropout),nn.Linear(width,4))
 def forward(self,raw,ids,direct,seen,valid):
  features,context=expand(raw,ids,direct,seen,valid,self.mode)
  z=self.start(features)
  for layer in self.block:z=layer(z,valid,seen)
  def pool(m):
   return z.masked_fill(~(m&valid)[:,:,None],-1.e4).amax(1).clamp_min(-5.)
  v=pool(seen);u=pool(~seen)
  query=self.role(torch.cat([v,u,(v-u).abs(),context],1)).float()
  return self.head(z).float(),query

