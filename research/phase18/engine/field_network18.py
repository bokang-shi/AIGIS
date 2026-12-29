"""Two groups compete for admission and order over broad target-wise scores.

One arm cannot admit any additional protein, another uses only broad
fields for scoring. Scores are retrieval quantities and measured-response
diagnostics. No target identity or evaluation cohort reaches the model.
"""
import torch,math
from torch import nn
from torch.nn import functional as F
from metric_network18 import gather
def pooled(z,m,mode='max'):
 if mode=='max':return z.masked_fill(~m[...,None],-1.e4).amax(1).clamp_min(-7.)
 return (z*m[...,None]).sum(1)/m.sum(1,keepdim=True).clamp_min(1)
def mlp(a,b,c,p):
 return nn.Sequential(nn.Linear(a,b),nn.LayerNorm(b),nn.GELU(),nn.Dropout(p),nn.Linear(b,c))
class Compare(nn.Module):
 def __init__(self,d,p,attention):
  super().__init__();self.attention=attention
  self.norm=nn.LayerNorm(d)
  if attention:self.keys=nn.MultiheadAttention(d,4,p,batch_first=True)
  else:self.keys=nn.Linear(d,4)
  self.residual=mlp(d*(2 if attention else 3),d*2,d,p)
 def forward(self,x,base,valid):
  h=self.norm(x)
  if self.attention:
   a=self.keys(h,h,h,key_padding_mask=~valid,need_weights=False)[0]
   feed=torch.cat([h,a],2)
  else:
   w=self.keys(h).transpose(1,2)
   def context(mask):
    weight=w.float().masked_fill(~mask[:,None,:],-1.e4).softmax(2)*mask[:,None,:]
    b=h.reshape(h.shape[0],h.shape[1],4,-1).transpose(1,2)
    return (weight[...,None]*b).sum(2).flatten(1)[:,None].expand_as(h)
   feed=torch.cat([h,context(base&valid),context(~base&valid)],2)
  return x+self.residual(feed)
class Network(nn.Module):
 def __init__(self,mode,d=96,depth=2,p=.135,attention=False):
  super().__init__()
  self.mode=mode
  self.register_buffer('mean',torch.zeros(40));self.register_buffer('sd',torch.ones(40))
  self.broad=mlp(40*3,d,d,p)
  self.local=mlp(3*28,d,d,p)
  self.join=mlp(3*d+4,d*2,d,p)
  self.layers=nn.ModuleList(Compare(d,p,attention)for _ in range(depth))
  self.readout=mlp(d,d,7,p);self.admit=mlp(4*d,d,5,p)
 @torch.no_grad()
 def normalize(self,x,base):
  n=0;total=0.;ss=0.
  for p in range(0,len(x),2048):
   z=x[p:p+2048].float()
   if self.mode=='native':z=z[base[p:p+2048]]
   z=z.reshape(-1,40)
   n+=len(z);total=total+z.sum(0);ss=ss+(z*z).sum(0)
  self.mean.copy_(total/n)
  self.sd.copy_((ss/n-self.mean.square()).clip(min=1.e-4).sqrt())
  assert torch.isfinite(self.sd).all()
 def forward(self,x,history,address,base):
  n,k=x.shape[:2];m=base if self.mode=='native'else torch.ones_like(base)
  r=((x.float()-self.mean)/self.sd).clip(-7.,7.)
  diff=(r-pooled(r,m)[:,None]).clip(-7.,0.)
  delta0=pooled(r,base&m)[:,None];delta1=pooled(r,~base&m)[:,None]
  relative=(r-torch.where(base[...,None],delta0,delta1)).clip(-7.,0.)
  a=self.broad(torch.cat([r,diff,relative],2))
  v,ok=gather(history,address)
  rank=(address.float()+1.)
  f=torch.stack([ok.float(),ok/rank,v[...,10]-v[...,0]],3)
  inputs=torch.cat([v,f],3).flatten(2)
  if self.mode=='surface':inputs=torch.zeros_like(inputs)
  b=self.local(inputs)
  s=ok.sum(2).float()/3 if self.mode!='surface'else torch.zeros_like(base,dtype=torch.float32)
  flags=torch.stack([base.float(),s,(x[...,0].float()<=3.).float(),(x[...,15].float()>x[...,16].float()).float()],2)
  u=self.join(torch.cat([a,b,a*b,flags],2))
  for layer in self.layers:u=layer(u,base,m)
  v=torch.cat([pooled(u,cond&m,key)for cond in (base,~base)for key in ('max','mean')],1)
  return self.readout(u).float(),self.admit(v).float()
def objective(z,truth,px,base,x,cfg):
 heads,query=z
 rank,exposure,conditional,recovery,weak,continuous,within=heads.unbind(2)
 use=base if cfg['mode']=='native'else torch.ones_like(base)
 positive=(truth==1)&use;negative=(truth==0)&use;observed=positive|negative
 def average(v,w):return (v*w).sum()/w.sum().clamp_min(.005)
 def classify(v,y,w):return average(F.binary_cross_entropy_with_logits(v,y.float(),reduction='none'),w)
 def contest(score,mask,gain):
  y=gain*mask
  return average(-F.log_softmax(score.masked_fill(~mask,-1.e4),1),y/y.sum(1,True).clamp_min(.06))
 weight=torch.where(base,1.,cfg['broad'])
 if cfg['rare']>0:
  weight=weight*((4.9-x[...,0].float()).mul(cfg['rare']).exp().clip(.55,3.25))
 value=positive.float()+cfg['weak']*negative
 global_rank=contest(rank,use,value)
 within_role=contest(within,base&use,value)+contest(within,~base&use,value)
 reported=classify(exposure,observed,use*torch.where(observed,weight,.24))
 retrieved=classify(recovery,positive,use*torch.where(positive,weight,.24))
 returned_weak=classify(weak,negative,use*torch.where(negative,weight,.27))
 measured_sign=classify(conditional,positive,observed*weight.sqrt())
 strength=average(F.smooth_l1_loss(continuous,px.float().nan_to_num(),beta=.7,reduction='none'),torch.isfinite(px)*use*weight.sqrt())
 # Two opposite measurements on the same molecule. This term uses no
 # unmeasured negative. Unknown pairs compete only for retrieval credit.
 def oppose(v):
  pos=v.masked_fill(~positive,1.e4).amin(1);neg=v.masked_fill(~negative,-1.e4).amax(1)
  return average(F.softplus(.25+neg-pos),positive.any(1)&negative.any(1))
 select=oppose(conditional+.4*continuous)+.5*oppose(rank)
 # Cross-group calibration and query-level coverage of the new pool.
 role=torch.stack(((positive&base).any(1),(positive&~base).any(1),(negative&base).any(1),(negative&~base).any(1),
   positive.sum(1)>1),1)
 group=classify(query,role,torch.ones_like(query))
 match=positive.any(1)
 # Differentiable reciprocal-rank surrogate for the best known active.
 best=rank.masked_fill(~positive,-1.e4).amax(1,True)
 ahead=torch.sigmoid(((rank-best)/.75).clip(-22.,22.))*(use&~positive)
 rr=average(torch.log1p(ahead.sum(1)),match)
 loss=global_rank+.45*within_role+2.*reported+2.85*retrieved+1.3*returned_weak+cfg['sign']*(measured_sign+.33*strength+.26*select)+.55*group+cfg['rr']*rr
 return loss,torch.stack((loss,global_rank,within_role,reported,retrieved,returned_weak,measured_sign,strength,select,group,rr)).detach()
