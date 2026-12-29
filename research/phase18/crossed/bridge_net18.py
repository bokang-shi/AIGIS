"""Attention over signed donor sets with no target identity lookup."""
import torch
from torch import nn
from torch.nn import functional as F
class Bridge(nn.Module):
 def __init__(self,mode):
  super().__init__()
  assert mode in ('signed','exposure','response','contrast','neutral')
  self.mode=mode
  self.stem=nn.Sequential(nn.Linear(43,48),nn.SiLU(),nn.Linear(48,48),nn.LayerNorm(48))
  self.kv=nn.Linear(48,64)
  self.attn=nn.Parameter(torch.randn(6,32)*.13)
  self.connect=nn.Sequential(nn.Linear(32,32),nn.SiLU(),nn.LayerNorm(32))
  self.decision=nn.Sequential(nn.Linear(6*32+5*10,60),nn.SiLU(),nn.LayerNorm(60),nn.Dropout(.25),nn.Linear(60,1))
  kind=torch.repeat_interleave(torch.arange(5),torch.tensor([24,24,24,24,32]))
  self.register_buffer('kind',F.one_hot(kind,num_classes=5).float(),persistent=False)
  self.register_buffer('mean',self.kind/self.kind.sum(0),persistent=False)
 def forward(self,z):
  x,y=z[:,:,:28],z[:,:,28:]
  if self.mode=='exposure':y=y*0
  if self.mode=='response':x=x*0.
  if self.mode=='neutral':y=torch.cat((y[:,:,:1],y[:,:,1:]*0.),dim=2)
  feat=torch.cat([x,y,self.kind.expand(len(z),-1,-1)],2)
  h=self.stem(feat)
  key,val=self.kv(h).chunk(2,dim=2)
  attention=key@self.attn.T
  if self.training:
   mask=torch.rand((*h.shape[:2],1),device=z.device)<.18
   attention=attention.masked_fill(mask,-100.)
  pool=attention.softmax(dim=1).transpose(1,2)@val
  sparse=self.mean.T@y
  features=torch.cat((self.connect(pool).flatten(1),sparse.flatten(1)*3.),dim=1)
  return self.decision(features).squeeze(-1)
def objective(model,p,y,d,t):
 val=F.binary_cross_entropy_with_logits(p,y)
 if model.mode!='contrast':return val
 # Relative preference for measured alternatives inside a matched
 # training reference. No inter-query operations at inference.
 pair=(y[:,None]>y[None,:]).float()
 eq_d=(d[:,None]==d[None,:]).float();eq_t=(t[:,None]==t[None,:]).float()
 m=pair*(1+32.*eq_d+6.*eq_t)
 rank=(F.softplus(p[None,:]-p[:,None])*m).sum()/m.sum().clamp_min(1.)
 return .38*val+.62*rank
