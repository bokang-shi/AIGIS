"""Multiclass retrieval over complete support, with explicit measured responses.

The reporting channel models all supported targets. The activity and potency
losses are measured-only. Opposite signs on the same ligand are supervised
directly. Unreported targets compete for retrieval but cannot supply signs.
"""
import torch,math
from torch import nn
from torch.nn import functional as F
def project(a,b,c,p):
 return nn.Sequential(nn.Linear(a,b),nn.LayerNorm(b),nn.SiLU(),nn.Dropout(p),nn.Linear(b,c))
def norm(x):
 return F.normalize(x.float(),dim=-1)
class Residual(nn.Module):
 def __init__(self,d,p):
  super().__init__();self.norm=nn.LayerNorm(d);self.a=nn.Linear(d,3*d)
  self.b=nn.Linear(3*d,d);self.drop=nn.Dropout(p)
 def forward(self,x):
  return x+self.b(self.drop(F.gelu(self.a(self.norm(x)))))
class Target(nn.Module):
 def __init__(self,n,width,v,drop):
  super().__init__();self.n=n;self.v=v;self.width=width
  self.ids=nn.Parameter(torch.randn(n,3,width)*.025)
  if v in ('aligned','transfer'):
   self.embed=project(1280,256,width,.13)
   self.keys=nn.Parameter(torch.randn(1,8,width)*.026)
   self.attn=nn.Linear(width,1)
   self.desc=nn.Sequential(Residual(width,drop),nn.LayerNorm(width),nn.Linear(width,3*width))
  self.bias=nn.Parameter(torch.zeros(3,n))
 def forward(self,bundle=None):
  if self.v not in ('aligned','transfer'):return norm(self.ids)
  value,present=bundle
  z=self.embed(value.float()*35.78).float()+self.keys
  if self.training:
   m=torch.rand_like(present,dtype=torch.float32)>.23
   m[:,0]=True
   present=present&m
  alpha=self.attn(z).float().squeeze(-1).masked_fill(~present,-1.e4).softmax(1)
  signal=self.desc((alpha[...,None]*z).sum(1)).reshape(self.n,3,self.width)
  if self.v=='transfer':return norm(signal)
  return norm(norm(self.ids)+.86*norm(signal))
class Offer(nn.Module):
 def __init__(self,v,n=1593,width=160,token=192,drop=.26):
  super().__init__();self.view=v;self.width=width
  self.prints=project(2048,384,token,drop)
  self.dense=project(2816,640,token,drop)
  self.type_code=nn.Parameter(torch.randn(1,6,token)*.039)
  self.gate=nn.Linear(token,1)
  self.mix=project(4*token,768,384,drop)
  self.refine=nn.Sequential(Residual(384,.20),Residual(384,.17),nn.LayerNorm(384),nn.Linear(384,width*3))
  self.target=Target(n,width,v,.19)
  self.offset=nn.Linear(384,2)
  self.temp=nn.Parameter(torch.tensor([3.21,2.47,2.35]))
 def query(self,x,bits):
  p=self.prints(norm(bits)*45.25)
  d=self.dense(x*53.066).float()
  z=torch.cat((d[:,None],p),1).float()+self.type_code
  keep=torch.ones(z.shape[:2],dtype=torch.bool,device=x.device)
  if self.training:
   keep=torch.rand(z.shape[:2],device=x.device)>.185
   keep[:,1]=True
  if self.view=='finger':keep[:,0]=False
  if self.view=='graph':keep[:,0]=True;keep[:,1:]=False
  u=self.gate(z).float().squeeze(-1).masked_fill(~keep,-1.e4).softmax(1)
  h=(z*u[...,None]).sum(1);peak=z.masked_fill(~keep[...,None],-1.e4).amax(1)
  anchor=torch.where(keep[:,:1],d,h)
  v=self.mix(torch.cat([h,peak,anchor,anchor*h],1))
  return norm(self.refine(v).reshape(len(x),3,self.width)),self.offset(v).float()
 def decode(self,q,p):
  token,offset=q
  raw=torch.bmm(token.transpose(0,1),p.permute(1,2,0)).float()
  logits=raw*self.temp.clamp(1.4,4.1).exp()[:,None,None]+self.target.bias[:,None,:]
  return logits[0],logits[1]+offset[:,:1],logits[2]+offset[:,1:]
 def forward(self,x,bits,protein=None):
  return self.decode(self.query(x,bits),self.target(protein))
def criterion(p,tgt,amount,use,support,style):
 obs,sign,px=p
 active=(tgt==1);weak=(tgt==0);known=active|weak
 m=use[None,:]
 def avg(x,v):return (x*v).sum()/v.sum().clamp_min(1.)
 lograte=(support.float().clamp_min(1.).log()-5.).clip(-4.,5.)[None]
 adj=0. if style not in ('tail','transfer')else .42
 weight=torch.exp(-(.12 if not adj else .19)*lograte)
 # Giving each ligand one report vote avoids a very large panel dominating.
 rank=obs+adj*lograte
 def compete(score,gain):
  z=F.log_softmax(score.masked_fill(~m,-1.e4),1)
  return avg(-z,gain/gain.sum(1,True).clamp_min(.01))
 exposure=compete(rank,known.float())
 # Rank by total retrieved activity as well as simple observation.
 conditional=rank-F.softplus(-sign)
 credit=compete(conditional,active.float())
 truth=active.float()
 sign_loss=avg(F.binary_cross_entropy_with_logits(sign,truth,reduction='none'),known*weight)
 measured=torch.isfinite(amount)
 numeric=avg(F.smooth_l1_loss(px,amount.nan_to_num(),reduction='none',beta=.75),measured*weight)
 both=active.any(1)&weak.any(1)
 def opposite(score):
  a=score.masked_fill(~active,1.e4).amin(1);w=score.masked_fill(~weak,-1.e4).amax(1)
  return avg(F.softplus(.45+w-a),both)
 selective=opposite(sign+.35*px)+.35*opposite(conditional)
 loss=exposure+credit*.83+.78*sign_loss+.39*numeric+.21*selective
 if style=='measured':loss=.67*exposure+.44*credit+1.85*sign_loss+.88*numeric+.41*selective
 if style=='transfer':loss=1.10*exposure+credit*.78+.63*sign_loss+.21*numeric+.26*selective
 best=conditional.masked_fill(~m,-1.e4).argmax(1)
 lead=avg(active.gather(1,best[:,None]).squeeze(1),active.any(1))
 return loss,torch.stack((loss,exposure,credit,sign_loss,numeric,selective,lead)).detach()
