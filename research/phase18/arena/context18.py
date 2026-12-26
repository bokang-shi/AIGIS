"""Shared receptor scores with variable support, query conditioning and competing alternatives."""
import torch
from torch import nn
import torch.nn.functional as F
from bank18 import FIELDS,PAST,RECENT
FAMILIES=('density','context','roles','coarse','blind')
MODES=('score','response','burden')
def maskavg(v,mask):
 h=v.float().masked_fill(~mask,-1.e6).softmax(1)*mask
 return h/(h.sum(1,keepdim=True).clamp_min(.0001))
class Compete(nn.Module):
 def __init__(self,family,width=48):
  super().__init__()
  assert family in FAMILIES
  self.family=family;self.local=family=='density';self.roles=family=='roles'
  self.register_buffer('scale',torch.tensor([
   .16,1.,1.,.4,2.7,.68,1.,2.,3.,2.7,2.7,1., # older
   2.7,2.7,2.7,2.7,1.8,.64,.64,.64,.18,.18,.18, # recent
   1.,1.,1.,1.,1.]))
  self.enc=nn.Sequential(nn.Linear(FIELDS+20,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU())
  if not self.local:
   self.address=nn.Linear(width,3)
   self.interpret=nn.Sequential(nn.Linear(width*3,width*2),nn.LayerNorm(width*2),nn.SiLU(),nn.Linear(width*2,width*2+4))
   self.update=nn.Sequential(nn.Linear(width*2,width),nn.SiLU(),nn.Dropout(.075),nn.Linear(width,width))
  self.score=nn.Sequential(nn.Linear(width,32),nn.SiLU(),nn.Linear(32,5))
  self.register_buffer('bias',torch.tensor([-6.25,.65,-6.6,-7.35,0.]))
 def features(self,u,valid,known):
  x=u.float()
  if self.family=='coarse':
   x=x.clone();x[:,:,7:12]=0.
  if self.family=='blind':
   x=x.clone();x[:,:,PAST+RECENT:]=0.
  if self.training and not self.local:
   # Drop whole prior routes at the same time across a molecule, never a single label.
   x=x.clone()
   x[:,:,23:]*=(torch.rand((len(x),1,5),device=x.device)>.07)
  r=x[:,:,:PAST];v=x[:,:,PAST:PAST+RECENT];prior=x[:,:,23:]
  near=r[:,:,4];active=r[:,:,9];weak=r[:,:,10]
  amount=v[:,:,0];p=v[:,:,1];w=v[:,:,2]
  score=r[:,:,1]+r[:,:,7]
  exists=v[:,:,8]>0
  rel=torch.stack([near,active,amount,p,r[:,:,6],score*near,prior[:,:,:3].amax(2)],2)
  winner,second=rel.masked_fill(~valid[:,:,None],-100.).topk(2,dim=1).values.unbind(1)
  dif=(rel-torch.where(rel==winner[:,None],second[:,None],winner[:,None])).clamp(-1.5,1.5)
  simple=torch.stack([known.float(),exists.float(),(~known&exists).float(),(active-weak)*4.,(p-w)*4.,
    (amount-near)*2.,(score*.5+.5).clamp(0.,1.),score*near,torch.minimum(near,amount)*3.,
    (v[:,:,6]-v[:,:,7]).clamp(-3.,3.),(prior>.99).sum(2).float()/3.,prior.sum(2)*.35,
    torch.maximum(near,amount)*2.],2)
  return torch.cat([x*self.scale,simple,dif*2.],2)
 def forward(self,u,valid,known):
  z=self.enc(self.features(u,valid,known))
  if not self.local:
   raw=self.address(z)
   scope=torch.stack((valid,valid&known,valid&~known),2)
   key=maskavg(raw,scope).to(z.dtype)
   p=torch.bmm(key.transpose(1,2),z).flatten(1)
   a,b,pri=self.interpret(p).split((z.shape[2],z.shape[2],4),1)
   measure=(z*a.tanh()[:,None]+b[:,None])
   z=z+self.update(torch.cat([z,measure],2))
  out=self.score(z).float()+self.bias
  if not self.local:
   delta=torch.where(known,pri[:,0:1],pri[:,1:2]).float()
   activity=torch.where(known,pri[:,2:3],pri[:,3:4]).float()
   out=out+torch.stack([delta,activity,delta+.5*activity,delta-.5*activity,delta+.5*activity],2)
  return out
def loss(out,y,valid,known,exposure,role):
 measured=(y!=0)&valid;active=(y>0)&valid;weak=(y<0)&valid
 obs,c,a,w,r=out.unbind(2)
 def bce(f,b,mask):
  return (F.binary_cross_entropy_with_logits(f,b.float(),reduction='none')*mask).sum(1)
 def choose(f,label,where):
  n=label.sum(1).clamp_min(1.)
  return -(F.log_softmax(f.masked_fill(~where,-1.e6),1)*label).sum(1)/n
 # Only measured, unambiguous activity or weakness enters the response loss.
 objective=.52*bce(obs,measured,valid)+1.65*bce(c,active,measured)+.54*bce(a,active,valid)+.54*bce(w,weak,valid)
 obj=objective/measured.sum(1).float().clamp_min(1.)**.55
 listloss=choose(r,active,valid)+.3*choose(obs,measured,valid)
 wt=exposure
 if role:
  # Separate the loss for conditional retrieval within one evidence class.
  within=0.
  for allowed in (known,~known):
   within=within+choose(r+.5*F.logsigmoid(c),active&allowed,valid&allowed)
  listloss=.50*listloss+.95*within
  rare=(measured&~known).any(1)
  wt=wt*torch.where(rare,2.5,1.)
 return ((obj+2.2*listloss)*wt).sum()/wt.sum().clamp_min(.01)
def posterior(logits):
 observed,c,active,weak,rank=logits.unbind(2)
 a=.5*(active.sigmoid()+observed.sigmoid()*c.sigmoid())
 w=.5*(weak.sigmoid()+observed.sigmoid()*(-c).sigmoid())
 u=.48*rank+.52*torch.log(a.clamp_min(1.e-10))
 return torch.stack([u,torch.log(a.clamp_min(1.e-10))+.7*F.logsigmoid(c),a-.40*w],2)
