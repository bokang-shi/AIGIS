"""Three-population molecular contest and response critic.

One model scores candidates local to the first 48 neighbours, candidates
elsewhere in the historical molecule bank, and additional neural proposals.
The positions of supported and newly admitted receptors are learnt jointly.
"""
import torch,math
from torch import nn
from torch.nn import functional as F
from metric_network18 import gather
OLD=64
def ff(a,b,c,p=.16):
 return nn.Sequential(nn.Linear(a,b),nn.LayerNorm(b),nn.SiLU(),nn.Dropout(p),nn.Linear(b,c))
def mask_max(values,mask):
 return values.masked_fill(~mask[:,:,None],-12.).amax(1)
def relative(v,all_mask):
 return (v-mask_max(v,all_mask)[:,None]).clamp(-8,0)
def groups(direct,k):
 t=torch.arange(k,device=direct.device)[None,:]
 a=F.pad(direct,(0,k-OLD))
 b=(~a)&(t<OLD)
 c=(t>=OLD).expand_as(a)
 return torch.stack([a,b,c],2)
class Compress(nn.Module):
 def __init__(self,d,p):
  super().__init__()
  self.keys=nn.Linear(d,3)
  self.query=ff(3*d,d*2,d,p)
  self.update=ff(d*4,d*2,d,p)
  self.norm=nn.LayerNorm(d)
 def forward(self,v,m):
  x=self.norm(v)
  keep=m.any(2)
  weights=self.keys(x).float().masked_fill(~m,-1.e4).softmax(1)*m
  at=(weights.transpose(1,2)@x).float()
  context=self.query(at.flatten(1))[:,None].expand_as(x).float()
  own=(m.float()@at).float()
  return v+self.update(torch.cat([x,x-own,own,context],2))
class Critic(nn.Module):
 def __init__(self,mode,d=80,p=.18):
  super().__init__()
  self.mode=mode
  self.register_buffer('mean',torch.zeros(59))
  self.register_buffer('scale',torch.ones(59))
  self.fields=ff(40*2,144,d,p)
  self.cross=ff(19*2+12,112,d,p)
  self.direct=ff(3*27,112,d,p)
  self.combine=ff(5*d+8,192,d,p)
  self.first=Compress(d,p);self.second=Compress(d,p)
  self.response=ff(d,d,7,p)
  self.calibrate=ff(d*3,128,7,p)
 @torch.no_grad()
 def normalize(self,fields,u):
  total=0.;square=0.;n=0
  for start in range(0,len(fields),1024):
   z=torch.cat([fields[start:start+1024],u[start:start+1024]],2)
   if self.mode=='restricted':z=z[:,:OLD]
   z=z.reshape(-1,z.size(2)).float()
   total=total+z.sum(0);square=square+z.square().sum(0);n+=len(z)
  self.mean.copy_(total/n);self.scale.copy_((square/n-self.mean.square()).clamp_min(2.e-4).sqrt())
  assert torch.isfinite(self.scale).all()and torch.isfinite(self.mean).all()
 def forward(self,field,teacher,native,address,direct):
  n,k=field.shape[:2]
  role=groups(direct,k)
  if self.mode=='restricted':role=role&~role[:,:,-1:]
  valid=role.any(2)
  r=field.float();t=teacher.float()
  usable=t[...,-1]>0
  a=((r-self.mean[:40])/self.scale[:40]).clip(-7,7)
  b=((t-self.mean[40:])/self.scale[40:]).clip(-7,7)
  # Intentionally absent support in cross-fitted teachers triggers a
  # missing-evidence flag. Do not use a random vector for such receptors.
  b=b*usable[...,None]
  evidence=t[:,:,:-1].reshape(n,k,6,3)
  logobs,sign,px=evidence.unbind(3)
  score=(logobs-F.softplus(-sign-.18*px)).clip(-20.,.0)
  pool=score.masked_fill(~(usable&valid)[...,None],-1.e3)
  contacts=(pool.softmax(1)*(usable&valid)[...,None]).sqrt()
  rr=(pool-pool.amax(1,True)).clip(-10.,0.)*.2
  neural=torch.cat([b,relative(b,valid&usable),contacts,rr],2)*usable[...,None]
  anatomical=torch.cat([a,relative(a,valid)],2)
  v,ok=gather(native,address)
  local=torch.cat([v,ok[...,None].float(),(ok/(1.+address.float()))[...,None]],3).flatten(2)
  local=F.pad(local,(0,0,0,k-OLD))
  rows=role.to(torch.float32)
  offer_rank=(rows.cumsum(1)*rows).sum(2)
  # Never expose supplementary neural ordering in the geometry-only arm.
  via=self.mode!='no_teacher'
  if not via:
   neural=torch.zeros_like(neural)
   offer_rank=torch.where(role[:,:,2],torch.full_like(offer_rank,16.),offer_rank)
   usable=torch.zeros_like(usable)
  if self.mode=='only_teacher':
   anatomical=torch.zeros_like(anatomical);local=torch.zeros_like(local)
  num=F.pad(ok.sum(2).float()/3,(0,k-OLD))
  small=(r[:,:,0]<4.).float()
  if self.mode=='only_teacher':num=num*0;small=small*0
  flags=torch.cat((rows,torch.stack([usable.float(),num,small,1./(1.+offer_rank),offer_rank.log1p()*.25],2)),2)
  x=self.fields(anatomical);z=self.cross(neural);l=self.direct(local)
  v=self.combine(torch.cat((x,z,l,x*z,z*l,flags),2))
  v=self.second(self.first(v,role),role).float()
  group=torch.cat([mask_max(v,role[:,:,j]).clip(min=-5.)for j in range(3)],1)
  return self.response(v).float(),self.calibrate(group).float()
def criterion(output,sign,amount,values,direct,mode):
 h,g=output
 compete,seen,polarity,active,weak,quantity,local=h.unbind(2)
 scope=groups(direct,sign.size(1))
 if mode=='restricted':scope=scope&~scope[:,:,2:]
 good=scope.any(2);yes=good&(sign==1);no=good&(sign==0);reported=yes|no
 def avg(x,w):return (x*w).sum()/w.sum().clamp_min(.02)
 def logistic(x,y,w):
  return avg(F.binary_cross_entropy_with_logits(x,y.float(),reduction='none'),w)
 def listwise(x,m,mass):
  v=mass*m
  return avg(-F.log_softmax(x.masked_fill(~m,-1.e4),1),v/v.sum(1,True).clamp_min(.01))
 strength=2.35 if mode=='rescue'else 1.45
 weight=torch.where(scope[:,:,2],strength,1.)
 if mode in ('rescue','tail'):
  weight=weight*((5.1-values[:,:,0].float())*.20).exp().clip(.58,2.90)
 relevance=yes.float()+(.0 if mode=='specific'else .14)*no
 rank=listwise(compete,good,relevance)
 role=sum(listwise(local,scope[:,:,j],relevance)for j in range(3))/3.
 empty=torch.full_like(compete,.25)
 recovery=logistic(active,yes,good*torch.where(yes,weight,empty))
 reporting=logistic(seen,reported,good*torch.where(reported,weight,empty))
 cost=logistic(weak,no,good*torch.where(no,weight,empty))
 pattern=logistic(polarity,yes,reported*weight.sqrt())
 value=avg(F.smooth_l1_loss(quantity,amount.float().nan_to_num(),beta=.65,reduction='none'),torch.isfinite(amount)*good*weight.sqrt())
 def contrast(x):
  a=x.masked_fill(~yes,1.e4).amin(1);w=x.masked_fill(~no,-1.e4).amax(1)
  return avg(F.softplus(.43+w-a),yes.any(1)&no.any(1))
 opposed=contrast(polarity+.38*quantity)+.4*contrast(compete)
 broad=((yes[...,None]&scope).any(1))
 control=torch.cat((broad,(no[...,None]&scope).any(1),yes.sum(1,True)>1),1)
 context=logistic(g,control,torch.ones_like(g))
 # Smooth AP for the labelled items. Truncate at the longest positive
 # prefix that is defensible in the equal-budget top-ten test.
 top=compete.masked_fill(~yes,-1.e4).topk(4,dim=1).values
 candidates=((compete[:,None]-top[:,:,None])/.78).sigmoid()
 extras=(candidates*(good&~yes)[:,None]).sum(2)
 discount=torch.arange(1,5,device=h.device).float()[None]
 order=avg(torch.log1p(extras/discount),top> -999.)
 rweight=2.05 if mode=='specific'else 1.
 loss=rank+.48*role+2.4*recovery+1.75*reporting+1.2*cost+rweight*(pattern+.4*value+.31*opposed)+.76*context+.44*order
 return loss,torch.stack((loss,rank,role,recovery,reporting,cost,pattern,value,opposed,context,order)).detach()
