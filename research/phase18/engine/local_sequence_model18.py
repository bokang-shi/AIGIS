"""Molecular-view queries against learned residue and whole-chain features.

No receptor lookup table. The only learned coefficients shared with the
contact task are the molecule and protein encoders and selected score heads.
"""
import math
from typing import NamedTuple
import torch
from torch import nn
from torch.nn import functional as F
from local_sequence_data18 import GENERAL,NEAR,WIDTH,K
MODES=('bound','rotation','scramble','global','assays_only','sequence','no_binding_loss','contrast','report')
DEPTH=64
PARTS=6
class RCode(NamedTuple):
  tokens:torch.Tensor
  whole:torch.Tensor
  sign:torch.Tensor
  contact:torch.Tensor
  direction:torch.Tensor
  interface:torch.Tensor
  seen:torch.Tensor
class QCode(NamedTuple):
  query:torch.Tensor
  whole:torch.Tensor
  sign:torch.Tensor
  contact:torch.Tensor
  direction:torch.Tensor
  local:torch.Tensor
  occupancy:torch.Tensor
class Votes(NamedTuple):
  observed:torch.Tensor
  sign:torch.Tensor
  structural:torch.Tensor
  regional:torch.Tensor

def unit(x):return F.normalize(x,dim=-1,eps=1.e-5)
def block(a,b,c,p=.20):
 return nn.Sequential(nn.Linear(a,b),nn.LayerNorm(b),nn.GELU(),nn.Dropout(p),nn.Linear(b,c))
class Molecule(nn.Module):
 def __init__(self):
  super().__init__()
  self.register_buffer('powers',torch.tensor([1<<j for j in range(8)],dtype=torch.uint8))
  self.bits=nn.Parameter(torch.empty(5,2048,128).normal_(0.,.05))
  self.normal=nn.LayerNorm(128)
  self.dense=block(384,176,128,.30)
  self.reduce=block(128,72,PARTS,.23)
  self.mix=block(256,232,DEPTH*6,.25)
  self.view=nn.Sequential(nn.Dropout(.22),nn.Linear(128,DEPTH))
  self.occupancy=nn.Linear(128,PARTS)
 def forward(self,fingerprints,dense=None):
  n=len(fingerprints)
  x=fingerprints[:,:,:,None].bitwise_and(self.powers).ne(0).reshape(n,5,2048).float()
  a=F.dropout(x,.15,self.training)
  views=F.gelu(self.normal(torch.bmm(a.transpose(0,1),self.bits).transpose(0,1)))
  if dense is not None:
   z=self.dense(dense)
   if self.training:z=z*(torch.rand((n,1),device=x.device)>.35)
  else:z=x.new_zeros(n,128)
  votes=torch.cat((views,z[:,None]),1)
  pooled=votes.mean(1)
  h=self.mix(torch.cat((pooled,votes.amax(1)),1))
  query,g,s,c,v,l=h.chunk(6,1)
  attention=self.reduce(votes).softmax(1).transpose(1,2)
  tokens=self.view(attention@votes)
  return QCode(unit(query[:,None]+tokens),unit(g),unit(s),unit(c),unit(v),unit(l),self.occupancy(pooled))

class Residue(nn.Module):
 def __init__(self):
  super().__init__()
  self.embedding=nn.Embedding(27,16,padding_idx=0)
  self.segment=nn.Sequential(nn.Linear(K*16,96),nn.LayerNorm(96),nn.SiLU())
  self.flank=nn.Sequential(nn.Dropout(.11),nn.Linear(96,96),nn.LayerNorm(96),nn.SiLU())
  self.chemical=nn.Linear(96,DEPTH)
  self.queries=nn.Parameter(torch.empty(PARTS,96).normal_(0.,.08))
  self.key=nn.Linear(96,96,bias=False)
  self.gate=nn.Parameter(torch.tensor([-3.,-1.25,.15,1.15,2.25,4.0]))
  self.aggregate=nn.Sequential(nn.Linear(96,DEPTH),nn.LayerNorm(DEPTH),nn.SiLU())
  self.profile=block(1280,236,192,.3)
  self.context=block(192+96*2,188,DEPTH*5,.23)
  self.adapter=block(192,144,DEPTH*PARTS,.15)
 def forward(self,bank,ids,mode):
  # Windows are generated lazily. Unobserved sites contribute no tokens.
  # Receptor order does not affect the output.
  device=ids.device
  x=bank.esm[ids].float()
  if mode=='sequence':x=torch.zeros_like(x)
  z=self.profile(F.dropout(x,.17,self.training))
  centre=(bank.rotated if mode=='rotation'else bank.centres)[ids].long()
  live=centre>=0
  if mode=='assays_only' or mode=='global':
   live=live.clone();live[:,GENERAL:]=False
  pos=centre[:,:,None]+bank.span
  valid=(pos>=0)&(pos<bank.length[ids,None,None])&live[:,:,None]
  addr=torch.where(valid,pos+bank.offset[ids,None,None],0)
  if mode=='scramble':addr=bank.permutation[addr].long()
  codes=torch.where(valid,bank.sequence[addr],0).long()
  hidden=self.segment(self.embedding(codes).flatten(2))
  local=hidden+self.flank(hidden)
  if mode=='global':local=torch.zeros_like(local)
  if self.training:
   # No sequence disappears even for a two-residue chain.
   drop=torch.rand(live.shape,device=device)<.10
   drop[:,0]=False
   live_pool=live&~drop
  else:live_pool=live
  raw=self.key(local)@self.queries.T
  logits=raw+(bank.empirical[None,:,None]*self.gate[None,None,:])
  alpha=logits.masked_fill(~live_pool[:,:,None],-1.e4).softmax(1)
  parts=alpha.transpose(1,2)@local
  observed=live_pool.float()[:,:,None]
  average=(observed*local).sum(1)/observed.sum(1).clamp_min(1.)
  high=local.masked_fill(~live_pool[:,:,None],-1.e4).amax(1)
  global_code=self.context(torch.cat([z,average,high],1))
  token,g,s,c,v=global_code.chunk(5,1)
  tokens=self.aggregate(parts)+token[:,None]+self.adapter(z).view(-1,PARTS,DEPTH)
  return RCode(unit(tokens),unit(g),unit(s),unit(c),unit(v),
      unit(self.chemical(local[:,GENERAL:])),live[:,GENERAL:])

class Learner(nn.Module):
 def __init__(self,mode):
  super().__init__();assert mode in MODES
  self.mode=mode;self.receptor=Residue();self.ligand=Molecule()
  self.scale=nn.Parameter(torch.tensor([2.0,1.86,1.5,1.35,1.45]))
  self.bias=nn.Parameter(torch.tensor([.64]))
  self.conditional=block(DEPTH*3,96,4,.17)
 def response(self,q,r,targets):
  g=q.direction;h=r.direction[targets]
  return self.conditional(torch.cat((g,h,g*h),1))
 def scores(self,q,r):
  # Distinct parts carry different conditional queries. Compare with the
  # exact complete set of selected proteins, with no cross-query features.
  scale=self.scale.clamp(.50,3.65).exp()
  local=torch.bmm(q.query.transpose(0,1),r.tokens.permute(1,2,0)).permute(1,2,0)
  shift=q.occupancy.log_softmax(1)[:,None]
  interaction=(local*scale[0]+shift).logsumexp(-1)
  whole=q.whole@r.whole.T
  molecular=q.contact@r.contact.T
  observed=interaction+scale[1]*whole
  sign=(q.sign@r.sign.T)*scale[2]+self.bias[0]
  structural=interaction+scale[3]*molecular+.25*scale[1]*whole
  return Votes(observed,sign,structural,interaction)
 def forward(self,bank,batch):
  a=batch.assay;c=batch.contact
  r=self.receptor(bank,batch.proteins,self.mode)
  x=self.ligand(bank.fps[bank.ligand[a]],bank.molecules[bank.ligand[a]].float())
  z=self.ligand(bank.fp[bank.entity[c]])
  direct=self.scores(x,r);contact=self.scores(z,r)
  p=self.response(x,r,batch.known)
  # The selector compares contact centres within the SAME protein.
  logits=(r.interface[batch.bound]*z.local[:,None]).sum(2)*self.scale[4].clamp(1.,3.9).exp()
  mask=r.seen[batch.bound]
  return direct,contact,p,logits.masked_fill(~mask,-1.e4)

def objective(model,bank,batch):
 s,c,r,region=model(bank,batch)
 i=batch.assay;j=batch.contact;dst=batch.known;src=batch.bound
 wa=bank.weights[i]
 wc=bank.cweight[j]
 response=bank.response[i];ok=response>=0
 active=response==1
 def avg(u,w):return (u*w).sum()/w.sum().clamp_min(.01)
 def target(u,k):return u.gather(1,k[:,None]).flatten()
 def choice(z,k,q,admit,w):
  # q approximates the inclusion probability of a batch target.
  score=z-q.clamp_min(1.e-5).log()[None]
  score=score.masked_fill(~admit[None],-1.e4)
  return avg(-target(score.log_softmax(1),k),w)
 def contrast(z,k,w):
  return avg(-target(z.log_softmax(0),k),w)
 event=choice(s.observed,dst,batch.a_probability,batch.observed,wa)
 gain=choice(s.observed+F.logsigmoid(s.sign),dst,batch.a_probability,batch.observed,wa*active)
 rev=contrast(s.observed,dst,wa)
 sign=avg(F.binary_cross_entropy_with_logits(target(s.sign,dst)+.5*r[:,0],active.float(),reduction='none'),wa*ok)
 px=F.smooth_l1_loss(r[:,1:],(bank.potency[i]-6.5)/1.6,reduction='none')
 measured=bank.measured[i]&ok[:,None]
 amount=avg(px,wa[:,None]*measured)
 mapped=choice(c.structural,src,batch.c_probability,batch.structural,wc)
 reverse=contrast(c.structural,src,wc)
 # Conditional registration is a censored, many-residue supervision task.
 # If there is only one site, the selector has no negative reference.
 truth=bank.interface[j]
 miss=(region> -1.e3)&~truth
 both=miss.any(1)&truth.any(1)
 support=region.masked_fill(~truth,-1.e4).logsumexp(1)-truth.sum(1).clip(min=1).log()
 negative=region.masked_fill(~miss,-1.e4).logsumexp(1)-miss.sum(1).clip(min=1).log()
 placement=avg(F.softplus(negative-support),both*wc)
 if model.mode=='report':human=event+.20*rev
 elif model.mode=='contrast':human=.54*event+.46*gain+.86*rev+1.48*sign+.42*amount
 else:human=.65*event+.35*gain+.21*rev+1.35*sign+.38*amount
 value=human
 if model.mode!='assays_only':value=value+.74*mapped+.41*reverse
 if model.mode not in ('no_binding_loss','assays_only','global'):value=value+.63*placement
 return value,torch.stack((value,event,gain,rev,sign,amount,mapped,reverse,placement)).detach()
