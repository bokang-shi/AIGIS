"""Contextual molecular interactions for measured sign, potency and retrieval.

The reporting objective has an explicit competition set. Only measured pairs
supply signs. The two kinds of opposition losses use observed switches within
one ligand or one study/endpoint and receptor, never sampled non-interactions.
"""
import torch,math
from torch import nn
import torch.nn.functional as f
def body(m,h,d,drop):
 return nn.Sequential(nn.Linear(m,h),nn.LayerNorm(h),nn.SiLU(),nn.Dropout(drop),nn.Linear(h,d))
def summary(x,m,g):
 w=g(x).float().squeeze(2).masked_fill(~m,-10000.)
 return (x.float()*w.softmax(1)[:,:,None]).sum(1)
def normal(x):
 return f.normalize(x.float(),dim=-1)
class PairModel(nn.Module):
 def __init__(self,n=1593,d=128,view='full',drop=.24):
  super().__init__();self.view=view;self.d=d
  self.mol=body(2816,512,d,drop);self.fp=body(2048,256,d,drop)
  self.prot=body(1280,256,d,.15)
  self.qtoken=nn.Parameter(torch.randn(1,6,d)*.05)
  self.ptoken=nn.Parameter(torch.randn(1,8,d)*.05)
  self.qgate=nn.Linear(d,1);self.pgate=nn.Linear(d,1)
  self.qproj=nn.Linear(d,d);self.pproj=nn.Linear(d,d)
  self.qrec=nn.Linear(d,d);self.prec=nn.Linear(d,d)
  self.tags=nn.Embedding(n,d)
  nn.init.normal_(self.tags.weight,std=.18)
  self.decision=body(6*d+8,256,4,drop)
  self.pmain=nn.Linear(d,2);self.qmain=nn.Linear(d,2)
  self.bias=nn.Parameter(torch.zeros(n))
  self.scale=nn.Parameter(torch.tensor(2.95))
 def ligand(self,x,bits):
  # Six separate ligand tokens. Only the full-width view is pre-whitened.
  v=self.mol(x*53.1)[:,None]
  p=self.fp(f.normalize(bits,dim=2)*45.25)
  tokens=torch.cat((v,p),1).float()+self.qtoken
  keep=torch.ones(tokens.shape[:2],device=x.device,dtype=torch.bool)
  if self.view=='latent':keep[:,1:]=False
  if self.view=='print':keep[:,0]=False
  if self.training and self.view not in ('latent','print'):
   keep[:,1:]&=torch.rand((len(x),5),device=x.device)>.14
  q=summary(tokens,keep,self.qgate)
  return self.qrec(q),normal(self.qproj(tokens)),keep
 def receptor(self,values,present,kinds,index=None):
  if index is not None:
   tag=self.tags(index).float()
  elif self.view=='identity':raise ValueError('An identity model only scores the historical support set')
  if self.view=='identity':
   tokens=tag[:,None].expand(-1,8,-1);keep=torch.ones_like(present)
  else:
   keep=present
   if self.view=='sequence':keep=keep&(kinds<2)[None]
   if self.view=='pocket':keep=keep&(kinds!=3)[None]
   values=values.float()
   tokens=self.prot(values*35.78).float()+self.ptoken
   if self.training:
    r=torch.rand(keep.shape,device=values.device)>.16;r[:,0]=True
    keep=keep&r
  a=summary(tokens,keep,self.pgate)
  if self.view=='hybrid'and index is not None:a=a+tag
  return self.prec(a),normal(self.pproj(tokens)),keep
 def retrieve(self,q,p,idx=None):
  s=(normal(q[0])@normal(p[0]).T).float()*self.scale.clamp(2.3,4.1).exp()
  if idx is not None and self.view in ('identity','hybrid'):s=s+self.bias[idx]
  return s
 def pair(self,q,p,iq,it):
  # All token-to-token compatibility scores are label-free. Four attention
  # subspaces compete independently; both directions are retained.
  u,r,mask=q;v,s,ok=p
  u=u[iq].float();v=v[it].float();r=r[iq];s=s[it];mask=mask[iq];ok=ok[it]
  a=r.view(len(iq),6,4,-1).transpose(1,2)
  b=s.view(len(iq),8,4,-1).transpose(1,2)
  mat=(a@b.transpose(2,3)).float()*27.
  valid=mask[:,None,:,None]&ok[:,None,None,:]
  w=mat.masked_fill(~valid,-1.e4)
  weight=w.flatten(2).softmax(2).view_as(w)
  att_q=(a*weight.sum(3)[...,None]).sum(2)
  att_t=(b*weight.sum(2)[...,None]).sum(2)
  att=(att_q*att_t).flatten(1)*self.d
  aligned=(a*(weight@b).float()).sum(2).flatten(1)*self.d
  peak=w.amax((2,3));mass=(mat*weight).sum((2,3))
  z=torch.cat((u,v,u*v,(u-v).abs(),att,aligned,peak,mass),1)
  h=self.decision(z).float()
  base=self.pmain(v).float()+self.qmain(u).float()
  return torch.cat((h[:,:2]+base,h[:,2:]),dim=1)
def calc(model,batch,bio,lookup,src,view,weight,drop_pair=False):
 # First n positions are an unbiased draw of reported consistent pairs.
 # Additional examples offer sign-changing contrasts and do not affect
 # the reported-pair propensity objective.
 n,ns,nl,mol,bits,t,y,px=batch
 e=model.ligand(mol,bits)
 p=model.receptor(*bio,lookup)
 scores=model.retrieve((e[0][:n],),p,lookup)
 y0=y[:n];o=t[:n]
 prob=f.cross_entropy(scores,o,reduction='none')
 retrieval=(prob*(.5+.65*y0)*weight[o]).mean()
 ids=torch.arange(len(t),device=t.device)
 pred=model.pair(e,p,ids,t)
 sign,continuous,preference,delta=pred.T
 active=sign+.18*continuous+.18*preference
 values=f.binary_cross_entropy_with_logits(sign[:n],y0,reduction='none')
 classify=(values*weight[o]).mean()
 ok=torch.isfinite(px);gold=px.nan_to_num()
 potency=(f.smooth_l1_loss(continuous,gold,beta=.65,reduction='none')*ok).sum()/ok.sum().clamp_min(1)
 def paired(x):
  a,b,c,d=x[n:].split((ns,ns,nl,nl));return f.softplus(b-a).mean(),f.softplus(d-c).mean()
 cell,within=paired(active)
 diff_a,diff_b=paired(preference+.25*delta)
 z=ns+nl
 extra=(f.binary_cross_entropy_with_logits(sign[n:],y[n:])if z else 0.)
 if view=='quantitative':
  loss=.16*retrieval+classify+1.20*potency+.28*extra+.43*cell+.38*within+.12*(diff_a+diff_b)
 elif view=='assay':
  loss=.016*retrieval+classify+.38*potency+.32*extra+.80*cell+.78*within+.32*(diff_a+diff_b)
 elif view=='nominate':
  loss=1.2*retrieval+.55*classify+.19*potency+.15*extra+.14*cell+.2*within
 elif drop_pair or view=='unpaired':
  loss=.38*retrieval+classify+.50*potency
 else:
  loss=.38*retrieval+classify+.50*potency+.32*extra+.56*cell+.51*within+.18*(diff_a+diff_b)
 return loss,torch.stack([loss,retrieval,classify,potency,cell,within,((sign[:n]>0)==(y0>0)).float().mean(),(scores.argmax(1)==o).float().mean()]).detach()
