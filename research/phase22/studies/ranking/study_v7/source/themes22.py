"""Pre-2024 signed reaction, study themes and chemical mixture of experts.

Historical development benchmark only. Fully supervised by the documented
dated subset of the historical C/P23 bank. No later outcomes are accessed.
"""
import os,sys,gc,hashlib,json,time,math
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
LIGAND='43c583fc86b7d68de74a3c023297d17ef860ef0636a8f7ec21dd4bcdec902a2c'
PROFILE='e87faab2d88c1b4eca7fc1d6cb616ce165332d02e8b36cec5b29cc7003b3dbd3'
FILTER='cab585ee49067bb234f1c82e3d1673f3d128de82159b1afb6bca2670b37d7ff1'
S=2117
def sha(p):
 h=hashlib.sha256()
 with p.open('rb')as f:
  for b in iter(lambda:f.read(2**22),b''):h.update(b)
 return h.hexdigest()
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).view('u1')).hexdigest()
def data(path,h,keys):
 assert sha(path)==h,path
 with np.load(path,allow_pickle=False)as z:return {k:z[k] for k in keys}
def log(*x):print(time.strftime('%Y-%m-%d %H:%M:%S',time.gmtime()),*x,flush=True)
def history(events,mask):
 z=data(events,PROFILE,('fp','protein','eligible','assay_lig','assay_t','assay_e','assay_y','assay_px','assay_year','assay_doc','assay_source'))
 u=data(mask,FILTER,('identity_group','broad_index','temporal_keep'))
 eligible=np.flatnonzero(z['eligible']).astype('i2');assert len(eligible)==S
 use=u['temporal_keep']&z['eligible'][z['assay_t']]
 lig=z['assay_lig'][use];bank=np.searchsorted(u['broad_index'],lig)
 assert np.all(u['broad_index'][bank]==lig)
 alias=u['identity_group'][bank]
 target=np.searchsorted(eligible,z['assay_t'][use])
 active=z['assay_y'][use]
 year=z['assay_year'][use];doc=z['assay_doc'][use]
 assert len(lig)==835271 and year.max()==2023 and year.min()>=1900 and np.isin(active,[0,1]).all()
 # One concordant record per identity and receptor, earliest study kept.
 pair=alias.astype('i8')*S+target
 order=np.lexsort((lig,doc,year,pair));ptr=np.r_[0,np.flatnonzero(np.diff(pair[order]))+1]
 good=np.minimum.reduceat(active[order],ptr)==np.maximum.reduceat(active[order],ptr)
 chosen=order[ptr[good]]
 key,i=np.unique(alias[chosen],return_inverse=True);i=i.ravel()
 route=np.lexsort((lig[chosen],doc[chosen],year[chosen],i))
 start=route[np.r_[0,np.flatnonzero(np.diff(i[route]))+1]]
 representative=lig[chosen[start]]
 m=len(key);n=len(i)
 assert m==440783 and n==690905 and np.unique(pair[chosen]).size==n
 t=target[chosen];y=active[chosen]
 px=z['assay_px'][use][chosen].copy();finite=np.isfinite(px)
 # A drug tested by several studies has one primary theme, from its first
 # document. A ligand does not get one training example per reported assay.
 own=doc[chosen[start]]
 study=doc[chosen]
 count=np.bincount(study);size=np.bincount(own,minlength=len(count))
 # Effective design prevalence is the appearance of active evidence across
 # the report, blended with the repeated testing rate. Rows are normalized.
 d=np.zeros((len(count),S),'f')
 np.add.at(d,(study,t),(.14+.86*y))
 d**=.75;d/=np.maximum(1.e-6,d.sum(1,keepdims=True))
 support=np.bincount(t,minlength=S);freq=np.bincount(t,y,minlength=S)
 assert np.all(d.sum(1)[own]>.995)
 info=dict(history=m,events=n,active=int(y.sum()),measured=int(support.astype(bool).sum()),
     studies=len(np.unique(study)),dated=[int(year.min()),int(year.max())],missing_px=int((~finite).sum()),
     ordered={k:digest(v)for k,v in [('i',i),('t',t),('y',y),('representative',representative),('documents',own)]})
 protein=z['protein'][eligible].astype('f')
 out=NS(eligible=eligible,info=info,n=m,lig=representative,doc=own,material=protein,frequency=support,
     i=i,t=t,y=y,px=px,own=own,source=z['assay_source'][use][chosen[start]],density=size[own],themes=d,
     query=z['fp'],sign=np.log((1+freq)/(1+support-freq)).astype('f'))
 return out
def push(row,dtype,device):return torch.as_tensor(row,dtype=dtype,device=device)
def store(u,device,smoke=False):
 # Sparse training records expanded for the current minibatch only.
 n=u.n if not smoke else 2600
 count=np.bincount(u.i,minlength=u.n)
 starts=np.cumsum(np.r_[0,count]);assert np.all(np.diff(u.i)>=0)
 take=int(starts[n]);local=np.arange(take)-starts[u.i[:take]]
 def index(a,dtype):return push(a,dtype,device)
 def dense(a,dtype):
  v=np.zeros((n,int(count[:n].max())),dtype=a.dtype)
  v[u.i[:take],local]=a[:take];return index(v,dtype)
 b=NS(n=n,mask=dense(np.ones_like(u.i,dtype=bool),torch.bool),index=dense(u.t,torch.long),
      active=dense(u.y,torch.float),known=dense(np.isfinite(u.px),torch.bool),
      potency=dense(np.nan_to_num(u.px-6.0,nan=0.,neginf=-4.,posinf=4.).clip(-4,4),torch.float),
      size=index(u.density[:n],torch.float),source=index(u.source[:n],torch.float),
      code=index(u.own[:n],torch.long),query=index(u.query,torch.uint8),sign=index(u.sign,torch.float))
 b.material=index(u.material,torch.float)
 if smoke:
  _,inv=np.unique(u.own[:n],return_inverse=True)
  b.themes=index(u.themes[np.unique(u.own[:n])],torch.float)
  b.code=index(inv.ravel(),torch.long)
 else:b.themes=index(u.themes,torch.float)
 return b
def unpack(x):
 # Frozen packed-bit order across library, transfer and inference.
 a=torch.arange(8,dtype=torch.uint8,device=x.device)
 return ((x.unsqueeze(-1)>>a)&1).flatten(-2).float()
class Cell(nn.Module):
 def __init__(self,d,p):
  super().__init__()
  self.g=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d*2),nn.GLU(),nn.Dropout(p),nn.Linear(d,d))
 def forward(self,x):return x+self.g(x)
class Themes(nn.Module):
 def __init__(self,width=768,lanes=192,rank=192,drop=.26,layers=3,views=5):
  super().__init__()
  self.rank=rank;self.lanes=lanes;self.views=views
  self.stem=nn.Parameter(torch.empty(views,2048,lanes))
  nn.init.normal_(self.stem,std=1./math.sqrt(120))
  self.normal=nn.LayerNorm(lanes)
  self.vote=nn.Sequential(nn.Linear(lanes,64),nn.SiLU(),nn.Linear(64,1))
  self.scatter=nn.Sequential(nn.Linear(views*lanes,width),nn.LayerNorm(width),nn.SiLU(),nn.Dropout(drop))
  self.stack=nn.Sequential(*(Cell(width,drop)for _ in range(layers)),nn.LayerNorm(width))
  self.head=nn.Linear(width,5*rank)
  self.expert=nn.Sequential(nn.Linear(720,384,bias=False),nn.LayerNorm(384),nn.GELU(),
       nn.Dropout(drop),nn.Linear(384,5*rank,bias=False))
  self.identity=nn.Parameter(torch.randn(5,rank,S)*.3)
  self.bias=nn.Parameter(torch.zeros(5,S))
  self.source=nn.Linear(width,1)
  self.scale=nn.Parameter(torch.tensor([2.9,2.9,2.9,1.65,.72]))
  self.drop=drop
 def forward(self,x,protein,sign):
  z=unpack(x)
  if self.training:z=F.dropout(z,self.drop*.32)
  h=torch.bmm(z.transpose(0,1),self.stem).transpose(0,1)
  h=F.gelu(self.normal(h))
  # Query-dependent view weights with a residual path through every view.
  w=.35+.65*self.views*torch.softmax(self.vote(h).float(),1)
  if self.training:w=w*F.dropout(torch.ones_like(w),self.drop*.26)
  h=self.scatter((h*w).flatten(1))
  h=self.stack(h)
  v=self.head(h).view(-1,5,self.rank).transpose(0,1)
  y=self.expert(protein).view(S,5,self.rank).permute(1,2,0)
  receptor=F.normalize(self.identity+.60*y,dim=1)
  score=torch.bmm(v,receptor).float()*self.scale[:,None,None]+self.bias[:,None,:]
  r,a,b,c,p=score.unbind(0)
  return r,a,b,c+.55*sign,p,self.source(h).flatten()
def task(predicted,b,rows,power=.16,theme=1.0):
 r,a,story,c,p,src=predicted;idx=b.index[rows]
 observed=b.mask[rows];active=b.active[rows]
 idoc=b.themes[b.code[rows]]
 n=observed.sum(1).float();m=active.sum(1)
 def listloss(logits,labels):
  return -(F.log_softmax(logits,1).gather(1,idx)*labels).sum(1)
 report=listloss(r,observed)/n
 chosen=listloss(a,active)/m.clamp_min(1.)
 thematic=-(F.log_softmax(story,1)*idoc).sum(1)
 signloss=F.binary_cross_entropy_with_logits(c.gather(1,idx),active,reduction='none')
 signloss=(signloss*observed).sum(1)/n
 strength=F.smooth_l1_loss(p.gather(1,idx),b.potency[rows],reduction='none')
 strength=(strength*b.known[rows]).sum(1)/n
 source=F.binary_cross_entropy_with_logits(src,b.source[rows],reduction='none')
 # The measured outcomes alone determine c and p labels. Missing outcomes
 # appear in denominators only for competing for a ranked recommendation.
 joint=F.log_softmax(r,1)+F.logsigmoid(c)
 contrasts=listloss(joint,active)/m.clamp_min(1.)
 loss=report+.8*chosen+.32*contrasts+theme*thematic+2.*signloss+.63*strength+.24*source
 weight=b.size[rows].clamp(2.,400.).pow(-power)
 return (loss*weight).sum()/weight.sum(),torch.stack([report,chosen,thematic,signloss,strength,source]).mean(1)
