"""All direct targets enter a measured-receptor contest. Work buffers reside on the GPU."""
from pathlib import Path
import numpy as np
from types import SimpleNamespace as NS
import torch
import time
N=20429
# Four historical population constants, eight chemical response statistics, eleven
# recent summaries and the five full-axis historical position priors.
PAST=12
RECENT=11
PRIOR=5
FIELDS=PAST+RECENT+PRIOR
DROPPED=(7,8,9,10,11)
def check(ok,reason):
 if not ok:raise ValueError(reason)
def layout(known,recent,views):
 # Local receptor addresses are never features. Only top lists and admitted
 # historical evidence nominate additional proteins outside the fixed bank.
 check(np.all(views>=0)and views.max()<N and views.shape[1:]==(5,10),'Invalid priors')
 original=np.flatnonzero(known)
 add=np.setdiff1d(np.unique(recent),original)
 base=np.r_[original,add].astype('i4')
 n=len(views);w=len(base)
 mapping=np.full(N,-1,'i4');mapping[base]=np.arange(w)
 # Preserve first occurrence for tail ties, handle already registered proposals by address.
 raw=views.reshape(n,-1)
 new=np.full_like(raw,-1);j=mapping[raw];amount=np.zeros(n,'i4')
 for k in range(raw.shape[1]):
  left=np.flatnonzero(j[:,k]<0)
  new[left,amount[left]]=raw[left,k]
  flag=raw[left,k,None]==raw[left,k:]
  j[left,k:]=np.where(flag,(w+amount[left])[:,None],j[left,k:])
  amount[left]+=1
 check((j>=0).all(),'Address map')
 tail=new[:,:amount.max()].astype('i4')
 return NS(base=base,extras=tail,seen=mapping,width=w+tail.shape[1],prior=j.reshape(views.shape),
    earlier=len(original),n=n,fresh=len(add))
def stem(known,recent,views,device='cuda'):
 b=layout(known,recent,views);w=len(b.base);b.device=device
 addr=torch.as_tensor(b.base,device=device)[None].expand(b.n,-1)
 b.ids=torch.cat([addr,torch.as_tensor(b.extras,device=device)],1)
 b.valid=b.ids>=0
 b.valid[:,b.earlier:w]=False
 # Recent-only targets will have to qualify via the measured bank or prior list in each fold.
 b.raw=torch.zeros((b.n,b.width,FIELDS),device=device,dtype=torch.float16)
 b.col=torch.as_tensor(b.prior,device=device,dtype=torch.long)
 b.valid.scatter_(1,b.col.flatten(1),True)
 value=torch.tensor([1.,.71,.56,.48,.412,.37,.33,.30,.275,.25],device=device,dtype=b.raw.dtype)[None].expand(b.n,10)
 for k in range(5):
  b.raw[:,:,PAST+RECENT+k].scatter_(1,b.col[:,k],value)
  check((torch.gather(b.ids,1,b.col[:,k])==torch.as_tensor(views[:,k],device=device)).all(),'Nomination alignment')
 return b
def bits(v,lut):
 return lut[v.long()].reshape(len(v),5,2048).transpose(0,1).contiguous()
def mix(a,b):
 for k,w in enumerate((.36,.18,.18,.14,.14)):
  pairs=(a[k]@b[k].T).float()
  den=a[k].sum(1,dtype=torch.float32)[:,None]+b[k].sum(1,dtype=torch.float32)[None]-pairs
  sim=pairs/den.clamp_min(1.)
  if not k:out=w*sim
  else:out.add_(sim,alpha=w)
 return out
def historic(b,fp,donor,coef,sign,veto,log=lambda *a:None):
 d=b.device;f=torch.float16 if d=='cuda'else torch.float32
 lut=torch.as_tensor(np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1),device=d,dtype=f)
 pin=torch.as_tensor(fp,device=d)
 query=torch.empty((5,len(pin),2048),device=d,dtype=f)
 for lo in range(0,len(pin),1536):query[:,lo:lo+1536]=bits(pin[lo:lo+1536],lut)
 loc=coef['earlier_rows'];parameters=coef['earlier_values']
 weights=torch.as_tensor(coef['earlier_coef'],device=d)
 packed=torch.as_tensor(np.ascontiguousarray(donor[loc]),device=d)
 sign=torch.as_tensor(sign,device=d)
 offset=coef['earlier_offset'];start=time.time()
 check(len(sign)==len(loc) and np.array_equal(np.flatnonzero(np.diff(offset)>0),b.base[:b.earlier]),'Historical signature')
 b.raw[:,:b.earlier,:4]=torch.as_tensor(parameters[b.base[:b.earlier]],device=d)[None]
 for it,j in enumerate(np.argsort(-np.diff(offset)[b.base[:b.earlier]])):
  target=b.base[j];l,r=offset[target:target+2]
  ref=bits(packed[l:r],lut)
  value=weights[l:r]
  y=sign[l:r]
  chunk=max(384,min(8192 if d=='cuda'else 256,2700000//max(1,r-l)))
  for i in range(0,b.n,chunk):
   sl=slice(i,min(i+chunk,b.n));s=mix(query[:,sl],ref)
   s2=s.square();k=.5*s+.25*s2+.25*s2.square()
   post=k@value
   peak=s.amax(1);vol=s2.square().sum(1).log1p()
   good=(s*(y==1)).amax(1);weak=(s*(y==-1)).amax(1)
   # Signed local mass is a smooth, bounded contrast with one pseudo-observation.
   near=torch.exp((s-.42)*24.)
   gap=(near*y).sum(1)/(1.+near.sum(1))
   feat=torch.cat([peak[:,None],vol[:,None],post,good[:,None],weak[:,None],gap[:,None]],1)
   b.raw[sl,j,4:PAST]=feat.half()
  if it in (0,9,39,99,199,499,999,b.earlier-1):log('hist',it+1,int(r-l),round(time.time()-start,1))
 check(len(veto)==b.n,'Veto length')
 b.raw[torch.as_tensor(veto,device=d),:b.earlier,:PAST]=0
def add_recent(b,loc,sim,radius,peak,bank):
 # Same deterministic exposure statistics as the through-2024 retrieval release,
 # now attached to each admitted 2024 receptor even when outside the first eight.
 group=bank.group
 def maximum(x,k):
  z=torch.zeros((len(sim),bank.n),device=b.device)
  return z.scatter_reduce_(1,k[None].expand(len(sim),-1),x,'amax')
 def mass(x,t,count):
  z=torch.zeros((len(sim),bank.n),device=b.device,dtype=torch.float64)
  z.scatter_add_(1,t[None].expand(len(sim),-1),x)
  return (z/(count[None]+1.)**.35).log1p().float()
 x=sim[:,bank.row]
 best=maximum(x,group)
 dist=torch.exp((x.double()-.45)*24.)
 overall=mass(dist,group,bank.count)
 sides=[];others=[];support=[]
 for j,cnt in bank.labels:
  sides.append(maximum(x[:,j],group[j]));others.append(mass(dist[:,j],group[j],cnt))
  support.append(cnt.log1p().float()[None].expand(len(sim),-1))
 total=bank.count.log1p().float()[None].expand(len(sim),-1)
 h=torch.stack((best,*sides,maximum(radius[:,bank.row],group),maximum(peak[:,bank.row],group),
     overall,*others,total,*support),2)
 h=torch.round(torch.round(h*4096)*.5)/2048.
 b.raw[loc[:,None],bank.where[None,:],PAST:PAST+RECENT]=h.half()
 b.valid[loc[:,None],bank.where[None,:]]=True
def refresh(b,fp,data,fold,module,log=lambda *a:None):
 for f in np.unique(fold):
  rows=np.flatnonzero(fold==f)
  mem=module.prepare(data,int(f),b.device)
  pos=b.seen[mem.ids.cpu().numpy()]
  check((pos>=0).all(),'Unknown current receptor')
  mem.where=torch.as_tensor(pos,device=b.device,dtype=torch.long)
  for k in range(0,len(rows),160):
   sel=rows[k:k+160];g=torch.as_tensor(sel,device=b.device)
   add_recent(b,g,*module.kernels(fp[sel],mem),mem)
  log('active bank',int(f),len(rows),len(mem.where))
  del mem
def address(b,ids):
 # The original 18 are either directly registered or present in a primary prior.
 q=b.seen[ids]
 for j in range(10):
  q[:,j]=b.prior[:,0,j]
 check(q.min()>=0,'Unrecognized additional nominee')
 ix=torch.as_tensor(q,device=b.device,dtype=torch.long)
 check(torch.gather(b.valid,1,ix).all(),'Selected unqualified target')
 check((torch.gather(b.ids,1,ix)==torch.as_tensor(ids,device=b.device)).all(),'Lookup mismatch')
 return ix
