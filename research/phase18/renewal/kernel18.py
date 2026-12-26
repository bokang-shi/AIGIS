"""One-molecule retrieval against a dated bank. Only fixed bank observations can vote."""
import numpy as np
import torch
from types import SimpleNamespace as NS
MODES=('real','exchange','unpaired')
AXIS=20429
WIDTH=18
COLS=('observation','positive','weak','radius','peak','log_mass','log_active','log_weak','records','active_count','weak_count')
def rearrange(assignment,keys,rng):
 result=assignment.copy()
 tags,idx=np.unique(keys,return_inverse=True);idx=idx.ravel()
 for k in range(len(tags)):
  i=np.flatnonzero(idx==k)
  if len(i)>1:result[i]=assignment[rng.permutation(i)]
 return result
def prepare(pack,f=-1,backend='cuda'):
 def tensor(a,dt):return torch.as_tensor(a,dtype=dt,device=backend)
 rows=np.flatnonzero(pack['assignment']!=f)
 ids=np.full(len(pack['packed']),-1,'i4');ids[rows]=np.arange(len(rows))
 ref=ids[pack['reference']];use=ref>=0
 j=ref[use]
 y=pack['labels'][use];t=pack['targets'][use]
 # Measurement and target stay paired when only the active / weak assignment is shuffled.
 rng=np.random.default_rng(221319+f)
 p=np.where(y!=0)[0]
 key=pack['study'][use][p].astype('i8')*AXIS+t[p]
 y0=y.copy();y0[p]=rearrange(y[p],key,rng)
 assert np.array_equal(np.sort(y),np.sort(y0)) and not ((y0==0)^(y==0)).any()
 size=np.unpackbits(pack['packed'][rows,0],axis=1).sum(1)
 # Reassign molecules (whole response panels travel together) in equal-size strata.
 perm=np.arange(len(rows))
 for cell in np.array_split(np.lexsort((rng.random(len(rows)),size)),len(rows)//96):
  sh=rng.permutation(cell);perm[sh]=np.roll(sh,1)
 assert np.all(perm!=np.arange(len(perm)))and np.array_equal(np.sort(perm),np.arange(len(rows)))
 raw=tensor(np.unpackbits(pack['packed'][rows],axis=2),torch.float16 if backend=='cuda'else torch.float64)
 levels,hl=np.unique(t,return_inverse=True);hl=hl.ravel()
 assert len(levels)>WIDTH+10
 tag=tensor(levels,torch.long)
 gr=tensor(hl,torch.long)
 obs=tensor(j,torch.long)
 swapped=tensor(perm[j],torch.long)
 def labels(v):
  def select(keep):
   length=np.bincount(hl[keep],minlength=len(levels))
   return tensor(np.where(keep)[0],torch.long),tensor(length,torch.float64)
  return [select(v>0),select(v<0)]
 tally=np.bincount(hl,minlength=len(levels))
 return NS(backend=backend,dtype=raw.dtype,profiles=raw.transpose(0,1).contiguous(),bits=raw.sum(2).T.contiguous(),
   ids=tag,group=gr,labels=labels(y),control=labels(y0),row=obs,sham=swapped,
   count=tensor(tally,torch.float64),n=len(levels),reference=rows,change=int((y!=y0).sum()),shift=perm)
def kernels(five,bank):
 # Each bit count <= 2048. Half GEMM gives an exact integer intersection
 # under FP32 accumulation. Quantize before group reduction for parity.
 q=torch.as_tensor(np.unpackbits(five,axis=2),device=bank.backend,dtype=bank.dtype)
 filt=None;maximum=None
 for k,w in enumerate((.36,.18,.18,.14,.14)):
  v=q[:,k]
  g=(v@bank.profiles[k].T).float()
  den=v.sum(1).float()[:,None]+bank.bits[k].float()-g
  x=g/den.clamp_min(1)
  if k==0:radius=x;maximum=x;filt=w*x
  else:maximum=torch.maximum(maximum,x);filt.add_(x,alpha=w)
 assert torch.isfinite(filt).all()
 return filt,radius,maximum
def summarize(sim,radius,peak,bank,base,mode):
 # Floating additive kernels use double accumulation. Distinct molecules
 # are counted once. Unknown signs contribute only to measurement support.
 grp=bank.group;ref=bank.sham if mode=='unpaired'else bank.row
 classes=bank.control if mode=='exchange'else bank.labels
 def maximum(x,id):
  v=torch.zeros((len(sim),bank.n),device=bank.backend)
  return v.scatter_reduce_(1,id[None].expand(len(sim),-1),x,'amax')
 def mass(x,id,counts):
  v=torch.zeros((len(sim),bank.n),device=bank.backend,dtype=torch.float64)
  v.scatter_add_(1,id[None].expand(len(sim),-1),x)
  return (v/(counts[None]+1.)**.35).log1p().float()
 s=sim[:,ref]
 best=maximum(s,grp);r=maximum(radius[:,ref],grp);u=maximum(peak[:,ref],grp)
 dist=torch.exp((s.double()-.45)*24.)
 overall=mass(dist,grp,bank.count)
 active=[];other=[];support=[]
 for idx,num in classes:
  active.append(maximum(s[:,idx],grp[idx]))
  other.append(mass(dist[:,idx],grp[idx],num))
  support.append(num.log1p().float()[None,:].expand(len(sim),-1))
 total=bank.count.log1p().float()[None,:].expand(len(sim),-1)
 x=torch.stack((best,*active,r,u,overall,*other,total,*support),2)
 assert x.shape[2]==len(COLS)
 # Candidate selection is completely blind to measured sign.
 x=torch.round(x*4096)/4096
 priority=.74*x[:,:,0]+.16*x[:,:,3]+.10*x[:,:,4]
 proposal=torch.as_tensor(base,device=bank.backend,dtype=torch.long)
 assert proposal.shape==(len(sim),10)
 hold=torch.searchsorted(bank.ids,proposal)
 valid=(hold<bank.n)&(bank.ids[hold.clamp_max(bank.n-1)]==proposal)
 a,b=torch.where(valid);priority[a,hold[a,b]]=-1.
 rank=torch.argsort(priority,dim=1,descending=True,stable=True)[:,:WIDTH-10]
 place=bank.ids[rank]
 merged=torch.cat([proposal,place],1)
 coords=torch.cat([hold.clamp_max(bank.n-1),rank],1)
 v=x[torch.arange(len(x),device=bank.backend)[:,None],coords]
 v[:,:10]*=valid[:,:,None]
 return merged.cpu().numpy().astype('i2'),v.cpu().numpy().astype('f')
def apply(pack,features,base,fold=-1,size=192,backend='cuda',modes=MODES):
 bank=prepare(pack,fold,backend)
 cubes={key:[] for key in modes};rosters={key:[]for key in modes}
 for i in range(0,len(features),size):
  s=slice(i,i+size);kernel=kernels(features[s],bank)
  for mode in modes:
   t,x=summarize(*kernel,bank,base[s],mode)
   cubes[mode].append(x);rosters[mode].append(t)
 result={}
 for key in modes:
  x=np.concatenate(cubes[key]);t=np.concatenate(rosters[key])
  assert np.isfinite(x).all()and x.shape==(len(features),WIDTH,len(COLS))
  assert (np.diff(np.sort(t,1),axis=1)>0).all()and (t[:,:10]==base).all()
  result[key]=(t,x)
 return result,bank

