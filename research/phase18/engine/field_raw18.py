"""Packed inference equivalent of field_surface18 release 82077d0165fafcb9.
The observed-axis statistics and proposal rule below are kept identical.
Unpack the reference in small blocks to avoid a permanent 4.9 GB allocation.
All 1,593 summary rows are also exposed to the supplementary neural nominees.
"""
import numpy as np,torch
from torch.nn import functional as nnf
def standard(x):return nnf.normalize(x,dim=1,eps=1.e-7)
def unpack(x):
 sh=torch.arange(8,device=x.device,dtype=torch.uint8)
 u=((x[...,None]>>sh)&1).view(len(x),5,2048).transpose(0,1).contiguous().half()
 return u,u.sum(-1,dtype=torch.float32)
COLS=('count','active_count','weak_count','mean_strength','obs_fraction',
 'fingerprint','focused','morgan','best_view','dense','mixture',
 'near_active','near_weak','dense_active','dense_weak','mix_active','mix_weak',
 'local','local_fraction','local_potency','local_exact','local_endpoint','local_n',
 'soft','soft_fraction','soft_potency','soft_n','sharp','sharp_fraction','sharp_n',
 'average','deviation','distinct','balanced','vote','specialist','recurrent',
 'mean_degree','weak_contrast','signed_peak')
WIDTH=64
NREC=1593

COUNT=np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],1).sum(1,dtype=np.uint8)
class LiveSurface:
 def __init__(self,fp,latent,donor,device):
  self.dev=DEV=device
  tensor=lambda x:torch.as_tensor(x,device=device)
  as_float=lambda x:tensor(x).float()
  self.n=len(fp);n=self.n
  assert fp.shape==(n,5,256)and latent.shape==(n,384)
  self.fp=fp
  z=as_float(latent)
  self.mean=z.mean(0);self.sd=z.std(0).clamp_min(.035)
  self.dense=self.project(z)
  counts=np.diff(donor['offset']);assert (counts>=1).all()
  # Edge-major historical labels. Ambiguous signs remain fractional on
  # the evidence side and never become supervised active or weak labels.
  self.keys=tensor(np.repeat(np.arange(n,dtype='i4'),counts)).long()
  self.t=tensor(donor['j']).long()
  self.vote=as_float(donor['active'])
  self.numeric=as_float(donor['potency']);self.exact=as_float(donor['exact']);self.ep=as_float(donor['endpoint'])
  self.order=tensor(donor['rec']).long();assert len(self.order)==NREC
  self.reverse=torch.full((20429,),-1,dtype=torch.long,device=DEV)
  self.reverse[self.order]=torch.arange(NREC,device=DEV)
  self.degree=as_float(counts)[self.keys].log()
 def project(self,v):
  return standard((v-self.mean)/self.sd).half()

 def jaccard(self,packed):
  n=len(packed)
  assert packed.shape==(n,5,256)
  if str(self.dev)=='cpu':
   vals=np.empty((5,n,self.n),'f')
   for j in range(0,self.n,4096):
    p=self.fp[j:j+4096];row=packed[:,None]
    a=COUNT[row&p].sum(-1,dtype='i4').astype('f')
    b=COUNT[row|p].sum(-1,dtype='i4').astype('f')
    vals[:,:,j:j+len(p)]=(a/b.clip(1.)).transpose(2,0,1)
   return torch.from_numpy(vals)
  v,p=unpack(torch.as_tensor(packed,device=self.dev))
  vals=torch.empty((5,n,self.n),device=self.dev)
  for j in range(0,self.n,4096):
   x,u=unpack(torch.as_tensor(np.array(self.fp[j:j+4096]),device=self.dev))
   a=(v@x.transpose(1,2)).float()
   vals[:,:,j:j+u.shape[1]]=a/(p[:,:,None]+u[:,None]-a).clamp_min(1.)
   del x,u,a
  return vals
 def search(self,fp,latent,base):
  block=None;dev=self.dev;n=len(fp)
  d=self.project(torch.as_tensor(latent,device=dev,dtype=torch.float32))
  similarities=self.jaccard(fp)
  assert d.shape==(n,384)
  t=self.t[None,:].expand(n,-1)
  def clear():return torch.zeros((n,NREC),device=dev)
  def total(y):return clear().scatter_add_(1,t,y)
  def best(y):return clear().scatter_reduce_(1,t,y,reduce='amax',include_self=True)
  def soft(y,mask):return total(y*mask.float())
  def per_pair(a):return a.index_select(1,self.keys)
  def clean(v):
   if block is not None:v[block]=0.
   return v
  def share(v):return v/v.sum(1,True).clamp_min(1.e-18)
  available=torch.ones((n,self.n),device=dev)
  clean(available);permitted=per_pair(available);del available
  count=total(permitted);mask=count>0
  positives=soft(permitted,self.vote)
  valid_numeric=soft(permitted,self.exact)
  denominator=count.clamp_min(1.)
  values=[count.log1p(),positives.log1p(),(count-positives).clip(min=0).log1p(),
       soft(permitted,self.numeric)/valid_numeric.clamp_min(1.),valid_numeric/denominator]
  mean=None
  # Five independent fingerprints protect scaffold and rare chemistry.
  for j in range(5):
   sim=similarities[j]
   clean(sim)
   if j==0:
    mean=sim.clone();primary=sim;maximum=sim.clone()
   else:
    mean.add_(sim);torch.maximum(maximum,sim,out=maximum)
  mean.mul_(.2)
  dense=clean((d@self.dense.T).float().clamp_min_(0.))
  focused=.45*primary+.30*maximum+.25*mean
  mixed=.42*mean+.24*focused+.34*dense
  high=best(per_pair(mean));sharp=best(per_pair(focused));peak=best(per_pair(dense));both=best(per_pair(mixed))
  values.extend((high,sharp,best(per_pair(primary)),best(per_pair(maximum)),peak,both))
  del maximum,primary,sim
  present=self.vote>0;weak=self.vote<1
  for x0 in (mean,dense,mixed):
   u=per_pair(x0);values.extend((best(u*present),best(u*weak)))
  del u,dense,focused
  def votes(score,temp,numeric=False):
   w=(temp*(score-.63)-.5*self.degree).exp()*permitted
   mass=total(w);wden=mass.clamp_min(1.e-16)
   weight=soft(w,self.vote)/wden
   strength=soft(w,self.numeric)/wden
   eff=(mass.square()/total(w*w).clamp_min(1.e-27)).log1p()
   if numeric:
    values.extend((share(mass).sqrt(),weight,strength,soft(w,self.exact)/wden,soft(w,self.ep)/wden,eff))
   return mass,weight,strength,eff,w
  mass,act,_,nnear,weights=votes(per_pair(mixed),31.,True)
  degree=soft(weights,self.degree)/mass.clamp_min(1.e-16);del weights
  smooth,rate,response,sn,w0=votes(per_pair(mean),18.)
  values.extend((share(smooth).sqrt(),rate,response,sn));del w0
  strong,exact,_,ns,w1=votes(per_pair(mean),39.)
  values.extend((share(strong).sqrt(),exact,ns));del w1
  v=per_pair(mixed)
  avg=total(v)/denominator
  sd=(total(v*v)/denominator-avg.square()).clamp_min(0.).sqrt()
  centered=(both-avg)/(sd+.055)
  rare=both-.031*count.log1p()
  vote=share(mass)*(.33+.67*act)
  specialist=high-.037*count.log1p()+.046*rate
  recurrent=(smooth.log1p()-.47*count.log1p()+1.2*rate)
  values.extend((avg,sd,centered,rare,vote.sqrt(),specialist,recurrent,degree,values[15]-values[16],
     values[15]-.25*values[16]+.05*act))
  assert len(values)==len(COLS)
  # Every source competes at its own scale. No assay outcomes from the
  # current molecule occur in these offers.
  raw=(vote,rare,specialist,peak-.027*count.log1p(),centered,
    values[-1]-.025*positives.log1p(),sharp-.035*count.log1p(),recurrent)
  pool=torch.stack([a.masked_fill(~mask,-1.e6).argsort(dim=1,descending=True,stable=True)[:,:WIDTH]for a in raw],2)
  assert mask.gather(1,pool.flatten(1)).all()
  native=self.reverse[base.long()].masked_fill(base<0,-1)
  assert ((native>=0)==(base>=0)).all()
  full=torch.cat((native,pool.flatten(1)),1)
  idx=full.argsort(dim=1,stable=True);v=full.gather(1,idx)
  keep=v>=0;keep[:,1:]&=v[:,1:]!=v[:,:-1]
  pick=torch.zeros_like(keep).scatter_(1,idx,keep)
  loc=pick&(pick.cumsum(1)<=WIDTH)
  ix=full[loc].reshape(n,WIDTH)
  assert mask.gather(1,ix).all()
  ids=self.order[ix];q=torch.arange(WIDTH,device=dev)[None,:]< (base>=0).sum(1)[:,None]
  assert torch.equal(ids[q],base[base>=0].long())
  result=torch.stack([a.gather(1,ix)for a in values],2)
  assert torch.isfinite(result).all()and result.abs().max()<65000

  return ids.short(),result.half(),torch.stack(values,2).half()
 def supplement(self,values,additional):
  loc=self.reverse[additional.long()]
  if (loc<0).any():raise ValueError('Unsupported supplementary candidate')
  extra=values.gather(1,loc.unsqueeze(2).expand(-1,-1,len(COLS)))
  if not torch.isfinite(extra).all():raise ValueError('Invalid extended fields')
  return extra
