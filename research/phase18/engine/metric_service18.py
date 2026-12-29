"""Frozen full-width ligand search and three supervised chemical ranking heads.

Receives one molecule and the calibrated fingerprint prefix. This module has
no knowledge of benchmark cohorts or outcomes.
"""
from pathlib import Path
import hashlib,os,math
import numpy as np
import torch
from torch.nn import functional as F
from paths18 import sha,load,read
from role_chem18 import evidence,DIRECT_FIELDS
from metric_network18 import Blend,match
from metric_policy18 import run,top,direct
PIN='dda17cdac140a20452ae925e3abb868bb2630c3ec249d81d404decac79eb6cdd'
VERSION='a5817c4dc416630129d9ef1f88e683b24133dc349bb2142f4c0461309acb7be3'
HEADS=(('selectivity',2,.45,'52af27c3dd9a52c39eec051b54542baca85e43dde4a16bfa7d48b89c676539f0'),
 ('consensus',2,.25,'7e3119d581397e00bb0067d7265eab5ac8eab1d0ea1096cc203ec7736af19ddc'),
 ('attention',5,.30,'837f0bebf97c9c110f19ef35ab981313a9ab1b31946b85b65e4e11b2d88aabdf'))
COUNT=np.unpackbits(np.arange(256,dtype='u1')[:,None],1).sum(1,dtype='u1')
def transform(x,mean,mat):
 chunks=[]
 for sl,w in ((slice(None,2048),.59),(slice(2048,None),.41)):
  a=x[:,sl]
  chunk=F.normalize(a-mean[sl],dim=1)*((a!=0.).any(1)[:,None]*math.sqrt(w))
  chunks.append(chunk)
 u=F.normalize(torch.cat(chunks,1),dim=1)
 return F.normalize(u@mat,dim=1)
def offers(model,reference,query,chem,packed,tanimoto,index,sim):
 # Cosine and fingerprint evidence are independently recomputed for the
 # deduplicated union of the two top 48 lists.
 wi=index;ti=tanimoto['index'][:,:48]
 joined=np.column_stack([ti,wi])
 z=(query[:,None,:]*reference[torch.as_tensor(joined,device=query.device).long()]).sum(2).cpu().numpy()
 nb=np.asarray(chem.fp[joined]);u=packed[:,None]
 a=COUNT[u&nb].sum(3,dtype='i4').astype('f')
 b=COUNT[u|nb].sum(3,dtype='i4').astype('f')
 scores=a/b.clip(1.)
 avg=scores.mean(2);focus=.45*scores[:,:,0]+.30*scores.max(2)+.25*avg
 np.testing.assert_allclose(z[:,48:],sim,atol=.00028)
 np.testing.assert_allclose(avg[:,:48],tanimoto['sim'][:,:48],atol=.00028)
 blend=.38*avg+.23*focus+.39*z.clip(0.,1.)
 sharp=.35*avg+.4*focus+.25*z.clip(0.,1.)
 dup=(wi[:,:,None]==ti[:,None,:]).any(2)
 blend[:,48:][dup]=-1.
 order=np.argsort(-blend,axis=1,kind='stable')[:,:48]
 get=lambda v:np.take_along_axis(v,order,1)
 ij=get(joined);assert (np.diff(np.sort(ij,axis=1),axis=1)>0).all()
 w=((sim.astype('f')+1.)*.50).clip(1.e-3,1.)
 chem1=evidence(model,ti,tanimoto['sim'][:,:48],tanimoto['focus'][:,:48])
 chem2=evidence(model,wi,w,w)
 chem3=evidence(model,ij,get(blend).astype('f2'),get(sharp).astype('f2'))
 return [np.stack(u,axis=1)for u in zip(chem1,chem2,chem3)]
class Specialist:
 def __init__(self,folder,chem,known,device='cpu',*,assay=None):
  p=Path(folder);self.device=device
  c=p/'reference.json';f=p/'reference.npy';trans=p/'common_isotropic/whitening_4.npz'
  t=Path(assay)if assay else p.parent/'episodes/assay.npz'
  if sha(c)!=PIN:raise ValueError('Unverified molecular metadata')
  v=load(c)
  if not (v['source']==VERSION and sha(f)==v['reference']and sha(t)==v['assay']and sha(trans)==v['transform']):
   raise ValueError('Molecular package verification failed')
  if v['fingerprint']!=chem.card['sha256']['reference.npy']:raise ValueError('Incompatible ligand library')
  self.model=read(t)
  if list(self.model['fields'])!=list(DIRECT_FIELDS)or not np.array_equal(self.model['rec'],np.flatnonzero(known)):
   raise ValueError('Incompatible target bank')
  inp=np.load(f,mmap_mode='r',allow_pickle=False)
  if tuple(inp.shape)!=(len(chem.fp),2816)or inp.dtype!=np.float32:raise ValueError('Input layout')
  if device=='cuda':
   self.library=torch.empty(inp.shape,device=device,dtype=torch.float32)
   for start in range(0,len(inp),2048):self.library[start:start+2048].copy_(torch.from_numpy(inp[start:start+2048].copy()))
  else:self.library=torch.from_numpy(np.load(f,mmap_mode='c',allow_pickle=False))
  m=read(trans,'mean','transform','allowed')
  if not m['allowed'].all():raise ValueError('Expected complete historical bank')
  self.mean=torch.as_tensor(m['mean'],device=device);self.matrix=torch.as_tensor(m['transform'],device=device)
  self.models=[]
  self.meta=dict(model=PIN,heads={k:h for k,_,_,h in HEADS},history=v['observations'],
    scripts={k:sha(Path(__file__).with_name(k+'.py'))for k in ('role_chem18','metric_network18','metric_policy18','metric_service18')})
  for mode,epoch,w,h in HEADS:
   src=p/(mode+'_77169')/f'epoch{epoch}.pt'
   if sha(src)!=h:raise ValueError('Invalid rank head')
   z=torch.load(src,map_location='cpu',weights_only=True)
   if len(z['trace'])!=epoch or z['spec']['mode']!=mode:raise ValueError('Wrong training schedule')
   if z['spec']['source']['metric_network18']!=self.meta['scripts']['metric_network18']:raise ValueError('Wrong network code')
   net=Blend(**z['spec']['architecture'])
   net.load_state_dict(z['model']);net.eval();net.to(device)
   self.models.append((mode,net,w))
 @torch.inference_mode()
 def predict(self,graph,language,chem,packed,tanimoto):
  x=np.column_stack((graph,language)).astype('f')
  if x.shape!=(1,2816)or not np.isfinite(x).all():raise ValueError('Expected one valid molecular input')
  q=transform(torch.as_tensor(x,device=self.device),self.mean,self.matrix)
  similarities=q@self.library.T
  score,index=similarities.topk(48)
  wi=index.cpu().numpy().astype('i4');s=score.cpu().numpy().astype('f2')
  ids,feat=offers(self.model,self.library,q,chem,packed,tanimoto,wi,s)
  targets,address,count=match(torch.as_tensor(ids,device=self.device).int());valid=targets>=0
  obs=torch.as_tensor(feat,device=self.device)
  heads={};signal=0.;context=0.
  for mode,net,w in self.models:
   h,z=net(obs,address,valid)
   head=h.half().float().cpu().numpy();summary=z.half().float().cpu().numpy()
   heads[mode]=(head,summary)
   signal=signal+head*w;context=context+summary*w
  if not np.isfinite(signal).all()or not np.isfinite(context).all():raise ValueError('Invalid scores')
  heads['committee']=(signal,context)
  return targets.cpu().numpy(),valid.cpu().numpy(),heads,ids,int(count.item())
def choices(orders,known,target,valid,heads):
 prior=orders['chemical_combined'];decisions={}
 for route,key in [('attend','attention'),('role','selectivity'),('committee','committee')]:
  h,z=heads[key]
  # Diagnostic top ten over supported proteins only. The public experimental
  # route selector cannot deliver this restricted reference as its answer.
  decisions[route+'_active_restricted']=direct(target,valid,h,prior,'active')[0]
  for k,ans in run(orders,known,target,valid,h,z,prior).items():
   decisions[route+'_active_'+k]=ans
 return decisions
