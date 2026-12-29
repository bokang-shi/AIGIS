"""Fresh ligand nearest neighbours for the private original-catalogue chemistry fit.

A query supplies the layer-6 graph and layer-11 language embeddings computed
by the Phase XVII encoder. Donors are streamed in the registered C/P23 order.
The same fixed row blocking is used even for singleton requests.
"""
from __future__ import annotations
import json,contextlib,time,copy
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import normalize as unit
from recognition18 import sha,require,finite,Search,Neighbours,Chemistry,HISTORY,VIEWS
import hashlib
DG=2048;DL=768;WIDTH=2816;DC=246571
QUANT=524288;TOP=128;CHUNK=1024;QBLOCK=256

@contextlib.contextmanager
def precision():
 previous=torch.get_float32_matmul_precision()
 try:
  torch.set_float32_matmul_precision('highest')
  yield
 finally:torch.set_float32_matmul_precision(previous)

def prepare(x,mean):
 require(x.dtype==np.float32 and np.isfinite(x).all(),'raw chemistry')
 for sl,w in ((slice(None,DG),.59),(slice(DG,None),.41)):
  a=x[:,sl]
  present=(a!=0.).any(1)
  a-=mean[sl];a[~present]=0.
  a/=np.linalg.norm(a,axis=1,keepdims=True).clip(1.e-8)
  a*=np.float32(np.sqrt(w))
 x/=np.linalg.norm(x,axis=1,keepdims=True).clip(1.e-8)
 return x

def views(x,maps):
 joint=unit(x@maps[0],dim=1)
 graph=unit(x[:,:DG]@maps[1],dim=1)
 language=unit(x[:,DG:]@maps[2],dim=1)
 present=torch.linalg.vector_norm(x[:,DG:],dim=1)>0.
 return (joint,graph,language),present

def add(q,bank,keys,prior,language=None):
 n=len(keys);k=min(TOP,n)
 require(n<=CHUNK,'donor block')
 values=q@bank.T
 if language is not None:values[:,~language]=-1.
 key=values.mul_(QUANT).round_().to(torch.int32);del values
 key.mul_(CHUNK).sub_(torch.arange(n,dtype=torch.int32,device=q.device))
 local,index=torch.topk(key,k,dim=1,sorted=False)
 chosen=keys[index]
 # Local donor addresses are sorted. Re-encode with global address to
 # retain exact tie order even across historical files and chunk boundaries.
 hits=((local.long()+index)>>10)*QUANT-chosen
 return torch.topk(torch.cat((prior,hits),dim=1),TOP,dim=1,sorted=False).values

class Donors:
 def __init__(self,package,*,digest,graph_file,text_file,chunk_root,device='cuda:0'):
  require(sha(package)==digest,'chemistry model checksum')
  self.device=torch.device(device)
  with np.load(package,allow_pickle=False)as f:
   identity=json.loads(str(f['manifest'].item()));self.roster=str(f['roster'].item())
   require(self.roster==hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest(),'roster checksum')
   self.graph=f['graph'];self.text=f['language'];self.pat=f['pat']
   self.mean=f['mean']
   values=[]
   for k in ('j','g','l'):
    v=f[k+'_axis'];lam=f[k+'_lam']
    values.append(v*(lam+.32*lam.mean())**(-.5))
   self.maps=values
  require(len(self.graph)==len(self.text)==DC and DC+len(self.pat)==HISTORY,'roster sizes')
  self.g=Path(graph_file);self.l=Path(text_file)
  self.files=[]
  for base in np.unique(self.pat//2048)*2048:
   path=Path(chunk_root)/f'{base:06d}.npz'
   where=np.flatnonzero(self.pat//2048==base//2048)
   self.files.append((path,where,self.pat[where]-base,base))
  self.proof=identity['assets']
  paths=[('layer6.npy',self.g),('layer11.npy',self.l)]+[(f.name,f)for f,*_ in self.files]
  require(len(paths)==len(self.proof),'source inventory')
  self.inputs=[]
  for k,f in paths:
   require(sha(f)==self.proof[k],'donor digest '+k)
   s=f.stat();self.inputs.append((f,s.st_size,s.st_mtime_ns))
 def batches(self):
  for p,size,when in self.inputs:
   v=p.stat();require(size==v.st_size and when==v.st_mtime_ns,'changed historical asset')
  for i in range(0,DC,4096):
   ids=np.arange(i,min(i+4096,DC))
   g=np.load(self.g,mmap_mode='r',allow_pickle=False)[self.graph[ids]]
   l=np.load(self.l,mmap_mode='r',allow_pickle=False)[self.text[ids]]
   yield ids,np.column_stack((g,l)).astype('f',copy=False)
  for path,h,ix,base in self.files:
   with np.load(path,allow_pickle=False)as f:
    require(np.array_equal(f['index'][ix],ix+base),'inconsistent donor address')
    yield DC+h,np.column_stack((f['graph'][ix],f['language'][ix])).astype('f',copy=False)
 @torch.inference_mode()
 def __call__(self,graph,text,*,progress=None):
  n=len(graph);finite(graph,(n,DG),'graph embeddings');finite(text,(n,DL),'language embeddings')
  require(n>0 and np.all(np.any(graph!=0.,axis=1)),'missing graph view')
  query=np.zeros(((n+QBLOCK-1)//QBLOCK*QBLOCK,WIDTH),'f')
  query[:n,:DG]=graph;query[:n,DG:]=text
  prepare(query,self.mean)
  device=self.device;start=time.time()
  with precision():
   maps=[torch.as_tensor(v,device=device)for v in self.maps]
   parts=[]
   for j in range(0,len(query),QBLOCK):
    parts.append(views(torch.as_tensor(query[j:j+QBLOCK],device=device),maps))
   found=[[torch.full((QBLOCK,TOP),-2**55,dtype=torch.long,device=device)for _ in VIEWS]for _ in parts]
   count=np.zeros(HISTORY,'i1')
   for u,(ids,raw) in enumerate(self.batches()):
    order=np.argsort(ids);ids=ids[order];raw=prepare(raw[order],self.mean)
    count[ids]+=1
    for offset in range(0,len(raw),CHUNK):
     b=slice(offset,offset+CHUNK)
     keys=torch.as_tensor(ids[b],dtype=torch.long,device=device)
     refs,present=views(torch.as_tensor(raw[b],device=device),maps)
     for h,(queries,_) in enumerate(parts):
      for c in range(3):
       found[h][c]=add(queries[c],refs[c],keys,found[h][c],present if c==2 else None)
    if progress is not None and u%32==0:progress(u,int(count.sum()),round(time.time()-start,2))
   require(np.all(count==1),'complete, unique donor coverage')
   valid=torch.cat([mask for _,mask in parts])[:n].cpu().numpy()
   result={}
   for c,k in enumerate(VIEWS):
    key=torch.sort(torch.cat([top[c]for top in found])[:n],dim=1,descending=True).values
    loc=(-key)%QUANT
    scores=((key+loc)//QUANT).float()/QUANT
    result[k]=Neighbours(loc.int().cpu().numpy(),scores.cpu().numpy(),valid if c==2 else np.ones(n,bool))
   output=Search(self.roster,result);output.check(n,self.roster)
   return output

