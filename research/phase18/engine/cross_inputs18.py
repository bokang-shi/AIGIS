"""Signed historical inputs for ligand-specific versus protein-specific preference.
No outcome or cohort metadata from any development panel in the fitting path.
"""
from series_common18 import history,clean_history,active_bank,FPRINT,GUARD,signed_array,late,transform,LATEVEC
from paths18 import *
import torch,gc
from torch.nn import functional as nnf
ROOT=M/'cross_assay';BANK=M/'metric'
N=20429
FPIN='dda17cdac140a20452ae925e3abb868bb2630c3ec249d81d404decac79eb6cdd'
def togpu(a,dev='cuda'):
 return torch.as_tensor(a,device=dev)
def pairs(seed,control=False):
 z=clean_history();q,t,y=(z[k].astype('i8')for k in ('q','t','y'))
 key=q*N+t;order=key.argsort()
 assert np.unique(key).size==len(key)==287938
 old=z['x'].astype('i8')*N+z['target']
 idx=order[np.minimum(np.searchsorted(key,old,sorter=order),len(q)-1)]
 use=key[idx]==old
 assert np.array_equal(y[idx[use]],z['raw'][use])
 assert len(np.unique(idx[use]))==len(key)
 exact=use&np.isfinite(z['px']);n=np.bincount(idx[exact],minlength=len(q))
 px=np.bincount(idx[exact],weights=z['px'][exact],minlength=len(q))/n.clip(1)
 px=np.where(n,(px-6.).clip(-3.,4.),np.nan).astype('f')
 receptor=np.flatnonzero(active_bank());code=np.searchsorted(receptor,t)
 assert np.array_equal(receptor[code],t)
 rng=np.random.default_rng(seed)
 if control:
  # Permute compound labels jointly with continuous values within each target.
  # Preserve ligand exposures and each protein's response distribution.
  perm=np.empty(len(q),dtype='i8')
  original=code.argsort(kind='stable')
  perm[original]=np.lexsort((rng.random(len(t)),code))
  assert np.array_equal(code[perm],code)
  y=y[perm];px=px[perm]
 # Sample opposing outcomes from unchanged historical study / endpoint cells.
 def cells(a,g):
  o=np.lexsort((a,y[a],g))
  g=g[o];a=a[o]
  unique=np.r_[True,(g[1:]!=g[:-1])|(a[1:]!=a[:-1])]
  a=a[unique];g=g[unique]
  start=np.flatnonzero(np.r_[True,g[1:]!=g[:-1]])
  span=np.diff(np.r_[start,len(g)]);b=np.add.reduceat(y[a],start);s=span-b
  select=(s>0)&(b>0)
  return dict(lookup=a.astype('i4'),first=start[select].astype('i4'),zeros=s[select].astype('i4'),ones=b[select].astype('i4'))
 def eventcells(axis):
  v=(z['doc'][use].astype('i8')*16+z['assay'][use])*300000+axis[idx[use]]
  return cells(idx[use],v)
 same=eventcells(code);sibling=eventcells(q)
 donor=cells(np.arange(len(q)),q)
 support=np.bincount(code,minlength=len(receptor))
 count=np.bincount(code,weights=y,minlength=len(receptor))
 numerical=dict(training=len(q),ligands=len(z['index']),active=int(y.sum()),exact=int(np.isfinite(px).sum()),receptors=len(receptor),
  mixed_ligands=len(donor['first']),within_study_target=len(same['first']),within_study_ligand=len(sibling['first']),control=control)
 return dict(q=q,t=code,y=y.astype('f'),px=px,support=support.astype('f'),actives=count.astype('f')),same,sibling,donor,numerical
def assays(dev,seed,control):
 x,a,b,c,info=pairs(seed,control)
 def material(d):return {k:togpu(z,dev)for k,z in d.items()}
 return material(x),[material(d)for d in (a,b,c)],info
def reference(dev):
 assert sha(BANK/'reference.json')==FPIN
 v=load(BANK/'reference.json')
 assert sha(BANK/'reference.npy')==v['reference']and v['observations']==GUARD
 n,p=v['shape'];assert (n,p)==(238471,2816)
 # Read bounded slabs to avoid an additional full host copy of either bank.
 h=history();x=torch.empty((n,p),device=dev)
 bits=torch.empty((n,5,256),device=dev,dtype=torch.uint8)
 ref=np.load(BANK/'reference.npy',mmap_mode='r')
 fp=signed_array(D/'prints.npy',FPRINT)
 for i in range(0,n,4096):
  ix=slice(i,i+4096);x[ix]=togpu(ref[ix].copy(),dev);bits[ix]=togpu(fp[h['index'][ix]],dev)
 assert (x.norm(dim=1)-1.).abs().max()<.0001
 return x,bits
def molecules(name,dev):
 assert name in LATEVEC
 from metric_light18 import LATE
 g=I/'evaluation'/(name+'.npz');assert sha(g)==LATE[name]
 w=BANK/'common_isotropic/whitening_4.npz'
 assert sha(w)==load(BANK/'reference.json')['transform']
 stat=read(w,'mean','transform');x=late(name,dev)
 y=transform(x,*[togpu(stat[k],dev)for k in ('mean','transform')])
 del x
 return y,togpu(read(g,'five')['five'],dev)
ANN=('pfam','interpro','before24_mf','before24_bp','before24_cc')
def protein(dev):
 p=A/'full';versions={}
 def file(rel):
  f=p/rel;versions[rel]=sha(f);return f
 z=read(file('axis.npz'),'axis_sha256','acc')
 assert str(z['axis_sha256'])=='aa8a70f71fe1c5a18bdcff89775e0eff44031f172fc5b9d4b977781e1281a8ec'
 a=read(file('embeddings.npz'),'axis_sha256','acc',*ANN)
 assert np.array_equal(z['acc'],a['acc'])and str(a['axis_sha256'])==str(z['axis_sha256'])
 parts=[];present=[];kinds=[]
 def add(v,kind):
  # Catalogue-only pooled centring, including rows without pharmacology.
  x=togpu(v,dev).float()
  mask=torch.isfinite(x).all(1)&(x.abs().sum(1)>1.e-7)
  ok=x[mask];mean=ok.mean(0);scale=ok.std(0).clamp_min(1.e-4)
  y=nnf.normalize(((x-mean)/scale).clamp(-5.,5.),dim=1)
  assert mask.sum()>1000
  y=torch.where(mask[:,None],y,0.)
  assert torch.isfinite(y).all()
  parts.append(y.half());present.append(mask);kinds.append(kind)
 for key,cols,kind in [('esm',[0,2],0),('esm_domain',[2],1),('esm_cavity',[0,1,2,3],2)]:
  m=np.load(file(key+'.npy'),mmap_mode='r')
  for k in cols:add(m[:,k].copy(),kind)
  del m
 ann=np.column_stack([a[k]for k in ANN]);assert ann.shape[1]<=1280
 add(np.pad(ann,((0,0),(0,1280-ann.shape[1]))),3)
 known=np.flatnonzero(active_bank())
 return (torch.stack(parts,1),torch.stack(present,1),togpu(np.array(kinds),dev)),togpu(known,dev),versions
def sample(d,size):
 i=torch.randint(len(d['first']),(size,),device=d['first'].device)
 first=d['first'][i];z=d['zeros'][i];o=d['ones'][i]
 def idx(m):return (torch.rand(len(i),device=i.device)*m).int().clamp_min(0).minimum(m-1)
 return d['lookup'][first+z+idx(o)].long(),d['lookup'][first+idx(z)].long()
def unpackbits(x):
 shifts=torch.arange(7,-1,-1,dtype=torch.uint8,device=x.device)
 return ((x[...,None]>>shifts)&1).reshape(len(x),5,2048).float()
