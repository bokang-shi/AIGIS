"""Protein-kernel projections of query-specific historical chemistry.

Each chemical field uses direct donors only. Candidate utilities receive
no label, protein identifier, test prevalence or other prediction row.
"""
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from fragment_profile18 import check

CHANNELS=('seq','family','pfam','mf','pathway','physical','neighbors','esm_33','esm_domain_33')
CHEM=('reported','active','enrichment','within','angular','focus')
TRACKS=('structure','function','joint')
PROJECTIONS=('raw','ridge')
RIDGE=.31
def fields():
 names=[f'{kernel}_{op}_{kind}'for kernel in TRACKS for op in PROJECTIONS for kind in CHEM]
 names+=[f'{kernel}_near_{kind}'for kernel in TRACKS for kind in ('active','within','density','report')]
 names+=[f'{kind}_{channel}'for kind in ('primary','weighted')for channel in CHANNELS]
 return names
NAMES=tuple(fields())
def rowunit(x,eps=.09):
 z=x-x.mean(1,keepdims=True,dtype='f')
 return z/np.sqrt(np.mean(z*z,axis=1,keepdims=True,dtype='f')+eps**2)

def signals(raw):
 h,z,a,gap=raw
 n,d=h.shape
 check(all(x.shape==(n,d) and np.isfinite(x).all()for x in raw),'Historical chemical fields')
 # The nearest ligand-series affinity and receptor-relative excess are
 # kept separate. Absent active evidence contributes zero.
 # Report support remains available for every measured donor. Within-article sign is a distinct field.
 confidence=.55*z+.45*a
 logits=.62*confidence+4.2*h
 pi=np.exp((logits-logits.max(1,keepdims=True)).clip(-19,0))
 pi/=pi.sum(1,keepdims=True)
 focus=pi*np.sqrt(d)
 values=(rowunit(z),rowunit(a),rowunit(a-z,.21),rowunit(gap,.25),rowunit(h,.07),rowunit(focus,.05))
 x=np.stack(values).clip(-9.,9.).astype('f')
 ids=np.argpartition(-pi,6,axis=1)[:,:6]
 w=np.take_along_axis(pi,ids,axis=1)
 order=np.lexsort((ids,-w),axis=1)
 ids=np.take_along_axis(ids,order,1)
 # Explicitly resolve ties at the last of the six positions.
 floor=np.take_along_axis(pi,ids[:,-1:],1)
 tie=(pi==floor).sum(1)>(w==floor).sum(1)
 if tie.any():ids[tie]=np.argsort(-pi[tie],axis=1,kind='stable')[:,:6]
 mass=np.take_along_axis(pi,ids,axis=1)
 mass/=mass.sum(1,keepdims=True)
 return x,ids,mass

def kernel(arr,kind):
 # All ridge kernels are nonnegative sums or products of Gram matrices.
 # The physical edge itself has no PSD guarantee and is used only as an
 # anchor feature. The normalized shared-neighbour kernel is admissible.
 a=.30*arr[0]+.42*arr[7]+.28*arr[8]
 if kind=='structure':return a
 b=.20*arr[1]+.19*arr[2]+.31*arr[3]+.14*arr[4]+.16*arr[6]
 if kind=='function':return b
 if kind=='joint':return .38*a+.33*b+.29*a*b
 raise ValueError(kind)
def operator(v,kind):
 k=kernel(v,kind)
 check(np.isfinite(k).all()and k.shape[0]==k.shape[1]and np.allclose(k,k.T,atol=.002),'Historical protein kernel')
 k=(k+k.T)*.5
 mu=k.mean(0)
 k-=mu[:,None];k-=mu[None,:];k+=mu.mean()
 k.flat[::len(k)+1]+=RIDGE
 return mu,cho_factor(k,lower=True,overwrite_a=True,check_finite=False)
def unitcols(x,eps):
 return x/np.sqrt(np.einsum('ij,ij->j',x,x)+eps**2)[None,:]
def regress(section,kind,op):
 mu,coef=op
 z=kernel(section,kind)
 z-=mu[:,None];z-=z.mean(0,keepdims=True)
 # Signal transfer before and after accounting for redundancy among
 # closely related donors. Both weights are normalized per recipient.
 w=unitcols(z,.17)
 t=unitcols(cho_solve(coef,z,check_finite=False),.3)
 best=np.argmax(z,axis=0)
 return np.stack([w.T,t.T]).astype('f2'),best
class Geometry:
 """Projection matrices constructed from the approved direct bank only."""
 def __init__(self,reference,links):
  check(reference.ndim==links.ndim==3 and reference.shape[0]==links.shape[0]==9,'Protein feature axes')
  d=links.shape[1];m=links.shape[2]
  check(reference.shape==(9,d,d)and d>8 and m>0,'Historical donor geometry')
  self.d=d;self.m=m
  self.weights=np.empty((len(TRACKS),len(PROJECTIONS),m,d),'f2')
  self.best=np.empty((len(TRACKS),m),'i4')
  self.links=links
  control=reference.astype('f')
  for j,kind in enumerate(TRACKS):
   op=operator(control,kind)
   for h in range(0,m,384):
    pos=slice(h,h+384)
    q,b=regress(links[:,:,pos].astype('f'),kind,op)
    self.weights[j,:,pos]=q
    self.best[j,pos]=b
  check(np.isfinite(self.weights).all(),'Historical geometry')
 def project(self,raw,rows,recipients):
  # Inputs can be sparse matched pairs or a complete submitted shortlist.
  # Fixed padded GEMM shapes avoid dependence on query order and batching.
  n=len(raw[0])
  check(0<n<=192 and self.d==raw[0].shape[1],'Episode size')
  q=np.asarray(rows);t=np.asarray(recipients)
  check(len(q)>0 and q.ndim==1 and q.shape==t.shape and q.min()>=0 and q.max()<n and t.min()>=0 and t.max()<self.m,'Episode rows')
  c,anchors,mass=signals(raw)
  block=np.zeros((len(CHEM),192,self.d),'f')
  block[:,:n]=c
  sub,ix=np.unique(t,return_inverse=True);ix=ix.ravel()
  feature=np.empty((len(q),len(NAMES)),'f')
  y=block.reshape(-1,self.d);a=0
  for channel in range(len(TRACKS)):
   # Include only the target columns requested by the caller in this gram
   # product. No other target's molecule or assay enters a column.
   for j in range(len(PROJECTIONS)):
    z=np.zeros((len(CHEM),192,len(sub)),'f')
    for h in range(0,len(sub),384):
     loc=slice(h,h+384);draw=sub[loc]
     w=np.zeros((384,self.d),'f');w[:len(draw)]=self.weights[channel,j,draw]
     z[:,:,loc]=(y@w.T).reshape(len(CHEM),192,384)[:,:,:len(draw)]
    feature[:,a:a+len(CHEM)]=z[:,q,ix].T
    a+=len(CHEM)
    del z
  for j in range(len(TRACKS)):
   chosen=self.best[j,t]
   for key in (1,3,5,0):
    feature[:,a]=c[key,q,chosen];a+=1
  r=self.links[:,anchors[q],t[:,None]].astype('f')
  feature[:,a:a+len(CHANNELS)]=r[:,:,0].T;a+=len(CHANNELS)
  feature[:,a:a+len(CHANNELS)]=np.einsum('ijk,jk->ji',r,mass[q],optimize=False);a+=len(CHANNELS)
  check(a==len(NAMES)and np.isfinite(feature).all(),'Alignment features')
  return feature

