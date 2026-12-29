"""Study-specific chemistry projected without test statistics.

Inputs are approved Phase XVII packed five-view fingerprints and the frozen
signed graph (256) and language (128) sketches. A missing language row has
zero weight for that row. Input arrays are independent from one another.
"""
from pathlib import Path
import numpy as np
from fragment_profile18 import validate,check

SEED=826013
SIZES=(256,128,64,64,64,64,64)
SCALES=(.27,.13,.17,.13,.11,.1,.09)
WIDTH=sum(SIZES)
def layout():
 rng=np.random.default_rng(SEED)
 return [(rng.permutation(2048),rng.choice(np.array([-1.,1.],'f'),2048))for _ in range(5)]
def blocks():
 a=0
 for j,size in enumerate(SIZES):
  yield j,slice(a,a+size)
  a+=size
def project(five,graph):
 """Deterministic, uncentred representation independent of all other inputs."""
 x=validate(five);u=np.asarray(graph)
 check(u.shape==(len(x),384)and u.dtype.kind=='f'and np.isfinite(u).all(),'Graph/language input')
 check((np.abs(u[:,:256]).sum(1)>0).all(),'Missing chemical graph')
 result=np.empty((len(x),WIDTH),'f2')
 result[:,:384]=u
 for j,(ix,sign)in enumerate(layout()):
  bits=np.unpackbits(x[:,j],axis=1,bitorder='little')
  shuffled=(bits[:,ix].astype('f')*sign).reshape(len(x),32,64)
  result[:,384+j*64:448+j*64]=shuffled.sum(1)
 check(np.isfinite(result).all(),'Chemical overflow')
 return result
def normalize(x,mean,scale):
 """Within-row geometry with historical centering and a missing view guard."""
 row=np.asarray(x,dtype='f')
 check(row.ndim==2 and row.shape[1]==WIDTH and np.isfinite(row).all(),'Unrecognized query projection')
 active=(row[:,256:384]!=0).any(1)
 y=(row-mean)*scale
 y[~active,256:384]=0
 for index,sl in blocks():
  b=y[:,sl]
  b*=np.sqrt(SCALES[index]/np.maximum(1.e-8,np.einsum('ij,ij->i',b,b)))[:,None]
 # Missing language features contribute no affinity. Renormalize per molecule.
 y*=np.reciprocal(np.sqrt(np.sum(y*y,axis=1).clip(.0001)))[:,None]
 return y
def groupmax(x,start):return np.maximum.reduceat(x,start,axis=1)
class Series:
 """Study-level historical prototypes grouped by direct donor, never by recipient."""
 def __init__(self,data):
  self.data=data
  self.mean=data['mean'];self.scale=data['scale']
  self.donors=data['donor']
  self.n=len(self.donors)
  self.start=data['start']
  self.proto=data['proto'].astype('f')
  self.positive=data['positive'];self.weak=data['weak']
  self.weight=data['weight'];self.paired=data['paired']
  count=len(self.positive)
  check(self.proto.ndim==2 and self.proto.shape[1]==WIDTH and self.proto.shape[0]>0,'Prototype shape')
  check(self.start.shape==(self.n,)and self.start[0]==0 and self.start[-1]<count and (np.diff(self.start)>0).all(),'Donor grouping')
  check(self.weak.shape==self.paired.shape==self.weight.shape==(count,),'Study grouping')
  check(self.mean.shape==self.scale.shape==(WIDTH,)and (self.scale>0).all(),'Chemistry normalization')
  check((self.paired==((self.positive>=0)&(self.weak>=0))).all(),'Conflicting signs')
  check(((self.positive>=0)|(self.weak>=0)).all(),'Unmeasured paper')
  for key in (self.positive,self.weak):check(key.min()>=-1 and key.max()<len(self.proto),'Study role')
  for key in (self.proto,self.mean,self.scale,self.weight):check(np.isfinite(key).all(),'Non-finite prototype')
 def raw(self,x):
  # All real-valued matrix products see the same shape for any request size.
  # Caller padding is dropped immediately, before any aggregation.
  n=len(x)
  check(0<n<=192,'Internal block limit')
  q=normalize(x,self.mean,self.scale)
  padded=np.zeros((192,WIDTH),'f');padded[:n]=q
  z=(padded@self.proto.T)[:n]
  # Missing reports must not be treated as weak or as a zero cosine.
  p=z[:,self.positive];w=z[:,self.weak]
  p[:,self.positive<0]=-2.;w[:,self.weak<0]=-2.
  h=np.maximum(p,w)
  # Mild shrinkage of very small series. Concentrations and support sizes
  # do not enter the training label or the input domain hierarchy.
  h*=self.weight
  value=groupmax(h,self.start)
  a=groupmax(p,self.start)
  # An absent positive subseries provides no evidence of a response.
  a[a<-1.1]=0.
  # Both signs must be observed on this protein in the same publication.
  # Preserve direction at the strongest such matching paper. Tied papers
  # are averaged, retaining a single vote for a study context.
  h[:,~self.paired]=-2.
  gap=np.where(self.paired,(p-w).clip(-.5,.5),0.)
  hmax=groupmax(h,self.start)
  d=self.data['row']
  selected=(h==hmax[:,d])&self.paired
  num=np.add.reduceat(np.where(selected,gap,0.),self.start,axis=1)
  denom=np.add.reduceat(selected.astype('f'),self.start,axis=1).clip(1.)
  paired=(num/denom)*np.clip((hmax-.08)*2.,0.,1.)
  return value,a,paired
 def score(self,x):
  h,p,u=self.raw(x)
  mean=self.data['reference_mean']
  scale=self.data['reference_sd']
  z=((h-mean[0])/scale[0]).clip(-3.,9.)
  a=((p-mean[1])/scale[1]).clip(-3.,9.)
  # A positive-only donor need not be distinguished by the series contrast.
  # Unpaired sources have a zero value in the last array.
  return tuple(np.ascontiguousarray(v,dtype='f')for v in (h,z,a,(6.*u).clip(-2.,2.)))

