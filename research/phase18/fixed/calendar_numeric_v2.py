"""Exact C/P23 inference arithmetic. Generated with calendar_extract18.py.

This module instantiates the original-benchmark role in isolation. Its
training cardinality does not alter the chronological service's globals.
"""
from pathlib import Path
import numpy as np
import ctypes as ct
from scipy.special import logsumexp,log_expit
from series_service18 import require,observe,positions,fn,sha
N=481044
# Original numerical module series_service18 268f67b352cc9750da729cf65d4dc6af7d546e09e40204c1354fe1943016d597
class Native:
 def __init__(self,path,pin,threads=1):
  require(sha(path)==pin,'native search')
  self.lib=ct.CDLL(str(Path(path).resolve()))
  self.threads=int(threads)
  require(1<=self.threads<=32,'thread count')
  for name,args in [('series_binary',6),('series_sparse',9)]:
   f=getattr(self.lib,name)
   f.argtypes=[ct.c_int]*4+[ct.c_void_p]*args
   f.restype=ct.c_int
 def binary(self,x,d,qm,dm):
  for z,shape,dtype in ((x,(len(x),5,256),'u1'),(d,(N,5,256),'u1'),(qm,(len(x),5),'u2'),(dm,(N,5),'u2')):
   require(z.shape==shape and z.flags.c_contiguous and z.ctypes.data%8==0 and z.dtype==np.dtype(dtype),'molecular views')
  ids=np.empty((len(x),2,128),'i4');score=np.empty(ids.shape,'f')
  status=self.lib.series_binary(len(x),N,128,self.threads,*(a.ctypes.data for a in (x,d,qm,dm,ids,score)))
  require(not status and np.all((ids>=0)&(ids<N))and np.isfinite(score).all(),'binary search')
  return ids,score
 def sparse(self,q,view,k):
  inv=view['inverse'];mass=view['mass']
  require(q.shape[1]==inv.shape[0]and inv.shape[1]==N and mass.shape==(N,),'reference sizes')
  require(mass.dtype==np.dtype('f')and mass.flags.c_contiguous,'molecular mass')
  ids=np.empty((q.shape[0],k),'i4');score=np.empty_like(ids,dtype='f')
  vals=(*positions(q),*view['positions'],mass,ids,score)
  status=self.lib.series_sparse(q.shape[0],N,k,self.threads,*(a.ctypes.data for a in vals))
  require(not status and np.all((ids>=-1)&(ids<N))and np.isfinite(score).all(),'unfolded molecules')
  return ids,score
def views(raw,ref,j,name):
 matrix,coverage=observe(raw,name,j,ref)
 df=ref['df']
 weights=np.minimum(10.,np.log((N+1.)/(df+.5)))**1.12
 query=matrix.astype('f')
 query.data=(1.+.25*np.log(query.data))*weights[query.indices].astype('f')
 query.eliminate_zeros();query.sort_indices()
 profile=None
 if name!='core':
  use=df>=3
  x=matrix[:,use].astype('f')
  coef=np.log((N+1.)/(df[use]+.5)).clip(0.,10.)
  x.data=(1.+.25*np.log(x.data))*coef[x.indices].astype('f')
  frac=(np.diff(x.indptr)/coverage.clip(1)).astype('f')
  profile=(fn.norm(x),ref['marginal'],frac)
 return query,profile
# Original numerical module series_bridge18 9f28f9186dde5a5b7d8dc7c750ef730e332e63f8743f748cdfb7bf16e49b4554
def construct(x,ids,names,history):
 valid=ids>=0
 y=history['value']
 out={}
 def raw(name):return x[:,:,names.index(name)].astype('f')
 def add(key,v):
  assert v.shape==valid.shape and np.isfinite(v).all()and key not in out
  out[key]=np.where(valid,v,0.).astype('f2')
 def evidence(v):
  score=np.where(valid,v,-1.e5)
  rank=np.argsort(np.argsort(-score,axis=1,kind='stable'),axis=1,kind='stable')
  gap=score-np.partition(score,-10,axis=1)[:,-10:-9]
  top=score-score.max(1,keepdims=True)
  pool=score-logsumexp(score,axis=1,keepdims=True)
  return dict(centred=gap.clip(-9.,12.),relative=top.clip(-16.,0.),log_rank=np.log1p(rank),share=pool.clip(-16.,0.))
 for name,v in y.items():
  add(name,v)
  if name in ('active','observed','ranking','direct','pooled','sequence_panel_priority','sequence_bare_priority'):
   for label,transformed in evidence(v).items():add(name+'_'+label,transformed)
 active=log_expit(y['active'])
 obs=log_expit(y['observed'])
 factor=obs+log_expit(y['conditional'])
 weak=obs+log_expit(-y['conditional'])
 split=.62*active+.38*factor
 for label,feature in [('factorised',factor),('weak',weak),('response_ratio',factor-active),
     ('neighbor_increment',y['active']-y['neighbor_null']),('within_increment',y['active']-y['response_null']),
     ('pooled_increment',y['pooled']-y['direct']),('post_increment',y['active']-y['pooled'])]:
  add(label,feature)
 for stream,v in (('split',split),('weak',weak)):
  transformed=evidence(v)
  for label,feature in transformed.items():add(stream+'_'+label,feature)
  for name in ('order','anchor','record','mol_log','adjust_log','prior'):
   b=evidence(raw(name))
   add(stream+'_'+name+'_gap',transformed['centred']-b['centred'])
   add(stream+'_'+name+'_vote',transformed['log_rank']-b['log_rank'])
   add(stream+'_'+name+'_dual',np.minimum(transformed['relative'],b['relative']))
 if 'sequence_panel_priority'in y:
  add('residual_latent',y['sequence_panel_reported']-active)
  add('residual_observed',y['sequence_panel_observed']-obs)
  add('residual_receptor',y['sequence_panel_priority']-y['sequence_bare_priority'])
 return np.stack(list(out.values()),axis=2),list(out)
