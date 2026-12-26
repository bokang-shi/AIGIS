"""Independent frozen scorer and an optional supplied-library direct reranking.

This module requires no labels, assessment metadata, role outcomes, study
dates or query identifiers. The candidates are the historical bank offers,
in the construction order of the 112 direct slots. All outputs rank only
direct offers. The caller preserves the competitive global role budget.
"""
import numpy as np
from pathlib import Path
import json,hashlib
import joint_panel_evidence18 as ep
HEADS=('credit','without','activity','isolated','observation','balanced','list','specific')
RECIPES=('self','credit','specific','joint','measured','rarity','list','calibrated')
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def pack(ids,feature,columns):
 if tuple(columns)!=ep.LABELS:raise ValueError('Wrong offer columns')
 return ep.prepare(ids,feature)
def logits(raw):
 # The activity head is conditional on measured interactions. Observation
 # estimates the probability of being measured. Its complement cannot be
 # interpreted as inactivity.
 sign=-np.logaddexp(0.,-raw['activity'])
 isolated=-np.logaddexp(0.,-raw['isolated'])
 response=raw['observation']+sign
 merit=.39*raw['credit']+.16*response+.23*raw['specific']+.12*raw['balanced']+.10*raw['list']
 return dict(self=raw['without']+.26*isolated,credit=raw['credit'],specific=raw['specific'],
      joint=merit,measured=merit+.68*sign,rarity=.56*raw['balanced']+.44*merit,
      list=raw['list'],calibrated=.33*merit+.67*response)
def orders(ids,raw):
 result={};diagnostic={}
 for k,value in logits(raw).items():
  idx=np.argsort(-value,axis=1,kind='stable')[:,:12]
  first=ep.gather(value,idx[:,:4]);first0=first[:,0]
  top=idx[:,:1]
  good='isolated' if k=='self'else'activity'
  credits='without'if k=='self'else'credit'
  a=ep.gather(raw[credits],top)[:,0]
  s=ep.gather(raw[good],top)[:,0]
  result[k]=ep.gather(ids,idx).astype('i4')
  diagnostic[k]=np.stack([first0,first0-first[:,1],first0-first[:,3],a,s],axis=1).astype('f')
 return result,diagnostic
class Response:
 def __init__(self,root,contract,threads=2):
  import lightgbm as lgb
  root=Path(root);self.nthreads=threads;self.boosters={};self.index={}
  if not 1<=threads<=8:raise ValueError('Use 1 to 8 threads')
  if set(contract)!=set(HEADS):raise ValueError('All eight signed heads are required')
  for k in HEADS:
   p=root/(k+'.txt')
   if sha(p)!=contract[k]:raise ValueError('Wrong model for '+k)
   self.boosters[k]=lgb.Booster(model_file=str(p),params={'num_threads':threads})
 def score(self,columns,x):
  n,m,_=x.shape
  values={}
  for k,model in self.boosters.items():
   cols=model.feature_name()
   if not set(cols)<=set(columns):raise ValueError('Incompatible model columns')
   if k in ('without','isolated')and any(v.startswith('peer_')for v in cols):
    raise ValueError('Blind control contains library features')
   if tuple(cols)==tuple(columns):a=x
   else:a=np.ascontiguousarray(x[:,:,[columns.index(c)for c in cols]])
   out=model.predict(a.reshape(n*m,-1),num_threads=self.nthreads,raw_score=True)
   if not np.isfinite(out).all():raise ValueError('Non-finite direct utility')
   values[k]=np.asarray(out,'f').reshape(n,m)
  return values
 def predict(self,bank,peers,similarity,reference=None,batch=384,callback=None):
  if len(bank['ids'])!=len(peers)or not len(peers):raise ValueError('Graph and offers disagree')
  answer={};signals={}
  for start in range(0,len(peers),batch):
   idx=slice(start,start+batch)
   columns,x=ep.assemble(bank,idx,peers[idx],similarity[idx],reference=reference)
   y,g=orders(bank['ids'][idx],self.score(columns,x))
   for h in RECIPES:
    answer.setdefault(h,[]).append(y[h]);signals.setdefault(h,[]).append(g[h])
   if callback is not None:callback(start,len(peers))
  return {k:np.concatenate(v)for k,v in answer.items()},{k:np.concatenate(v)for k,v in signals.items()}
def direct_only(full,known,new,protect=0):
 """Keep unavailable targets, and the first protected direct targets, fixed."""
 n=len(full)
 full=np.asarray(full);known=np.asarray(known);new=np.asarray(new)
 if full.shape!=(n,10)or new.shape!=(n,12)or known.shape!=(ep.N,)or known.dtype.kind!='b':
  raise ValueError('Expected ten competitive slots and twelve direct offers per query')
 if not 0<=protect<=10:raise ValueError('Invalid direct prefix length')
 for x in (full,new):
  if x.min()<0 or x.max()>=ep.N or (np.diff(np.sort(x,axis=1))==0).any():
   raise ValueError('Ranks must be distinct reviewed targets')
 if not known[new].all():raise ValueError('Direct offers must all come from the active historical bank')
 active=known[full]
 keep=active&(active.cumsum(1)<=protect)
 prior=((new[:,:,None]==full[:,None,:])&keep[:,None,:]).any(2)
 candidates=ep.gather(new,np.argsort(prior,axis=1,kind='stable'))
 move=active&~keep
 revised=np.where(move,ep.gather(candidates,(move.cumsum(1)-1).clip(0)),full)
 if not np.array_equal(active,known[revised]):raise RuntimeError('Direct role change')
 return revised
