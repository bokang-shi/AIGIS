"""Ready-to-use chemistry and conformer correction on the locked 72 slots.

Only the direct analogues and non-degenerate ETKDG ensembles are needed.
A separate comparison computes the change to the incumbent before passing
the same ten candidates through dose, challenge and review. Structural
proposal slots trained the calibrators but do not enter this decision rule.
"""
from __future__ import annotations
import numpy as np
from pathlib import Path
import json
from types import SimpleNamespace
import lightgbm as lgb
from threadpoolctl import threadpool_limits
from bench import TGT,THREADS,HERE,sha,read,validate
from recognition18 import Decision,confidence,require,finite
import spatial_build18 as build
import spatial_views18 as views
import spatial_search18 as witness
import spatial_attach18 as mapping
import spatial_nested18 as linked
ARM=('base','combined')
SEARCH=('graph','ensemble')
STEPS=('active','observed','conditional','rank')
ROUTE='original_cp_combined'
NATIVE=72
QB=128
def physical_view(z):
 # The calibrated address cache stores both conformer count and molecule
 # size as zero for every failed or unsupported geometry. The raw builder
 # records size before it has attempted embedding, so mask it explicitly.
 physical=np.column_stack((z['count'],z['atoms'])).astype('f')
 physical[z['status']!=1]=0.
 return physical
def position(ids):
 return np.where(ids>=0,np.arange(NATIVE),-1).astype('i2')
def features(n,channels):
 return np.zeros((n,NATIVE,channels,2,4),'f2')
def compute(mode,ids,native,data,bank):
 q,j=np.where(ids>=0)
 x=dict(ids=ids,x=native.astype('f2'),idx=position(ids))
 y,cols=linked.gather(x,data,bank,q,j,mode)
 require(cols==linked.layout(mode),'unexpected inference columns')
 return q,j,y
def correction(heads,ids,present):
 active=confidence(ids,heads['combined'],heads['base'])
 return np.where(present[:,None],active,0.).astype('f')
def assess(models,ids,x,material,matrix,threads):
 n=len(ids)
 finite(x,(n,NATIVE,len(linked.COLUMNS)),'original slate fields')
 require(ids.shape==(n,NATIVE)and np.all((ids>=0).sum(1)>=10),'slot count')
 heads={}
 for arm in ARM:
  q,j,display=compute(arm,ids,x,material,matrix)
  local={}
  for role in STEPS:
   values=np.zeros_like(ids,'f2')
   values[q,j]=models[arm,role].predict(display,raw_score=True,num_threads=threads)
   require(np.isfinite(values).all(),'non-finite spatial head')
   local[role]=values.astype('f')
  heads[arm]=local
 return heads,correction(heads,ids,material['present'])
def learned(packet,fold):
 require(fold in range(4),'outer role')
 models={}
 for arm in ARM:
  expected=linked.layout(arm)
  for role in STEPS:
   name=f'f{fold}_{arm}_{role}'
   model=lgb.Booster(model_str=packet[name].tobytes().decode('utf8'))
   require(model.num_feature()==len(expected)and packet[arm+'_columns'].tolist()==expected,'head schema')
   models[arm,role]=model
 return models
class Geometry:
 """Reference projection and query-local search with a fixed batching convention."""
 def __init__(self,path,*,digest,fold,threads=THREADS):
  path=Path(path);info=path/'manifest.json'
  require(sha(info)==digest,'spatial model identity')
  registration=json.loads(info.read_text())
  require(registration['scope']==ROUTE and registration['rdkit']==build.rdBase.rdkitVersion,'model chemistry')
  require(registration['native_columns']==list(linked.COLUMNS),'receptor contract')
  for f,h in registration['source'].items():require(sha(HERE/f)==h,'unregistered '+f)
  for f,h in registration['files'].items():require(sha(path/f)==h,'reference file '+f)
  self.models=learned(read(path/'trees.npz'),fold)
  self.fold=fold;self.threads=threads
  self.records=read(path/'receivers.npz')
  self.support=self.records['support_matrix'];self.eligible=self.records['eligible']
  self.lookup=mapping.channel(self.records['receivers'])
  self.refs={k:np.load(path/(k+'.npy'),allow_pickle=False,mmap_mode='r')for k in SEARCH}
  self.dim=len(self.records['prior'])
  for v in self.refs.values():require(v.dtype==np.int32 and v.shape==(self.dim,witness.C),'reference dimensions')
  self.projectors=read(path/'transforms.npz')
  self.spatial,self.graph_code=views.binary()
  self.accumulate,self.witness_code=witness.executable()
 def project(self,z):
  n=len(z['status'])
  require(n>0 and (z['status']==1).all(),'invalid conformers')
  vectors,_=views.evaluate(self.spatial,z)
  trial=vectors.astype('f2');out={}
  for name in SEARCH:
   h=self.projectors[name+'_mean'];w=self.projectors[name+'_projection']
   raw=trial[:,views.VIEWS.index(name)]
   encoded=np.empty((n,witness.C),'f2')
   # Pad to a fixed row block to avoid single-row GEMV reductions.
   for i in range(0,n,QB):
    p=min(n-i,QB);u=np.zeros((QB,len(h)),'f')
    u[:p]=raw[i:i+p].astype('f')-h
    encoded[i:i+p]=witness.standard(u@w)[:p]
   values=witness.standard(encoded.astype('f'))
   out[name]=np.ascontiguousarray(np.rint(values.astype('d')*524288.)/524288.)
  return out
 def prepare(self,z,ids,*,coordinates=None):
  n=len(ids)
  require(len(z['status'])==n and n>0,'query rows')
  matrix=features(n,len(witness.KEYS))
  keep=np.flatnonzero(z['status']==1)
  info=dict(support=self.support,present=z['status']==1,physical=physical_view(z),
   context=np.zeros((n,len(witness.KEYS),len(witness.CUES)),'f'))
  if len(keep):
   if coordinates is None:coordinates=self.project(views.subset(z,keep))
   for name in SEARCH:
    column=witness.KEYS.index(name);db=self.refs[name].astype('d')/524288.
    require(coordinates[name].shape==(len(keep),witness.C),'query coordinate axes')
    for first in range(0,len(keep),witness.STEP):
     sl=slice(first,first+witness.STEP);where=keep[sl]
     products=witness.similarity(coordinates[name][sl],db)
     values,_,_,ctx=witness.resolve(self.accumulate,products,self.records)
     matrix[where,:,column]=mapping.project(ids[where],self.lookup,values.astype('f2'))
     info['context'][where,column]=ctx
     del products,values
    del db
  return info,matrix
 def fields(self,smiles,ids):
  validate(ids,self.eligible,pad=True)
  require(ids.shape==(len(smiles),NATIVE)and len(ids)>0,'legacy slots')
  z=build.build(smiles)
  with threadpool_limits(limits=self.threads):
   info,matrix=self.prepare(z,ids)
  return info,matrix,z['status']
 def score(self,smiles,ids,native):
  info,matrix,status=self.fields(smiles,ids)
  heads,agreement=assess(self.models,ids,native,info,matrix,self.threads)
  return SimpleNamespace(heads=heads,agreement=agreement,status=status)
 def slate(self,smiles,slate):
  fields=np.stack([slate.field(k)for k in linked.COLUMNS],axis=-1)
  return self.score(smiles,slate.ids,fields)
def corrected(chemistry,spatial,*,order_only=False):
 """Compose with the upstream historical recognition correction in order."""
 if order_only:policy=(0.,.28,0.)
 else:policy=(.31,.16,.12)
 signal=spatial.agreement
 require(signal.shape==chemistry.ids.shape,'unaligned correction')
 a,b,c=policy
 return Decision(chemistry.ids,chemistry.entry+a*signal,chemistry.priority+b*signal,chemistry.challenge+c*signal,
    signal,spatial.heads)
