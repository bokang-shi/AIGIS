"""C/P23 development-role distillation for the 72 nominated targets.

This supplementary archive contains historical training structures and
measurements. It is not approved for the independently screened temporal
or novel-protein roles. Repeated structures are identified for reporting.
No query predictions or outcomes are stored in the archive.
"""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import json,hashlib
import lightgbm as lgb
import series_service18 as rt
import calendar_numeric18 as numeric
from recognition18 import confidence,require,finite
from series_service18 import fn
ROOT=Path(__file__).resolve().parent
H=481044
TASKS=('active','observed','conditional','direct','pooled','neighbor_null','response_null','ranking')
ROLES=('active','observed','conditional','rank')
ARMS=('native','distilled')
ROLE='original_only'
CODE=('calendar_service18.py','calendar_numeric18.py','series_service18.py','series_functions18.py',
   'series_reception18.py','recognition18.py','series_neighbors.cpp')
def source():return {k:rt.sha(ROOT/k)for k in CODE}
def members(path,expected):
 file=path/'service.json';require(rt.sha(file)==expected,'calendar archive identity')
 stamp=json.loads(file.read_text('utf8'))
 require(stamp['role']==ROLE and stamp['historical']==H==numeric.N and stamp['eligible']==2117,'historical scope')
 require(not stamp['temporal']and stamp['queries_in_service']==0,'training-only archive')
 require(stamp['source']==source()and stamp['engine']==rt.rdBase.rdkitVersion,'inference version')
 for k,v in stamp['files'].items():require(Path(k).name==k and rt.sha(path/k)==v,'identity '+k)
 return stamp
def booster(packet,key,feature_names):
 require(packet[key+'_columns'].tolist()==feature_names,'historical feature names')
 tree=lgb.Booster(model_str=packet[key].tobytes().decode('utf8'))
 require(tree.num_feature()==len(feature_names),'historical feature count')
 return tree
class Calendar:
 """The fold argument must match the upstream model's excluded role."""
 def __init__(self,path,*,receipt,fold,threads=1,native=None,native_digest=None):
  root=Path(path)
  card=members(root,receipt)
  self.receipt=receipt;self.card=card
  if native is None:native=root/'series.so';native_digest=card['files']['series.so']
  self.search=numeric.Native(native,native_digest,threads)
  self.threads=threads
  self.data=rt.repository(root/'historical.npz')
  self.layout=card['layout']
  self.eligible=self.data['db']['eligible']
  require(self.eligible.shape==(2637,)and self.eligible.sum()==2117,'evaluation axis')
  self.terms={}
  for name in rt.CHANNELS:
   data=rt.repository(root/(name+'.npz'))
   data['positions']=rt.positions(data['inverse'])
   self.terms[name]=data
  self.trees={}
  with np.load(root/'trees.npz',allow_pickle=False)as packet:
   self.trees={k:booster(packet,'prior_'+k,fn.selection(self.layout,k)[2])for k in TASKS}
   self.native=card['native']
   self.extra=card['extra']
   self.heads={}
   self.fold=fold
   require(fold in range(4),'outer rotation')
   for arm in ARMS:
    cols=['native/'+t for t in self.native]
    if arm=='distilled':cols+=['distilled/'+t for t in self.extra]
    self.heads[arm]={k:booster(packet,f'f{fold}_{arm}_{k}',cols)for k in ROLES}
 def historical(self,strings,packed,ids,*,guard=True):
  strings=list(strings)
  x=np.ascontiguousarray(packed)
  n=len(strings)
  require(0<n<=256 and x.shape==(n,5,256)and x.dtype==np.uint8,'molecular representation')
  require(ids.shape==(n,72),'nominated IDs');fn.validate(ids,self.eligible,pad=True)
  encoded=fn.encode(strings,x[:,0],np.ones(n,bool))
  freq=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(1).astype('u1')
  pop=freq[x].sum(2).astype('u2')
  db=self.data;bank={};profiles={}
  bank['binary_id'],bank['binary_sim']=self.search.binary(x,db['fp'],pop,db['population'])
  for j,name in enumerate(rt.CHANNELS):
   record=self.terms[name]
   query,profile=numeric.views(encoded,record,j,name)
   if profile is not None:profiles[name]=profile
   bank[name+'_id'],bank[name+'_sim']=self.search.sparse(query,record,rt.DEPTH[j])
  z,layout=fn.role_block(db['db'],db['graphs'],profiles,bank,np.arange(n),H,ids)
  require(layout==self.layout and np.array_equal(z['ids'][:,128:],ids),'historical candidate lookup')
  z['descriptors']=np.column_stack((encoded['descriptor'],pop)).astype('f2')
  scores={}
  for name in TASKS:
   sel=fn.selection(layout,name)
   raw=fn.predict(self.trees[name],z['X'][:,128:],z,sel,ids)
   scores[name]=np.where(ids>=0,raw,0.).astype('f')
  duplicate=rt.training_repeats(strings,x,db['guard'])if guard else None
  return SimpleNamespace(priors=scores,bank=bank,descriptors=z['descriptors'],context=z['context'],
      nominees=z['ids'][:,:128],repeated=duplicate)
 def scored(self,ids,native,priors):
  n=len(ids)
  fn.validate(ids,self.eligible,pad=True)
  finite(native,(n,72,len(self.native)),'legacy feature bank')
  require(tuple(priors)==TASKS,'pretraining order')
  native=np.asarray(native,'f2')
  extra,keys=numeric.construct(native,ids,self.native,dict(value=priors))
  require(keys==self.extra,'pretraining columns')
  heads={};q,j=np.where(ids>=0)
  for arm in ARMS:
   m=native[q,j].astype('f')
   if arm=='distilled':m=np.column_stack((m,extra[q,j].astype('f')))
   heads[arm]={}
   for task,forest in self.heads[arm].items():
    raw=np.zeros((n,72),'f')
    raw[q,j]=forest.predict(m,raw_score=True,num_threads=self.threads)
    require(np.isfinite(raw).all(),'calendar scores')
    heads[arm][task]=raw
  signal=confidence(ids,heads['distilled'],heads['native'])
  return heads,signal
 def slate(self,strings,packed,slate):
  historical=self.historical(strings,packed,slate.ids)
  native=np.stack([slate.field(name)for name in self.native],axis=-1)
  heads,signal=self.scored(slate.ids,native,historical.priors)
  return SimpleNamespace(agreement=signal,heads=heads,priors=historical.priors,
       identity_match=historical.repeated,historical_leader=historical.nominees[:,0])

