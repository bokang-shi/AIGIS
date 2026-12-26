"""Predict a short order of unsupported targets from six frozen rankings.

All training weights are historical. A later reference-only caller supplies the
earlier evidence bank and its representatives, never the future row roster.
"""
from pathlib import Path
import json,hashlib
import numpy as np
import joint_novel_evidence18 as ne
HEADS=('primary','independent','equal_target','positive','recognition','without_frequency')
METHODS=('original','combined','distinct','overlap','learned','retained','transport','sensitive','counter','frequency_free')
def digest(p):
 with Path(p).open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def arrange(orders,score):
 if not np.isfinite(score).all():raise ValueError('Nonfinite unsupported prediction')
 ids=np.argsort(-score,axis=1,kind='stable')[:,:12]
 selected=np.take_along_axis(orders,ids,axis=1).astype('i4')
 s=np.take_along_axis(score,ids,axis=1)
 gates=np.stack((s[:,0],s[:,0]-s[:,1],s[:,0]-s[:,3],s[:,0]-s[:,9]),axis=1).astype('f')
 return selected,gates
class Novel:
 def __init__(self,folder,digest_training,threads=2):
  import lightgbm as lgb
  folder=Path(folder)
  if digest(folder/'training.json')!=digest_training:raise ValueError('Unexpected first-study training manifest')
  rules=json.loads((folder/'training.json').read_text(encoding='utf8'))
  self.nthreads=threads;self.head={}
  if threads<1 or threads>8:raise ValueError('Expected 1 to 8 CPU threads')
  if set(rules['models'])!=set(HEADS):raise ValueError('Missing first-study model')
  for key,ref in rules['models'].items():
   p=folder/(key+'.txt')
   if digest(p)!=ref['digest']:raise ValueError('Invalid historical first-study model')
   tree=lgb.Booster(model_file=str(p),params=dict(num_threads=threads))
   if tree.feature_name()!=ref['columns']:raise ValueError('Incompatible first-study schema')
   self.head[key]=tree
 def qualities(self,views,fields,modes):
  out={}
  for key in modes:
   tree=self.head[key];columns=tree.feature_name()
   if list(views)==columns:x=fields
   else:x=fields[:,:,[views.index(v)for v in columns]]
   z=np.ascontiguousarray(x).reshape(-1,len(columns))
   yy=tree.predict(z,num_threads=self.nthreads,raw_score=True)
   out[key]=yy.reshape(fields.shape[:2]).astype('f')
  return out
 def rate(self,top,cols,x,heuristic):
  raw=self.qualities(cols,x,HEADS)
  sign=-np.logaddexp(0.,-raw['positive'])
  # The measured sign head sees only matched active/weak pairs. The
  # recognition head estimates historical observation, not pharmacology.
  assessed=raw['recognition']+sign
  integrated=.38*raw['primary']+.24*raw['equal_target']+.24*assessed+.14*raw['without_frequency']
  weighted=.60*integrated+.24*raw['equal_target']+.16*raw['independent']
  return dict(**heuristic,learned=raw['primary'],retained=raw['equal_target'],transport=weighted,
           sensitive=integrated+.64*sign,counter=integrated+.84*heuristic['distinct'],
           frequency_free=raw['without_frequency'])
 def solo(self,queries,batch=64):
  # A separate ablation with a uniform background and no unlabelled peers.
  rows=ne.checked(queries);fixed=tuple(np.zeros((len(ne.CHANNEL),ne.AXIS_SIZE),'f')for _ in range(4))
  support=[];quality=[]
  for j in range(0,len(rows),batch):
   q=rows[j:j+batch];no=np.full((len(q),12),-1,'i4')
   top,cols,x,_=ne.surface(q,q[:1],no,np.zeros(no.shape,'f'),fixed)
   raw=self.qualities(cols,x,('independent',))['independent']
   y,g=arrange(top,raw);support.append(y);quality.append(g)
  return np.concatenate(support),np.concatenate(quality)
 def predict(self,queries,reference,peers,similarity,representatives,batch=64,progress=None):
  scores={};signals={}
  for j,result in ne.batches(queries,reference,peers,similarity,representatives,batch=batch):
   top,cols,x,heuristic=result
   for k,r in self.rate(top,cols,x,heuristic).items():
    y,g=arrange(top,r)
    scores.setdefault(k,[]).append(y);signals.setdefault(k,[]).append(g)
   if progress is not None:progress(j,len(queries))
  return {k:np.concatenate(z)for k,z in scores.items()},{k:np.concatenate(z)for k,z in signals.items()}
