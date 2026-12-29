"""Read-only Independent Prediction on a dated through-2024 evidence bank."""
import json,hashlib,os,sys
from pathlib import Path
import numpy as np
import kernel18,decision18,shield18
AXIS=20429
MODEL='absence'
def require(test,why):
 if not test:raise ValueError(why)
def checksum(f):
 with f.open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def fingerprints(z,k):
 a=np.ascontiguousarray(z[:,k]);return a.any(1),a.view('V256').ravel()
def collision(packed,keys,neutral,screen):
 raw=np.isin(keys,screen['aliases'])|np.isin(neutral,screen['aliases'])
 channels=[]
 for k in range(5):
  ok,x=fingerprints(packed,k);valid,y=fingerprints(screen['packed'],k)
  channels.append(ok&np.isin(x,y[valid]))
 return np.column_stack([raw,*channels])
class Updated:
 def __init__(self,root,expected,backend='cpu'):
  import lightgbm as lgb
  require(__debug__,'Validated Python required')
  root=Path(root).resolve();index=root/'pack.json'
  require(checksum(index)==expected,'Release mismatch')
  info=json.loads(index.read_text('utf8'))
  require(info['stage']=='through_2024' and info['axis']==AXIS,'Intended cohort')
  for k,v in info['files'].items():
   f=(root/k).resolve()
   require(f.is_relative_to(root)and checksum(f)==v,'File mismatch '+k)
  for mod in [kernel18,decision18,shield18]:
   require(checksum(Path(mod.__file__))==info['modules'][mod.__name__],'Stale module')
  with np.load(root/'memory.npz',allow_pickle=False)as f:
   self.db=dict(f)
  self.backend=backend;self.release=expected
  self.known=self.db['known'];self.seen=np.zeros(AXIS,bool)
  self.seen[self.db['targets']]=True
  require(self.seen.sum()==214 and self.known.sum()==1593,'Invalid evidence registry')
  self.screen={'packed':self.db.pop('all_packed'),'aliases':self.db.pop('aliases')}
  # The recent retrieval table requires only registration. No measured sign or study ID is loaded.
  require(set(self.db)=={'packed','targets','reference','known'},'Unexpected inputs')
  self.db.update(assignment=np.zeros(len(self.db['packed']),'i2'),study=np.zeros(len(self.db['reference']),'i4'),
     labels=np.zeros(len(self.db['reference']),'i1'))
  self.trees={k:[lgb.Booster(model_file=str(root/'models'/f'{MODEL}_{k}_{seed}.txt'))
                  for seed in decision18.SEEDS]for k in decision18.HEADS}
  for model in sum(self.trees.values(),[]):
   require(model.feature_name()==info['features'],'Unexpected model schema')
 def apply(self,view,packed):
  n=len(packed);require(n>0 and view.shape==(n,5,10)and packed.shape==(n,5,256)and packed.dtype==np.uint8,'Input shapes')
  require(view.dtype.kind in 'iu'and (view>=0).all()and (view<AXIS).all(),'Candidate outside axis')
  require(np.all(np.diff(np.sort(view,axis=2),axis=2)>0),'Duplicate candidate')
  require(self.known[view[:,1]].all()and not self.known[view[:,2]].any(),'Wrong view order')
  prior=view[:,0]
  retrieved,_=kernel18.apply(self.db,packed,prior,-1,size=180,backend=self.backend,modes=('real',))
  t,x=retrieved['real']
  x=np.round(x*2048.)/2048.
  updated,s=decision18.predict(t,x,view,self.known,MODEL,self.trees)
  v=updated['main'];restore=~self.known[prior[:,0]]&~self.seen[v[:,0]]
  result=np.where(restore[:,None],shield18.weave(prior[:,0],v),v)
  return result,v,t,x,s
 def predict(self,view,packed,keys,neutral):
  n=len(view)
  require(np.asarray(keys).shape==np.asarray(neutral).shape==(n,),'Query identifiers')
  flags=collision(packed,keys,neutral,self.screen)
  use=np.where(~flags.any(1))[0]
  order=view[:,0].copy();unprotected=order.copy();nominees={}
  if len(use):
   y,u,ids,x,s=self.apply(view[use],packed[use])
   order[use]=y;unprotected[use]=u
   for j,i in enumerate(use):
    nominees[int(i)]=[dict(index=int(t),similarity=float(x[j,k,0]),record=float(s['record'][j,k]),
       conditional=float(s['response'][j,k]),retrieval=float(s['retrieval'][j,k]))for k,t in enumerate(ids[j])]
  return order,unprotected,flags,nominees
