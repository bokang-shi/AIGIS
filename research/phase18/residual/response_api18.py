"""Signed historical response on a supplied through-2024 Independent Prediction slate."""
from pathlib import Path
import json,hashlib
import numpy as np
import torch
import sign18,admit18
from renewal import decision18
MODES=('early','full')
ROUTES={'recovery':('early','conditional'),'selective':('early','admit_moderate'),'balanced':('full','admit_moderate')}
def sha(p):
 with open(p,'rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def check(cond,why):
 if not cond:raise ValueError(why)
def project(a,b):
 out=None
 for k,w in enumerate((.36,.18,.18,.14,.14)):
  i=(a[k]@b[k].T).float()
  den=a[k].sum(1,dtype=torch.float32)[:,None]+b[k].sum(1,dtype=torch.float32)[None,:]-i
  v=i/den.clamp_min(1.)
  if out is None:out=w*v
  else:out.add_(v,alpha=w)
 return out
def fingerprint(x):
 return np.ascontiguousarray(x).view('V256').reshape(-1)
class Response:
 def __init__(self,root,expected,donors,refresh,device='cpu'):
  import lightgbm as lgb
  root=Path(root).resolve()
  doc=root/'course.json';check(sha(doc)==expected,'Unknown manifest')
  info=json.loads(doc.read_text(encoding='utf8'))
  check(__debug__ and info['refresh']==refresh.release and info['axis']==20429,'Unexpected parent')
  for name,h in info['files'].items():
   f=(root/name).resolve()
   check(f.is_relative_to(root)and sha(f)==h,'Missing or changed model asset')
  for module in (sign18,decision18,admit18):
   check(sha(Path(module.__file__))==info['modules'][Path(module.__file__).name],'Module identity')
  check(sha(donors)==info['historical'],'Unexpected pre-update chemistry')
  old=np.load(donors,allow_pickle=False,mmap_mode='r')
  with np.load(root/'course.npz',allow_pickle=False)as f:
   self.catalog=dict(f)
  self.backend=device
  self.sources=dict(earlier=old,recent=refresh.db['packed'])
  self.known=refresh.known
  self.models={}
  self.lut=torch.as_tensor(np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1),device=device,
               dtype=torch.float16 if device=='cuda'else torch.float32)
  for mode in MODES:
   self.models[mode]={h:[lgb.Booster(model_file=str(root/'trees'/f'{mode}_{h}_{seed}.txt'))for seed in sign18.SEEDS]for h in sign18.HEADS}
  for k,src in self.sources.items():
   loc=self.catalog[k+'_rows'];offset=self.catalog[k+'_offset']
   check(offset.shape==(20430,)and offset[0]==0 and offset[-1]==len(loc)and (np.diff(offset)>=0).all(),'Unaligned coefficients')
   check(loc.min()>=0 and loc.max()<len(src)and self.catalog[k+'_coef'].shape==(len(loc),3),'Unaligned fingerprints')
  check(np.array_equal(self.known,np.diff(self.catalog['earlier_offset'])>0),'Support mismatch')
 def aliases(self,packed):
  mask=np.zeros(len(packed),bool)
  old=self.sources['earlier'];bank=self.catalog['earlier_all']
  for k in range(5):
   mask|=(packed[:,k].any(1)&np.isin(fingerprint(packed[:,k]),fingerprint(old[bank,k])))
  return mask
 def bits(self,raw):
  a=torch.as_tensor(raw,device=self.backend,dtype=torch.long)
  return self.lut[a].reshape(len(raw),5,2048).transpose(0,1).contiguous()
 @torch.inference_mode()
 def surface(self,packed,t,bank):
  cat=self.catalog;ref=self.sources[bank]
  cols=cat[bank+'_values'];offset=cat[bank+'_offset'];coef=cat[bank+'_coef'];loc=cat[bank+'_rows']
  out=np.zeros((*t.shape,11),'f2')
  tags,count=np.unique(t,return_counts=True);order=np.argsort(t.ravel(),kind='stable')
  starts=np.r_[0,np.cumsum(count)]
  for k,target in enumerate(tags):
   if offset[target+1]<=offset[target]:continue
   q,i=np.unravel_index(order[starts[k]:starts[k+1]],t.shape)
   window=slice(offset[target],offset[target+1])
   features=self.bits(ref[loc[window]])
   weights=torch.as_tensor(coef[window],device=self.backend)
   out[q,i,:4]=cols[target]
   for start in range(0,len(q),640):
    sl=slice(start,start+640);x=project(self.bits(packed[q[sl]]),features)
    v=x.square();a=.5*x+.25*v+.25*v.square()
    out[q[sl],i[sl],4:9]=torch.cat([x.max(1,keepdim=True).values,x.pow(4).sum(1,keepdim=True).log1p(),a@weights],1).cpu().numpy()
   del features
  check(np.isfinite(out).all(),'Nonfinite response')
  return out.astype('f')
 def rerank(self,current,view,t,x,s,packed):
  check(t.shape==(len(current),18)and current.shape==(len(view),10),'Invalid shape')
  check(t.min()>=0 and t.max()<20429 and (np.diff(np.sort(t,1),axis=1)>0).all(),'Nomination error')
  check(np.array_equal(t[:,:10],view[:,0]),'Misaligned history')
  check(packed.dtype==np.uint8 and packed.shape==(len(t),5,256),'Invalid chemistry')
  veto=self.aliases(packed)
  early=self.surface(packed,t,'earlier');recent=self.surface(packed,t,'recent')
  early[veto]=0
  results={};prob={}
  for mode,ensemble in self.models.items():
   pieces={h:[]for h in sign18.HEADS}
   for i in range(0,len(t),2300):
    sl=slice(i,i+2300)
    z,cols=sign18.features(mode,decision18,self.known,view[sl],t[sl],x[sl],early[sl],recent[sl])
    for h,group in ensemble.items():
     check(all(tuple(m.feature_name())==cols for m in group),'Unexpected response fields')
     vals=[m.predict(z.reshape(-1,len(cols)),num_threads=2).reshape(z.shape[:2])for m in group]
     pieces[h].append(np.mean(vals,0).astype('f'))
   data={k:np.vstack(values)for k,values in pieces.items()}
   prob[mode]=data
   check(all(np.isfinite(v).all()for v in data.values()),'Invalid response score')
   orders=admit18.choices(current,self.known,t,veto,s['record'].astype('f'),**data)
   for label,(who,key)in ROUTES.items():
    if mode==who:results[label]=orders[key]
  for name,y in results.items():
   check(np.array_equal(y[veto],current[veto])and np.array_equal(y[~self.known[current]],current[~self.known[current]]),'Protected slots')
  return results,prob,veto
