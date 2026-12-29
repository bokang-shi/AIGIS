"""Original-catalogue study and protein score correction.

This read-only experiment is limited to the registered 72-position
order, original C/P23 chemistry and matching excluded fold. It never
consults stored evaluation predictions or labels. A caller supplies the
trusted manifest digest separately from the score package.
"""
from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace
import json,hashlib,ctypes as ct
import numpy as np
import lightgbm as lgb
import observed_topology18 as topology
from recognition18 import require,finite
ROOT=Path(__file__).resolve().parent
ARMS=('point','point_graph')
SIGNATURE='original_grouped_cp'
SIZE=2637
ONLINE=('observation_service18.py','observed_topology18.py','recognition18.py','bench.py','series_paths18.py','observed_ap18.cpp')
def sha(path):
 with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def sources():return {s:sha(ROOT/s)for s in ONLINE}
def checked(path,expected):
 check=Path(path)
 require(len(expected)==64 and sha(check)==expected,'unexpected package identity '+check.name)
 return check
def open_model(folder,expected):
 material=json.loads(checked(Path(folder)/'service.json',expected).read_text('utf8'))
 require(material['code']==sources()and material['role']==SIGNATURE,'unsupported response package')
 require(material['rotations']==4 and material['models']==8 and material['queries']==0,'incomplete conditional package')
 require(set(material['files'])=={'historical.npz','moments.so',*[f'pair_{k}.npz'for k in range(4)]},'members')
 return material
def prior(counts):
 z=np.asarray(counts)
 require(z.dtype.kind in 'iu'and z.ndim==2 and z.shape[1]==3,'count dimensions')
 a,w,n=z.T
 require(a.min()>=0 and w.min()>=0 and n.min()>0 and (a+w).max()<=12,'count support')
 require(len(np.unique(z[:,:2],axis=0))==len(z)and a.max()>0,'unique count prior')
 shape=(int(a.max())+1,int(w.max())+1)
 prob=np.zeros(shape,'d');ap=np.zeros_like(prob)
 prob[a,w]=n/n.sum()
 live=a>0;ap[a[live],w[live]]=n[live]/n[live].sum()/a[live]
 require(abs(prob.sum()-1.)<1.e-10 and abs(np.sum(ap*np.arange(shape[0])[:,None])-1.)<1.e-10,'prior normalization')
 return prob,ap
class Posterior:
 """Assignment moments with a one-element auxiliary shortlist.

 Leading conditional marginals are computed before the subset recurrence
 in the registered kernel. Only the first three output columns are used.
 """
 def __init__(self,binary,pin,counts,threads):
  require(1<=threads<=96,'inference workers')
  self.threads=int(threads);self.prob,self.ap=prior(counts)
  self.required=max(10,int(np.sum(np.asarray(counts)[:,:2],axis=1).max()))
  obj=ct.CDLL(str(checked(binary,pin).resolve()))
  api=obj.joint_moments;api.argtypes=[ct.c_int]*7+[ct.c_void_p]*9;api.restype=ct.c_int
  self._library=obj;self._run=api
 def __call__(self,raw,ids):
  n=len(ids)
  require(ids.shape==(n,72)and n>=1,'invalid query batch')
  finite(raw,(n,72,2),'response scores')
  valid=ids>=0;count=valid.sum(1);require(count.min()>=self.required,'insufficient candidates')
  i,j=np.where(valid)
  offset=np.r_[0,np.cumsum(count)].astype('i4')
  prob,ap=self.prob,self.ap
  x=np.ascontiguousarray(raw[i,j],dtype='d')
  p=np.empty((len(x),3),'d');slots=np.empty(n,'i4');moment=np.empty(n,'d');order=np.empty(n,'i4')
  summary=np.empty((n,2),'d')
  args=(offset,prob,ap,x,p,slots,moment,order,summary)
  require(all(v.flags.c_contiguous for v in args),'buffer shape')
  status=self._run(n,self.threads,1,1,prob.shape[0]-1,prob.shape[1]-1,0,*(v.ctypes.data for v in args))
  if status:raise ArithmeticError('response normalization error '+str(status))
  finite(p,(len(x),3),'posterior')
  result=np.zeros((*ids.shape,3),'d');result[i,j]=p
  require((p>=0).all()and (p[:,:2].sum(1)<1.+1.e-9).all(),'posterior support')
  require(np.all(np.abs(result[:,:,2].sum(1)-1.)<=1.e-9),'unexpected inverse count law')
  return result
def correction(ids,current,prior0):
 def gap(m):
  val=np.log(m.clip(min=1.e-9))
  score=np.where(ids>=0,val,-1.e4)
  return np.where(ids>=0,score-np.partition(score,-10,axis=1)[:,-10:-9],0.)
 def roles(x):
  a,w,h=np.moveaxis(x,-1,0)
  return [gap(m)for m in (a,w,h,a+w)]
 xa,xw,xh,xr=roles(current)
 ba,bw,bh,br=roles(prior0)
 change=.62*(xh-bh)+.38*(xa-ba)
 reports=xr-br
 same=(change*reports)>0.
 shift=np.where(same,np.sign(change)*np.minimum(np.abs(change),np.abs(reports)),0.)
 weight=np.sqrt(np.maximum(current[:,:,0]+current[:,:,1],0.).clip(max=1.))
 activity=weight*((xa-ba)-(xw-bw)).clip(-3.,3.)
 delta=np.where(shift*activity>=0.,shift+.35*activity,0.)
 return np.where(ids>=0,delta.clip(-2.8,2.8),0.).astype('f')
class Response:
 def __init__(self,folder,*,receipt,fold,threads=4):
  root=Path(folder);card=open_model(root,receipt)
  require(fold in range(4),'unsupported held fold')
  self.fold=fold;self.threads=threads
  self.identity=receipt
  def member(name):return checked(root/name,card['files'][name])
  with np.load(member('historical.npz'),allow_pickle=False)as f:
   self.eligible=f['eligible'];self.support=f['support']
   self.relationships={k:f[k]for k in topology.ALL_REL}
  require(self.eligible.shape==(SIZE,)and self.eligible.sum()==2117,'catalogue')
  finite(self.support,(SIZE,3),'historical support')
  for matrix in self.relationships.values():finite(matrix,(SIZE,SIZE),'target relations')
  self.models={};self.intercepts={};self.width={}
  with np.load(member(f'pair_{fold}.npz'),allow_pickle=False)as z:
   self.native=z['fields'].tolist()
   require(len(self.native)==len(set(self.native))==204,'native feature order')
   self.infer=Posterior(root/'moments.so',card['files']['moments.so'],z['counts'],threads)
   for arm in ARMS:
    full=arm=='point_graph'
    names=['native/'+k for k in self.native]+topology.names(topology.ALL_REL if full else ())
    require(names==z[arm+'_columns'].tolist(),'context feature order')
    model=lgb.Booster(model_str=z[arm].tobytes().decode('utf8'))
    require(model.num_feature()==len(names)and model.current_iteration()==132 and model.num_model_per_iteration()==2,'tree contract')
    self.models[arm]=model;self.intercepts[arm]=z[arm+'_intercept'];self.width[arm]=len(names)
    finite(self.intercepts[arm],(2,),'base rates')
 def scored(self,ids,features):
  x=np.asarray(features,'f2')
  require(ids.dtype.kind in 'iu'and ids.shape==(len(ids),72)and 1<=len(ids)<=512,'native slots')
  finite(x,(*ids.shape,204),'original features')
  m=np.sort(ids,1)
  require(m.min()>=-1 and m.max()<SIZE and self.eligible[ids[ids>=0]].all(),'receptor identity')
  require(not ((m[:,1:]>=0)&(m[:,1:]==m[:,:-1])).any(),'repeated nominee')
  order=x[:,:,self.native.index('order')];prior0=x[:,:,self.native.index('mol_log')]
  adj=topology.gather(ids,order,prior0,self.support,self.relationships,topology.ALL_REL).astype('f2')
  q,j=np.where(ids>=0)
  matrix=np.column_stack((x[q,j],adj[q,j])).astype('f')
  logits={};marginal={}
  for arm in ARMS:
   item=np.ascontiguousarray(matrix[:,:self.width[arm]])
   raw=self.models[arm].predict(item,raw_score=True,num_threads=self.threads)
   raw+=self.intercepts[arm]
   result=np.zeros((*ids.shape,2),'f');result[q,j]=raw
   logits[arm]=result
   marginal[arm]=self.infer(result,ids)
  value=correction(ids,marginal['point_graph'],marginal['point'])
  return SimpleNamespace(signal=value,logits=logits,marginals=marginal)
 def slate(self,slate):
  data=np.stack([slate.field(k)for k in self.native],axis=-1)
  return self.scored(slate.ids,data)
