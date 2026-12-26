"""Opt-in Independent Prediction head for the frozen Phase XVIII service.

This layer receives one set of nominees per molecule from Calibration.infer.
No measured outcomes, benchmark rosters, neighbours from other molecules,
split metadata or cached pairs are needed. The classes never train or write.
"""
from pathlib import Path
import hashlib
import numpy as np
import scipy.sparse as sp
import set_data18 as sm
import pair_data18 as pd
import rank_data18 as rd
import rank_rule18 as rr
import rank_role18 as role
import set_mix18 as mix
import known18

N=20429
RECEIPT='edb862e06b0c727e3dfb28d1f157c3793dce3607543bd5eaa7877ec37b3f8634'
ROLE='376eb234b7e6f430f7df4d5ea4334e7b4418f5b6bbfaa815613d868a9d730b0b'
KNOWN='e385007a96639427c4f0b1bad95f5c2f8618110d9e79864c9815ed7d0508738a'
HEADS=('reported','sign','retrieval','rank','within')
ROUTED=('priority','preserve','confidence','selective','agreement','anchor','broader','reserve3','reserve5')
RAW=('coupled','consistent','response','sharp','broad')
POLICIES=tuple('rank_'+name for name in ROUTED+RAW)

def require(condition,what):
 if not condition:raise ValueError(what)

def verified(path,expected):
 require(sm.sha(path)==expected,'Digest mismatch for '+str(path))
 return path

class ProteinPairs:
 """Project the incoming 12 by 12 cross-role pairs from the reviewed registry."""
 def __init__(self,registry):
  registry=Path(registry)
  manifest=sm.load(verified(sm.HERE/'pair_projection.json',pd.PROJECTION))
  require(manifest['registry']==sm.AXIS and manifest['projection']==sm.CERT,'Protein axis mismatch')
  sources=manifest['sources']
  def source(name):return verified(registry/name,sources[name])
  idx=sm.read(source('transfer/index.npz'),'acc','axis_sha256','center')
  digest=hashlib.sha256(('\n'.join(idx['acc'][:N])+'\n').encode()).hexdigest()
  require(str(idx['axis_sha256'])==digest==sm.AXIS,'Reviewed accessions out of order')
  self.sparse={}
  for name in ('seq','pfam','family','mf','pathway','physical'):
   z=sp.load_npz(source('transfer/'+name+'.npz')).astype('f',copy=False).tocsr()
   if name=='physical':self.physical=z
   norm=np.sqrt(np.asarray(z.multiply(z).sum(1)).ravel())
   scale=np.divide(1.,norm,out=np.zeros_like(norm),where=norm>0)
   self.sparse['neighbors' if name=='physical' else name]=sp.diags(scale)@z
   del z
  info=sm.read(source('esm_regions.npz'),'domain_mask','axis_sha256','layers')
  require(str(info['axis_sha256'])==sm.AXIS and int(info['layers'][-1])==33,'ESM metadata mismatch')
  self.dense={}
  for name,mask in [('esm',np.ones(N,bool)),('esm_domain',info['domain_mask'])]:
   z=np.load(source(name+'.npy'),allow_pickle=False,mmap_mode='r')[:,-1].astype('f')
   require(z.shape==(N,1280) and mask.shape==(N,)and mask.dtype==bool,'ESM dimensions')
   center=z[mask].mean(0) if name=='esm_domain' else idx['center'][-1]
   z-=center
   z[~mask]=0.
   z/=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1.e-8)
   self.dense[name+'_33']=z
  self.sources=sources

 def project(self,labels):
  code=np.unique(labels[:,:12,None].astype('i4')*N+labels[:,None,12:24].astype('i4'))
  a,b=divmod(code,N)
  d,i=np.unique(a,return_inverse=True)
  u,j=np.unique(b,return_inverse=True)
  i=i.ravel();j=j.ravel()
  values={'physical':np.asarray(self.physical[a,b]).ravel()}
  for key,m in self.sparse.items():
   values[key]=(m[d]@m[u].T.tocsr()).toarray()[i,j]
  for key,z in self.dense.items():
   # Pairwise reduction avoids a batch-size-dependent BLAS reduction path.
   w=np.empty(len(code),'f')
   for h in range(0,len(a),512):
    sl=slice(h,h+512)
    w[sl]=np.einsum('ij,ij->i',z[a[sl]],z[b[sl]],dtype='f8',optimize=False)
   values[key]=w
  v=np.column_stack([values[k]for k in rd.PAIRED]).astype('f2')
  require(np.isfinite(v).all(),'Invalid relation')
  return dict(columns=rd.PAIRED,key=code,relations=v)

class RoleLayer:
 """Frozen five-head model. Reuse one instance across independent queries."""
 def __init__(self,registry,folder,threads=1):
  import lightgbm as lgb
  require(0<int(threads)<=32,'Thread count must be in [1,32]')
  self.threads=int(threads)
  folder=Path(folder)
  ready=sm.load(verified(folder/'ready.json',RECEIPT))
  spec=ready['spec']
  require(spec['lgb']==lgb.__version__=='4.6.0','LightGBM 4.6.0 required')
  require(spec['config']==rd.configuration(6) and spec['manifest']==sm.CERT
           and spec['projection']==pd.PROJECTION,'Invalid slot or projection')
  verified(known18.__file__,KNOWN)
  verified(role.__file__,ROLE)
  for module in (sm,pd,rd,rr,mix):
   path=Path(module.__file__)
   verified(path,spec['scripts'][path.name])
  self.columns=ready['columns']
  self.heads=[]
  files={k+'.txt':ready['files'][k+'.txt']for k in HEADS}
  for k,digest in files.items():
   model=lgb.Booster(model_file=str(verified(folder/k,digest)))
   require(model.feature_name()==self.columns and model.num_feature()==132,'Wrong columns for '+k)
   self.heads.append(model)
  self.pairs=ProteinPairs(registry)
  self.sources=dict(axis=sm.AXIS,fit=RECEIPT,files=files,proteins=self.pairs.sources,
     projection=pd.PROJECTION,role=ROLE,known=KNOWN,service=sm.sha(Path(__file__)))

 def _block(self,labels,xi,names,ids,v,base,c,known):
  seats=dict(columns=names,x=xi,ids=labels)
  feat,cols,candidates,prior=sm.features(seats,ids,v,known)
  active=candidates>=0
  required=np.broadcast_to(sm.ROLES,candidates.shape)
  require(np.array_equal(known[candidates[active]],required[active]),'Unsupported donor role')
  check=np.where(active,candidates,N+np.arange(sm.L)[None,:])
  require(np.all(np.diff(np.sort(check,axis=1),axis=1)>0),'Duplicate nominees')
  x=dict(ids=candidates,x=feat,prior=prior)
  x['extra'],more=rd.receptor_context(x,self.pairs.project(labels))
  cols=[str(k)for k in cols]+['nomination_rank','chemical_order']+more
  x['columns']=[f'x_{j:03d}_{name}'for j,name in enumerate(cols)]
  require(x['columns']==self.columns,'Mismatched service feature names')
  a,b=np.nonzero(active)
  data=rd.project(x,a,b)
  require(np.isfinite(data).all(),'Invalid projected row')
  scores=np.zeros((len(labels),sm.L,len(HEADS)),'f2')
  for j,model in enumerate(self.heads):
   z=model.predict(data,raw_score=True,num_threads=self.threads)
   if j in (0,2):z+=np.log(rd.RATE)
   scores[a,b,j]=z
  require(np.isfinite(scores).all(),'Non-finite model score')
  orders=dict(zip(rr.POLICIES,rr.predict(candidates,prior,scores,base,known)))
  routes=role.routed(orders,base,c,known)
  return {'rank_'+k:v.astype('i4')for src,names0 in ((routes,ROUTED),(orders,RAW))
          for k,v in src.items()if k in names0}

 def predict(self,labels,xi,names,ids,v,base,c,known):
  """Names follow Calibration.infer. base is switch_breadth, known is model.group==2."""
  labels,xi,names,ids,v,base,c,known=map(np.asarray,(labels,xi,names,ids,v,base,c,known))
  require(labels.ndim==2 and labels.shape[1]==24 and len(labels)>0,'Expected 24 nominees')
  n=len(labels)
  require(xi.shape==(n,24,67) and names.shape==(67,) and ids.shape==(n,24)
       and v.shape==(n,24,18) and base.shape==(n,10) and c.shape==(n,2,12,3)
       and known.shape==(N,) and known.dtype==bool,'Input layout mismatch')
  for z in (xi,v,c):require(np.isfinite(z).all(),'Non-finite input')
  require((v[:,:,0]>0).any(1).all(),'Missing ligand history')
  for z in (labels,ids[v[:,:,0]>0],base):
   require(z.dtype.kind in 'ui'and z.min()>=0 and z.max()<N,'Protein index outside registry')
  require((np.diff(np.sort(labels,axis=1),axis=1)>0).all(),'Duplicate nominee')
  require((np.diff(np.sort(base,axis=1),axis=1)>0).all(),'Duplicate prior')
  require(known[labels[:,:12]].all()and not known[labels[:,12:]].any(),'Roles disagree')
  require(((c>=0)&(c<=1)).all(),'Confidence outside [0,1]')
  out={k:np.empty((n,10),'i4')for k in POLICIES}
  for i in range(0,n,192):
   s=slice(i,i+192)
   result=self._block(labels[s],xi[s],names,ids[s],v[s],base[s],c[s],known)
   require(result.keys()==out.keys(),'Missing policies')
   for k,z in result.items():out[k][s]=z
  return out

def extend(layer,options,labels,xi,names,ids,v,c,group):
 """Return a new options dictionary. The service configuration remains untouched."""
 if set(POLICIES).intersection(options):raise ValueError('Role policy already present')
 extra=layer.predict(labels,xi,names,ids,v,options['switch_breadth'],c,np.asarray(group)==2)
 return {**options,**extra}
