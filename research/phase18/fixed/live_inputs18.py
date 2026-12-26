"""Fresh fixed-catalogue Stage 4–5 evidence, using historical ligands only.

The package checksum covers historical features. Checks on the packed library
apply to contiguous uint8 array contents, which are independent of NPY headers.
A query that cannot be aligned with its upstream fingerprint fails closed.
"""
from __future__ import annotations
from pathlib import Path
import os,hashlib,json,tarfile
import numpy as np
from scipy.sparse import csr_matrix
from bench import TGT,THREADS,read,sha,take,log
from edit_index import H,features as edit_features
from chemical18 import COUNT,K,EXTRA
import basis18
import features as native
import duels18 as duel
import role18 as roles
from policy18 import CandidateBatch,ROLES
from aigis.phase17.calibration import select
from aigis.phase17 import competition

WEIGHTS_SHA='4628d52bc2c1d141a8379cfaf2eee484b49e1667dc06d347099902827c3f6961'
REFERENCE_SHA='06584b1b534086a3d9f43369b20e862983fa418e1c57bb4973f5f15d5136575d'
PANEL0_SHA='6173ccf28d3ffa74be5d5390b870a445d4a3a029d4f83054a3889612af603d4c'
SEEDS=(53731,110047)
def measured_hash(data):
 digest=hashlib.sha256()
 for i in range(0,len(data),8192):digest.update(memoryview(np.ascontiguousarray(data[i:i+8192])))
 return digest.hexdigest()
def valid_library(path,count,digest):
 data=np.load(path,mmap_mode='r',allow_pickle=False)
 if data.shape!=(count,5,256)or data.dtype!=np.uint8:raise ValueError('packed library schema')
 if measured_hash(data)!=digest:raise ValueError('packed donor identity mismatch')
 return data
def trained_models(folder,fold):
 path=Path(folder)/'retained18_weights.tar.gz'
 if sha(path)!=WEIGHTS_SHA:raise ValueError('weight package hash')
 if fold not in range(4):raise ValueError('a matched development fold is required')
 out={}
 with tarfile.open(path,'r:gz')as archive:
  hashes=json.load(archive.extractfile('SHA256.json'))
  names=archive.getnames()
  if len(names)!=len(set(names)):raise ValueError('duplicate archive path')
  for seed in SEEDS:
   for role,heads in [('base',['joint','response']),('chem',['joint','priority']),('roles',ROLES)]:
    stem=f'models/duel/duel_{fold}_{role}_{seed}_'if role!='roles'else f'models/roles/roles_full_{fold}_{seed}_'
    models={}
    for tag in heads:
     key=stem+tag+'.lgb'
     data=archive.extractfile(key).read()
     if hashlib.sha256(data).hexdigest()!=hashes[key]:raise ValueError('internal weight checksum')
     models[tag]=duel.lgb.Booster(model_str=data.decode('utf8'))
    out[seed,role]=models
 return out
class Library:
 def __init__(self,folder,measured_path,*,broad_path=None,search=False):
  p=Path(folder)/'live18_reference.npz'
  if sha(p)!=REFERENCE_SHA:raise ValueError('historical reference package')
  bundle=read(p)
  if int(bundle['schema'])!=1:raise ValueError('reference schema')
  def sparse(k):
   m=csr_matrix(tuple(bundle[k+'_'+key]for key in ('data','indices','indptr')),shape=tuple(bundle[k+'_shape']))
   if not m.has_sorted_indices:raise ValueError('unordered donor table')
   return m
  self.sign=sparse('sign')
  self.code=np.repeat(np.arange(H,dtype='i8'),np.diff(self.sign.indptr))*TGT+self.sign.indices
  self.label=self.sign.data
  if np.any(np.diff(self.code)<=0):raise ValueError('unordered historical pair index')
  self.occ={k:sparse(k)for k in ['positive','negative','lane0','lane1','lane2','lane3']}
  self.active=self.occ['positive'].sum(0).A1
  self.weak=self.occ['negative'].sum(0).A1
  self.support=bundle['support']
  self.priors={'support':np.log1p(self.support).astype('f'),'weak_support':np.log1p(self.weak).astype('f'),'ref_density':np.log1p(self.active).astype('f')}
  self.chem={key:sparse('direct_'+key)for key in ['a','w','b','dose','raw','recent','tested']}
  self.prior=bundle['prior']
  self.graphs={key:sparse('edge_'+key).toarray().astype('f',copy=False)for key in ['co','signed','struct','function','ratio','anti','bias']}
  self.edges={key:self.graphs[key]for key in ['signed','co','anti','ratio','bias','struct','function']}
  self.descriptor=bundle['descriptor']
  self.scaffold=bundle['scaffold']
  self.sidx=np.argsort(self.scaffold[:,0],kind='stable')
  self.core=self.scaffold[self.sidx,0]
  self.keys=bundle['edit_key']
  self.sub=bundle['edit_side']
  self.size=bundle['edit_size']
  self.ligand=bundle['edit_ligand']
  self.packed=valid_library(measured_path,H,bundle['fingerprints'][0])
  self.fast=None
  if search:
   from aigis.phase15._stack import rapid
   broad=valid_library(broad_path,743295,bundle['fingerprints'][1])
   self.fast=(rapid.pack(self.packed),rapid.pack(broad))
   self.broad=broad
  if self.sign.shape!=(H,TGT)or self.occ['positive'].shape!=(1401655,TGT):raise ValueError('reference axes')
 def search(self,five,device='cuda:0'):
  """Execute the actual GPU five-view lookup and both CPU response searches."""
  from aigis.phase17.neighbours import retrieve
  from aigis.phase15._stack import rapid
  if self.fast is None:raise ValueError('initialise both search banks')
  ids,sim=retrieve(five,self.packed,device=device,width=384)
  choices=[];scores=[]
  for start,archive,ref in zip((0,H),self.fast,(self.packed,self.broad)):
   found,values=rapid.search(archive,five,k=224,nt=THREADS,each=False,dice=True)
   found=found[:,0];values=values[:,0]
   values[(ref[found,0]==five[:,None,0]).all(2)]=-2
   p=np.argsort(-values,axis=1,kind='stable')[:,:128]
   choices.append(take(found,p)+start);scores.append(take(values,p))
  ids0=np.hstack(choices);s=np.hstack(scores).astype('f')
  rank=np.lexsort((ids0,-s),axis=1)[:,:128]
  vote_ids=take(ids0,rank);vote_sim=take(s,rank)
  if (vote_sim<0).any()or (np.diff(np.sort(vote_ids,1),axis=1)==0).any():raise ValueError('invalid response lookup')
  return ids,sim,vote_ids,vote_sim
 def vote(self,ids,sim):
  n,k=ids.shape
  if k!=128 or sim.shape!=ids.shape or np.any(np.diff(sim,axis=1)>0):raise ValueError('response ordering')
  if np.any(ids<0)or np.any(ids>=1401655):raise ValueError('response axis')
  row=np.repeat(np.arange(n),k)
  def kernel(t):
   return csr_matrix((np.exp(t*(sim-sim[:,:1])).ravel(),(row,ids.ravel())),shape=(n,1401655))
  lo,hi=kernel(12),kernel(44)
  mats={'broad':lo@self.occ['positive'],'local':hi@self.occ['positive'],
    'weak':lo@self.occ['negative'],'closeweak':hi@self.occ['negative']}
  for lane in range(4):mats['lane'+str(lane)]=lo@self.occ['lane'+str(lane)]
  return dict(ids=ids,sim=sim,count=self.active,weakcount=self.weak),mats
 def match(self,smiles,packed,ids):
  state,obj=edit_features(smiles,packed[0])
  if state!=0:raise ValueError('SMILES does not reproduce the upstream radius-two view')
  plain,generic,desc,cuts=obj
  desc=np.asarray(desc,'f')
  scaf=np.asarray([plain,generic],'V16')
  matches={}
  for key,(sub,ncore)in cuts.items():
   token=np.void(key);lo,hi=np.searchsorted(self.keys,token),np.searchsorted(self.keys,token,side='right')
   sl=slice(lo,hi)
   if not np.all(self.size[sl]==ncore):raise ValueError('inconsistent mapped core')
   for ligand in self.ligand[sl][self.sub[sl]!=np.void(sub)]:
    matches[int(ligand)]=max(ncore,matches.get(int(ligand),0))
  m=np.asarray(sorted(matches),dtype='i4')
  length=np.asarray([matches[i]for i in m],'f')
  similarity=2*length/(desc[0]+self.descriptor[m,0])
  if plain:
   lo,hi=np.searchsorted(self.core,scaf[0]),np.searchsorted(self.core,scaf[0],side='right')
   near=self.sidx[lo:hi]if hi-lo<=192 else []
  else:near=[]
  candidates=np.r_[m,np.asarray(near,'i4')]
  targets=np.full(K+EXTRA,-1,'i4');targets[:K]=ids
  if len(candidates):
   size=self.descriptor[candidates,0]
   utility=np.where(np.arange(len(candidates))<len(m),1.,0.)+size*0.
   utility[:len(m)]+=similarity
   utility-=.22*np.abs(np.log(desc[0]/size))
   visited=set(map(int,ids));count=K
   for no in np.argsort(-utility,kind='stable'):
    ligand=candidates[no]
    if ligand in visited:continue
    targets[count]=ligand;count+=1;visited.add(ligand)
    if count==len(targets):break
  overlap=np.zeros(len(targets),'f')
  if len(m):
   loc=np.searchsorted(m,targets).clip(max=len(m)-1)
   overlap[:]=np.where(m[loc]==targets,similarity[loc],0.)
  return targets,overlap,desc,scaf
 def analogue(self,smiles,five,ids,sim):
  if ids.shape!=(len(five),384)or sim.shape!=ids.shape or len(smiles)!=len(five):raise ValueError('analogue inputs')
  if np.any(ids<0)or np.any(ids>=H)or not np.isfinite(sim).all()or np.any(np.diff(sim,axis=1)>0):raise ValueError('historical donor order')
  rows=[self.match(s,x,i)for s,x,i in zip(smiles,five,ids)]
  idx,cover,desc,scaffold=[np.stack(v)for v in zip(*rows)]
  ok=idx>=0;ix=idx.clip(0)
  intersection=np.empty((*ix.shape,5),'f');nr=np.empty_like(intersection)
  nq=COUNT[five].sum(-1).astype('f')[:,None,:]
  for j in range(5):
   raw=self.packed[ix,j]
   intersection[:,:,j]=COUNT[raw&five[:,j,None,:]].sum(-1)
   nr[:,:,j]=COUNT[raw].sum(-1)
  tan=intersection/(nq+nr-intersection).clip(1.)
  dice=(2*intersection/(nq+nr).clip(1.)).mean(2)
  np.testing.assert_allclose(dice[:,:K],sim,atol=5.e-6,rtol=0.)
  dice[:,:K]=sim
  grain=np.asarray([8.,2.,1.,52.,4.,1.5,1.5,.27,3.,1.],'f')
  dist=np.mean(np.abs(desc[:,None,:]-self.descriptor[ix])/grain,axis=2)
  values=dict(r2=tan[:,:,0],avg=tan.mean(2),native=dice,spread=tan.std(2),max=tan.max(2),
   tversky=(intersection/(.76*nq+.24*nr).clip(1.)).mean(2),reverse=(intersection/(.24*nq+.76*nr).clip(1.)).mean(2),
   pairs=tan[:,:,3],descriptor=np.exp(-dist))
  out={k:np.where(ok,v,0.).astype('f2')for k,v in values.items()}
  for j,k in enumerate(['plain','generic']):
   raw=scaffold[:,j,None]
   out[k]=ok&(raw!=np.void(b'\0'*16))&(raw==self.scaffold[ix,j])
  return dict(ids=idx,coverage=cover.astype('f2'),**out)


 def features(self,batch,slate,eligible,smiles,neighbours):
  ids,sim,votes,similarity=neighbours
  h={'q':batch.q,'t':batch.t,'article':batch.article,'support':self.support,'source':batch.raw['source']}
  for key in native.HISTORY:h[key]=batch.raw[key]
  off=np.r_[0,np.cumsum(np.bincount(h['q'],minlength=len(smiles)))]
  q=np.arange(len(smiles));v,mat=self.vote(votes,similarity)
  named=np.stack([slate.field(key)for key in native.NATIVE])
  ordered,origin,x,names=native.encode(q,slate.ids,named,h=h,off=off,ok=eligible,graphs=self.graphs,v=v,mat=mat,extra=None)
  meta=dict(ids=ordered,src=origin,names=np.asarray(names),index={n:j for j,n in enumerate(names)})
  extra=self.analogue(smiles,batch.fp,ids,sim)
  block={k:(val.astype('f')if val.dtype.kind=='f'else val)for k,val in extra.items()}
  packed=basis18.fold_panel(self.chem,self.prior,block,0,[ordered],eligible)
  selected=np.asarray([i for i,key in enumerate(packed['names'])if duel.edit_feature(key)])
  aux=np.argsort(-(extra['coverage'].astype('f')+.05*extra['descriptor']),axis=1,kind='stable')[:,:8]
  src=dict(flat=packed['q']*TGT+packed['t'],encoded=packed['x'],candidates=packed['panel'],columns=selected,
   columns_name=[packed['names'][j]for j in selected],edges=self.edges,priors=self.priors,sign=self.sign,code=self.code,label=self.label,
   direct=ids[:,:96].copy(),sim=sim[:,:96].copy(),special=take(extra['ids'],aux),special_weight=take(extra['coverage'],aux).astype('f'))
  return meta,x,src
def model_scores(models,meta,x,src,dose_ids,review_ids):
 q=np.arange(len(x))
 slate=roles.sample(q,meta,x,src,None,None,False)
 parts={}
 for key in ROLES:parts[key]=np.zeros(slate['ids'].shape,'f')
 # Each feature batch is shared by both seeds. This is identical to the
 # retained fold scorer but avoids a duplicate feature pass.
 for lo in range(0,len(q),138):
  d,sl=roles.batch(slate,lo,lo+138)
  design,names=roles.matrix(meta,x,src,d,'full')
  i=slate['i'][sl];j=slate['j'][sl]
  for seed in SEEDS:
   for key,m in models[seed,'roles'].items():
    if names!=m.feature_name():raise ValueError('candidate role schema')
    parts[key][i,j]+=m.predict(design,num_threads=THREADS,raw_score=True).astype('f')/len(SEEDS)
 pred={}
 for scope,order,full,names in [('chem',dose_ids,True,{'priority':'chemical_direction','joint':'chemical_joint'}),
   ('base',dose_ids,True,{'response':'base_response'}),('base',review_ids,False,{'joint':'review_joint'})]:
  panel=duel.slate(q,meta,x,src,scope,order)
  for seed in SEEDS:
   selected={k:models[seed,scope][k]for k in names}
   y=duel.apply(panel,src,selected,full)
   for key,name in names.items():
    if name not in pred:pred[name]=np.zeros_like(y[key])
    pred[name]+=y[key]/len(SEEDS)
 return dict(roles=parts,nominees=slate['ids'],source=slate['kind'],**pred)
def make_batch(models,meta,x,src,dose_ids,review_ids,entry,priority,challenge,effects):
 channels=model_scores(models,meta,x,src,dose_ids,review_ids)
 return CandidateBatch(ids=meta['ids'][:,:72],entry=entry,priority=priority,challenge=challenge,
  dose_ids=dose_ids,review_ids=review_ids,dose=effects,**channels)

