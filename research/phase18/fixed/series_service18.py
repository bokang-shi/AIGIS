"""Optional chronological molecular evidence in Independent Prediction.

The service requires the signed historical support directory and a compiled
series_neighbors.cpp. It never uses precomputed evaluation orders or panel
labels. For an exact or neutral connectivity or radius-two match, the caller's
existing order is retained. Every unsupported identity keeps its original rank.
"""
from pathlib import Path
import ctypes as ct
import hashlib,json
import numpy as np
from scipy.sparse import csr_matrix,isspmatrix_csr
from scipy.special import log_expit
from rdkit import Chem,rdBase
from rdkit.Chem.MolStandardize.rdMolStandardize import Uncharger
import torch
import lightgbm as lgb
if __package__:
 from . import series_functions18 as fn,series_reception18 as gate
else:
 import series_functions18 as fn,series_reception18 as gate

HERE=Path(__file__).resolve().parent
N=237348
SHAPE=20429
CHANNELS=('stereo','features','core')
DEPTH=(72,72,48)
TREE=('active','observed','conditional')
ROLE='screened_temporal_2023'
def sha(path):
 with open(path,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def require(ok,reason):
 if not ok:raise ValueError('Temporal panel validation failed for '+reason)
def repository(path):
 # The index records order exactly, including insertion order of nested maps.
 # No unpickling is used to store sparse arrays.
 with np.load(path,allow_pickle=False)as f:
  def pull(entry):
   kind,args=entry
   if kind=='item':return f[args]
   if kind=='scalar':return args
   if kind=='csr':
    h,keys=args
    out=csr_matrix(tuple(f[v]for v in keys),shape=tuple(h),copy=False)
    return out
   if kind=='dict':return {k:pull(t)for k,t in args}
   if kind in ('list','tuple'):
    views=[pull(y)for y in args]
    return tuple(views)if kind=='tuple'else views
   raise ValueError('Unknown panel support field')
  return pull(json.loads(str(f['_index'])))
def positions(x):
 y=np.ascontiguousarray(x.indptr,'i4')
 ix=np.ascontiguousarray(x.indices,'i4')
 v=np.ascontiguousarray(x.data,'f')
 if x.nnz>=2**31 or y[0]!=0 or y[-1]!=len(ix)or len(ix)!=len(v):raise ValueError('Sparse position error')
 if not x.has_canonical_format or not np.all(v>0.):raise ValueError('Unsorted molecular features')
 return y,ix,v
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

def observe(x,name,j,ref):
 if name=='core':
  length=x['sizes'];terms=x['cores'];values=np.ones(len(terms),'u1')
 else:
  length=x['counts'][:,j].astype('i4');terms=x[name+'_term'];values=x[name+'_freq']
 vocab=ref['vocab']
 loc=np.searchsorted(vocab,terms).clip(max=len(vocab)-1)
 retained=vocab[loc]==terms
 rows=np.repeat(np.arange(len(length)),length)[retained]
 m=csr_matrix((values[retained],(rows,loc[retained])),shape=(len(length),len(vocab)))
 m.sort_indices()
 require(m.nnz==len(rows),'duplicate query features')
 return m,length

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

def standard_smiles(smiles):
 out=[]
 for s in smiles:
  m=Chem.MolFromSmiles(s)
  if m is None or not m.GetNumAtoms():raise ValueError('Unrecognized molecular input')
  m=max(Chem.GetMolFrags(m,asMols=True),key=lambda f:f.GetNumHeavyAtoms())
  out.append(Chem.MolToSmiles(m,isomericSmiles=True))
 return out
def contained(values,keys):
 i=np.searchsorted(keys,values).clip(max=len(keys)-1)
 return keys[i]==values
def training_repeats(lines,x,guard):
 conn=[];neutral=[];fingerprints=[]
 conv=Uncharger()
 for s,row in zip(lines,x):
  m=Chem.MolFromSmiles(s)
  keys=[Chem.MolToInchiKey(m),Chem.MolToInchiKey(conv.uncharge(m))]
  if not all(len(k)==27 for k in keys):raise ValueError('Molecular identity unavailable')
  conn.append(keys[0][:14]);neutral.append(keys[1][:14])
  fingerprints.append(hashlib.sha256(row[0]).hexdigest())
 return np.column_stack((contained(np.asarray(conn,'S14'),guard['key']),
   contained(np.asarray(neutral,'S14'),guard['key']),contained(np.asarray(fingerprints,'S64'),guard['fingerprint'])))
def members(directory,receipt):
 require(sha(directory/'service.json')==receipt,'manifest')
 r=json.loads((directory/'service.json').read_text('utf8'))
 require(r['role']==ROLE and r['engine']==rdBase.rdkitVersion and r['training']==N,'pretraining status')
 for path,digest in r['files'].items():
  require(Path(path).name==path and sha(directory/path)==digest,'sealed '+path)
 require(sha(Path(fn.__file__))==r['numerics'],'representation code')
 require(sha(Path(gate.__file__))==r['policy'],'ranks')
 return r
class TemporalPanel:
 """Use the same frozen features already consumed by ConditionedPredictor."""
 def __init__(self,path,*,receipt,native,native_digest,threads=1):
  root=Path(path);card=members(root,receipt)
  self.search=Native(native,native_digest,threads)
  self.meta=dict(signature=receipt,source=sha(Path(__file__)),native=native_digest,axis=card['axis'],
     role=ROLE,training=N,studies=card['studies'],cutoff=2023,permitted_common=1353)
  self.data=repository(root/'history.npz')
  self.db=self.data['db'];self.graphs=self.data['graphs']
  self.axes=self.data['axis'];self.known=self.data['known'];self.compatible=self.data['compatible']
  require(self.axes.shape==(2637,)and self.known.shape==(SHAPE,)and self.known.sum()==1593,'protected axis')
  require(self.compatible.sum()==1353 and not (self.compatible&~self.known).any(),'compatible seats')
  self.terms={}
  for name in CHANNELS:
   part=repository(root/(name+'.npz'))
   part['positions']=positions(part['inverse'])
   self.terms[name]=part
  self.layout=card['layout']
  self.sel=fn.selection(self.layout,'active')
  self.indices={self.layout['features'][i]:j for j,i in enumerate(self.sel[0])}
  self.trees={k:lgb.Booster(model_file=str(root/('prior_'+k+'.txt')))for k in TREE}
  record=torch.load(root/'panel.pt',map_location='cpu',weights_only=True)
  self.stats=record['stats']
  self.net=fn.PanelNet(proteins=record['model']['proteins'],**record['config'])
  self.net.load_state_dict(record['model'],strict=True);self.net.eval()
  require(record['proof']==card['panel_key']and record['epoch']==card['epochs'],'training completion')
 def construct(self,x,lines):
  encoded=fn.encode(lines,x[:,0],np.ones(len(lines),bool))
  count=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(1).astype('u1')
  pop=count[x].sum(2).astype('u2')
  z=self.data
  bank={};profiles={}
  bank['binary_id'],bank['binary_sim']=self.search.binary(x,z['fp'],pop,z['population'])
  for j,name in enumerate(CHANNELS):
   f=self.terms[name]
   q,profile=views(encoded,f,j,name)
   if profile is not None:profiles[name]=profile
   bank[name+'_id'],bank[name+'_sim']=self.search.sparse(q,f,DEPTH[j])
  values,layout=fn.role_block(self.db,self.graphs,profiles,bank,np.arange(len(x)),N)
  require(layout==self.layout,'feature layout')
  values['descriptors']=np.column_stack((encoded['descriptor'],pop)).astype('f2')
  return values,bank
 def heads(self,values,g):
  ids=values['ids'];x=values['X']
  trials={k:fn.predict(model,x,values,self.sel,ids)for k,model in self.trees.items()}
  q=fn.context(values,self.sel,g)
  with torch.inference_mode():
   raw,_=fn.infer(self.net,self.stats,self.indices,x,ids,q,self.sel,torch.device('cpu'))
  raw=raw.astype('f')
  marginal=log_expit(trials['active'])
  measured=log_expit(trials['observed'])+log_expit(trials['conditional'])
  prior=.62*marginal+.38*measured
  priority=.6*prior+.4*raw[:,:,4]
  response=.6*trials['conditional']+.4*raw[:,:,2]
  rank=np.argsort(-priority,axis=1,kind='stable')[:,:10]
  legacy=fn.take(ids,rank)
  return dict(legacy=legacy,rank=rank,priority=priority,prior=prior,response=response,neural=raw,**trials)
 def predict(self,packed,graph,text,*,smiles):
  rows=[smiles]if isinstance(smiles,str)else list(smiles)
  x=np.ascontiguousarray(packed);g=np.asarray(graph);l=np.asarray(text)
  n=len(rows)
  require(n>0 and n<=256 and x.shape==(n,5,256)and x.dtype==np.uint8,'query view dimensions')
  require(g.shape==(n,2048)and l.shape==(n,768)and np.isfinite(g).all()and np.isfinite(l).all(),'encoder states')
  lines=standard_smiles(rows)
  repeated=training_repeats(lines,x,self.data['guard'])
  values,bank=self.construct(x,lines)
  summary=self.heads(values,fn.sketch(g,l).astype('f2'))
  legacy=summary['legacy']
  aligned=gate.compact(legacy,self.axes,self.compatible)
  return dict(safe=~repeated.any(1),matches=repeated,legacy=legacy,supplement=aligned,
       priority=fn.take(summary['priority'],summary['rank']),response=fn.take(summary['response'],summary['rank']),
       candidate_ids=values['ids'],candidate_scores=summary['priority'],candidate_conditional=summary['response'],
       historical_ligand=bank['binary_id'][:,0,0],confidence=bank['binary_sim'][:,0,0])
 def predict_smiles(self,smiles,encode):
  return self.predict(*encode(smiles),smiles=smiles)
 def replace(self,full,strict,forecast):
  """Fuse with the matching strict body while preserving all protected ranks."""
  full=np.asarray(full);strict=np.asarray(strict)
  require(full.shape==strict.shape==forecast['legacy'].shape,'order dimensions')
  gate.valid(full,np.ones_like(self.known));gate.valid(strict,self.known)
  out=full.copy()
  for i in range(0,len(full),512):
   sl=slice(i,min(i+512,len(full)))
   z=full[sl];front=np.where(self.known[z],z,-1)
   merged=gate.candidates(strict[sl],front);ok=merged>=0
   rest=merged[ok&(ok.cumsum(1)<=10)].reshape(-1,10)
   body=gate.apply(rest,forecast['legacy'][sl],self.axes,self.known,self.compatible)['protected']
   change=gate.exchange(z,body,self.known)
   use=forecast['safe'][sl]
   out[sl]=np.where(use[:,None],change,z)
  gate.valid(out,np.ones_like(self.known))
  require(np.array_equal(out[~self.compatible[full]],full[~self.compatible[full]]),'protected identity')
  return out

