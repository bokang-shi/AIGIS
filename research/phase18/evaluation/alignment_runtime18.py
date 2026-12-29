"""Historical chemistry and protein-kernel inference with no challenge outcomes.

Only the supplied molecule, candidate indices and one verified historical
signature enter the call. All views are evaluated for the same candidates.
"""
from pathlib import Path
import gc,json,hashlib
import numpy as np
import scipy.sparse as sp
from alignment_series18 import project,Series
from alignment_geometry18 import NAMES,CHANNELS,Geometry
from fragment_profile18 import N,AXIS,GUARD,digest,check

PARAMETERS=('reported','active','sign')
FIXED=('function_raw_focus','structure_raw_focus','joint_ridge_active')
EXTRAS=('permuted_model','permuted_function')
SCORES=PARAMETERS+FIXED+EXTRAS
SCALE=np.array([.25,.25,.25,1.,1.,1.,.25,1.],'f')
PRECISION=26.
def read(path,*keys):
 with np.load(path,allow_pickle=False)as d:return {k:d[k]for k in keys or d.files}
def meta(path):return json.loads(Path(path).read_text(encoding='utf8'))
def residue(x):return hashlib.sha256(memoryview(np.ascontiguousarray(x)).cast('B')).hexdigest()

def verified(root,receipt):
 root=Path(root)
 check(len(receipt)==64 and digest(root/'packet.json')==receipt,'Historical model receipt')
 row=meta(root/'packet.json')
 check(row['guard']==GUARD and row['axis']==AXIS and row['name']in ('prot0','family1'),'Unrecognized fit or publication gate')
 check(row['files']['model.json']==row['model'],'Estimator receipt')
 for name in ('model.json','historical.npz',*(k+'.txt'for k in PARAMETERS)):
  check(digest(root/name)==row['files'][name],name)
 model=meta(root/'model.json')
 p=model['inputs']
 check(p['name']==row['name']and p['bank']==row['fit']and p['axis']==AXIS and p['guard']==GUARD,'Model identity')
 check(p['columns']==list(NAMES)and p['labels']==list(PARAMETERS)and row['geometry']==p['relation'],'Compatibility channels')
 for key in PARAMETERS:check(row['files'][key+'.txt']==model['files'][key+'.txt'],'Booster identity')
 return row,model

def geometry(registry,transfer,projection,donors,recipients,require_digest):
 """Build the immutable training-relative kernel without test-dependent means."""
 registry=Path(registry);transfer=Path(transfer)
 check(digest(projection)==require_digest,'Projection receipt')
 book=meta(projection)
 check(book['registry']==AXIS,'Reviewed protein axis')
 def signed(file):
  if file.startswith('transfer/'):p=transfer/file.split('/',1)[1]
  else:p=registry/file
  check(digest(p)==book['sources'][file],file)
  return p
 idx=read(signed('transfer/index.npz'),'acc','axis_sha256','center')
 check(str(idx['axis_sha256'])==AXIS and hashlib.sha256(('\n'.join(idx['acc'][:N])+'\n').encode()).hexdigest()==AXIS,'Accession order')
 d=len(donors);m=len(recipients)
 basis=np.empty((9,d,d),'f2');other=np.empty((9,d,m),'f2')
 def sparse(a,k):
  j=CHANNELS.index(k)
  b=a[donors]
  basis[j]=(b@b.T).toarray()
  for start in range(0,m,768):
   ix=slice(start,start+768)
   other[j,:,ix]=(b@a[recipients[ix]].T).toarray()
 # The physical channel carries a direct edge. The neighbour channel
 # and the remaining sparse matrices are row-normalized similarities.
 for key in ('seq','family','pfam','mf','pathway','physical'):
  a=sp.load_npz(signed('transfer/'+key+'.npz')).astype('f',copy=False).tocsr()
  if key=='physical':
   j=CHANNELS.index('physical')
   basis[j]=a[donors][:,donors].toarray();other[j]=a[donors][:,recipients].toarray()
  h=np.sqrt(np.asarray(a.multiply(a).sum(1)).ravel())
  s=np.divide(1.,h,out=np.zeros_like(h),where=h>0.)
  sparse(sp.diags(s)@a,'neighbors'if key=='physical'else key)
  del a;gc.collect()
 info=read(signed('esm_regions.npz'),'domain_mask','axis_sha256','layers')
 check(str(info['axis_sha256'])==AXIS and int(info['layers'][-1])==33,'ESM layer')
 for key,mask in [('esm',np.ones(N,bool)),('esm_domain',info['domain_mask'])]:
  z=np.load(signed(key+'.npy'),mmap_mode='r',allow_pickle=False)[:,-1].astype('f')
  check(z.shape==(N,1280)and mask.shape==(N,)and mask.dtype==bool,'ESM dimension')
  z-=idx['center'][-1]if key=='esm'else z[mask].mean(0)
  z[~mask]=0.
  z/=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1.e-8)
  b=z[donors]
  j=CHANNELS.index(key+'_33')
  basis[j]=b@b.T
  for start in range(0,m,768):
   ix=slice(start,start+768)
   other[j,:,ix]=b@z[recipients[ix]].T
  del z,b;gc.collect()
 check(np.isfinite(basis).all()and np.isfinite(other).all(),'Incomplete receptor geometry')
 return Geometry(basis,other),residue(basis)

def encode(x):
 a=np.asarray(x,dtype='f')
 check(a.shape[-1]==len(SCORES)and np.isfinite(a).all(),'Missing estimates')
 v=np.rint(PRECISION*np.arcsinh(a/SCALE))
 return v.clip(-127,127).astype('i1')
def decode(x):
 a=np.asarray(x)
 check(a.ndim==3 and a.shape[-1]==len(SCORES)and a.dtype==np.int8,'Packed estimates')
 return SCALE*np.sinh(a.astype('f')/PRECISION)

class Alignment:
 """Scoring for a known bank. A single rank call uses no labels or study IDs."""
 def __init__(self,root,receipt,registry,transfer,projection,threads=1):
  import lightgbm as lgb
  check(1<=threads<=8,'Thread limit')
  root=Path(root)
  self.card,fit=verified(root,receipt)
  check(lgb.__version__==fit['inputs']['library'],'LightGBM version')
  self.threads=threads
  data=read(root/'historical.npz')
  check(str(data['axis'])==AXIS and str(data['guard'])==GUARD and str(data['fit'])==self.card['fit'],'Bank convention')
  check(all(self.card['history']['data'][k]==residue(data[k])for k in self.card['history']['data']),'Changed chemical series')
  self.series=Series(data)
  self.group=data['group']
  mapped=data['mapping'];selected=self.series.donors
  check(self.group.shape==(N,)and np.array_equal(np.flatnonzero(self.group==2),np.sort(mapped)),'Receiver support')
  check(np.array_equal(selected,np.flatnonzero(data['degree']>0)),'Direct evidence')
  self.p=data['permutation']
  check(residue(self.p)==self.card['controls']and np.array_equal(np.sort(self.p),np.arange(len(selected)))
        and not (self.p==np.arange(len(selected))).any(),'Control orientation')
  self.expected=data['exposure'];self.frequency=data['frequency']
  self.models={k:lgb.Booster(model_file=str(root/(k+'.txt')))for k in PARAMETERS}
  for model in self.models.values():check(model.feature_name()==list(NAMES),'Booster features')
  self.recipients=np.flatnonzero(self.group!=2)
  self.index=np.full(N,-1,'i4');self.index[self.recipients]=np.arange(len(self.recipients))
  self.geo,self.signature=geometry(registry,transfer,projection,mapped[selected],self.recipients,self.card['geometry'])
 def estimate(self,fields):
  # The learner saw half-precision representations. Preserve that input grid.
  vals=fields.astype('f2').astype('f')
  return np.column_stack([m.predict(vals,num_threads=self.threads,raw_score=True)for m in self.models.values()]).astype('f')
 def compatibility(self,features,ids):
  n,width=ids.shape
  check(ids.dtype.kind in 'iu'and n==len(features)and n>0 and width>0,'Candidate shape')
  check(ids.min()>=0 and ids.max()<N and not (self.group[ids]==2).any(),'Unsupported candidates')
  check((np.diff(np.sort(ids.astype('i4'),axis=1),axis=1)>0).all(),'Candidate duplicates')
  out=np.empty((n,width,len(SCORES)),'f')
  for start in range(0,n,192):
   sl=slice(start,start+192)
   x=features[sl];q=np.repeat(np.arange(len(x)),width)
   t=self.index[ids[sl].ravel()]
   raw=self.series.score(x)
   z=self.geo.project(raw,q,t)
   fitted=self.estimate(z)
   fixed=z[:,[NAMES.index(k)for k in FIXED]]
   # A global, support-bin-preserving derangement is held fixed for all
   # molecules. This changes the relation to the donors, never their scores.
   y=self.geo.project(tuple(v[:,self.p]for v in raw),q,t)
   null=self.estimate(y)
   control=.54*null[:,0]+.46*null[:,1]+.55*null[:,2]
   scores=np.column_stack([fitted,fixed,control,y[:,NAMES.index(FIXED[0])]])
   out[sl]=scores.reshape(len(x),width,-1)
  check(np.isfinite(out).all(),'Invalid projection')
  return out
 def evaluate(self,five,graph,ids):
  return self.compatibility(project(five,graph),np.asarray(ids))

