"""Streaming, label-free Phase XVII RecipientBlock adapter for reviewed human proteins.

No dependency on assay inputs. Load small sparse and centre files from registry/full/transfer.
Targets are indices in full/axis.npz. Donors are supplied in fitted, legacy t order.
"""
from pathlib import Path
import hashlib,json
import numpy as np
import scipy.sparse as sp
VIEWS=('seq','esm','family','mf','physical','pathway')
def npfile(p):
 with np.load(p,allow_pickle=False)as z:return {k:z[k]for k in z.files}
def validate_ids(x,n,name):
 y=np.asarray(x)
 if y.ndim!=1 or y.dtype.kind not in 'iu' or not len(y) or np.any(y<0) or np.any(y>=n)or len(np.unique(y))!=len(y):
  raise ValueError('Invalid or repeated '+name+' indices')
 return y.astype('i4',copy=False)
def l2(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)
class DonorAdapter:
 """Leave the fitted donor order intact. Do not pass a sorted reconstruction of that order."""
 def __init__(self,full,donor_t,check=True):
  f=Path(full);extra=f/'transfer'
  a=npfile(f/'axis.npz');m=npfile(extra/'index.npz')
  signed=hashlib.sha256(('\n'.join(a['acc'])+'\n').encode('ascii')).hexdigest()
  if signed!=str(a['axis_sha256'])or signed!=str(m['axis_sha256'])or not np.array_equal(a['acc'],m['acc'][:len(a['acc'])]):
   raise ValueError('Recipient order differs from the verified axis')
  if not np.array_equal(m['acc'][m['forward']],a['legacy_acc']):raise ValueError('Legacy crosswalk mismatch')
  if check:
   r=json.loads((f/'transfer.json').read_bytes())
   # Check the exact arrays materialised by the preparation stage.
   keys=list(r['outputs'])+['registry/full/axis.npz','registry/full/esm.npy']
   for k in keys:
    if not k.startswith('registry/full/'):raise ValueError('Unexpected artefact')
    p=f/k.split('/',2)[2]
    if not p.resolve().is_relative_to(f.resolve()):raise ValueError('Unexpected path')
    expected=(r['outputs'] if k in r['outputs']else r['inputs'])[k]['sha256']
    with p.open('rb')as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()
    if actual!=expected:raise ValueError('Incorrect feature hash '+p.name)
  self.index=m;self.a=a;self.count=len(a['acc'])
  self.donors=validate_ids(donor_t,len(a['legacy_acc']),'training donor')
  self.D=m['forward'][self.donors]
  self.ids=m['acc']
  self.raw=np.load(f/'esm.npy',mmap_mode='r',allow_pickle=False)
  if self.raw.shape!=(self.count,3,1280):raise ValueError('Incorrect ESM dimensions')
  self.columns={};self.x={}
  for key in ('seq','family','mf','pathway','physical','pfam'):
   x=sp.load_npz(extra/(key+'.npz')).astype('f').tocsr()
   if x.shape[0]!=len(m['acc']):raise ValueError('Wrong number of proteins')
   if key=='physical':x=x[:,self.D].tocsr()
   else:self.columns[key]=x[self.D].T.tocsc()
   self.x[key]=x
  self.esm=l2(self.encoded(self.D)-m['center'])
  self.has_domain=np.asarray(self.x['pfam'][self.D].sum(0)).ravel()>0
 def encoded(self,I):
  I=np.asarray(I);g=I<self.count
  if g.all():return self.raw[I].astype('f')
  y=np.empty((len(I),3,1280),'f');y[g]=self.raw[I[g]];y[~g]=self.index['extra_esm'][I[~g]-self.count]
  return y
 def _views(self,I,strip_self=False):
  # Internal replay path also accepts tail rows for the eight unreviewed legacy supplements.
  raw=self.encoded(I)
  z=l2(raw-self.index['center'])
  esm=np.mean([z[:,j]@self.esm[:,j].T for j in range(3)],axis=0)
  values={'esm':esm,'physical':self.x['physical'][I].toarray()}
  for key in ('seq','family','mf','pathway'):
   values[key]=(self.x[key][I]@self.columns[key]).toarray()
  pfam=self.x['pfam'][I][:,self.has_domain].getnnz(axis=1)>0
  if strip_self:
   selfmask=I[:,None]==self.D[None,:]
   for v in values.values():v[selfmask]=0.
  if not all(v.shape==(len(I),len(self.D)) and np.isfinite(v).all()for v in values.values()):raise ValueError('Invalid recipient similarities')
  return raw,{k:values[k]for k in VIEWS},pfam
 def blocks(self,reviewed_rows,block_size=256,exclude_sequence_twins=True,sequence_only=False):
  """Emit RecipientBlock objects in caller order. Requires the production AIGIS Python package."""
  from aigis.phase17.protein.external_ranking import RecipientBlock
  if type(block_size)!=int or block_size<=0:raise ValueError('block_size must be a positive integer')
  rows=validate_ids(reviewed_rows,self.count,'reviewed recipient')
  if np.isin(rows,self.D).any():raise ValueError('Donor recurs among recipients')
  if exclude_sequence_twins and np.isin(self.a['seq_group'][rows],self.a['legacy_seq_group'][self.donors]).any():raise ValueError('Sequence-identical donor recurs among recipients')
  for j in range(0,len(rows),block_size):
   raw,links,overlap=self._views(rows[j:j+block_size])
   if sequence_only:yield RecipientBlock.sequence_only(raw[:,2],links['seq'],links['esm'])
   else:yield RecipientBlock(raw[:,2],links,overlap)
 def coverage(self,rows):
  I=validate_ids(rows,self.count,'reviewed recipient')
  return {k:self.x[k][I].getnnz(axis=1)for k in self.x}

