"""Reference-only 2023 structural chemistry. Prohibited on held or earlier panels."""
import numpy as np,hashlib
from pathlib import Path
SHA='4338f40de5be957f0278c488948839339607ea4d978edd8e5ad45f96fb5dde75'
COUNT=np.unpackbits(np.arange(256,dtype='u1')[:,None],1).sum(1,dtype='u1')
def keys(smiles):
 from rdkit import Chem
 from rdkit.Chem.MolStandardize.rdMolStandardize import Uncharger
 m=Chem.MolFromSmiles(smiles)
 if m is None or not m.GetNumHeavyAtoms() or len(Chem.GetMolFrags(m))!=1:raise ValueError('Expected a single parent molecule')
 a=Chem.MolToInchiKey(m);b=Chem.MolToInchiKey(Uncharger().uncharge(m))
 if len(a)!=27 or len(b)!=27:raise ValueError('Missing parent identifiers')
 return a[:14],b[:14]
def exact(query,neighbor):
 """Reconstruct the unrounded five-channel leading similarity."""
 x=COUNT[query&neighbor].sum(2,dtype='i4').astype('f')
 y=COUNT[query|neighbor].sum(2,dtype='i4').astype('f')
 t=x/y.clip(1.)
 total=t[:,0].copy()
 for j in range(1,5):total+=t[:,j]
 return total*.20
class Contact:
 def __init__(self,path,axis_sha256,known):
  with Path(path).open('rb') as f:
   if hashlib.file_digest(f,'sha256').hexdigest()!=SHA:raise ValueError('Unrecognised contact reference')
   f.seek(0)
   with np.load(f,allow_pickle=False)as p:v={k:p[k]for k in p.files}
  if str(v['axis_sha256'])!=str(axis_sha256)or not np.array_equal(v['support'],known):raise ValueError('Incorrect contact support or axis')
  self.v=v;self.held=~known[v['donors']];self.sha=SHA
  degree=np.diff(np.r_[v['starts'],len(v['entity'])]).astype('f')
  self.scale=1./(1.+.13*np.log1p(degree))
  self.density=1./(1.+.17*np.log(v['frequency'].astype('f')))
  for a in v.values():a.flags.writeable=False
 def _one(self,query,conn,neutral):
  v=self.v;fp=v['fp']
  common=COUNT[query[None]&fp].sum(2,dtype='i4').astype('f').T
  pop=COUNT[query].sum(1,dtype='i4').astype('f')[:,None]
  ref=v['population']
  sim=common/(pop+ref-common).clip(1.)
  omit=((common[0]==pop[0])&(common[0]==ref[0]))|(v['keys']==conn)|(v['keys']==neutral)
  mix=sim[0]*.36
  for j in range(1,5):mix+=.16*sim[j]
  mix[omit]=0.
  mu,sd,near=v['bg'].T
  z=((mix-mu)/sd.clip(.026)).clip(0.,12.)
  s=((mix-mix.mean())/mix.std().clip(.026)).clip(0.,12.)
  adjusted=(.42*z+.42*s+(mix-.5*near).clip(0.,1.)*4.2)*self.density
  adjusted[omit]=0.
  x=np.maximum.reduceat(adjusted[v['entity']],v['starts'])*self.scale
  order=np.argsort(-x,kind='stable')
  u=order[self.held[order]][:10];r=order[:10]
  return dict(top=v['donors'][r],values=x[r].astype('f2'),unsupported=v['donors'][u],
      extra_values=x[u].astype('f2'),nearest=np.float32(mix.max()),omitted=np.int32(omit.sum()))
 def predict(self,packed,conn,neutral):
  if packed.dtype!=np.uint8 or packed.shape!=(len(conn),5,256)or not len(conn)or len(neutral)!=len(conn):
   raise ValueError('Invalid fingerprint batch or names')
  rows=[self._one(x,k,t)for x,k,t in zip(packed,conn,neutral)]
  return {key:np.stack([r[key]for r in rows])for key in rows[0]}
