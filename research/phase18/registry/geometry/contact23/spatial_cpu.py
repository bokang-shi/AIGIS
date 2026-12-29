"""Standalone, signed AF-region extension for prospective development scoring.

Supply one or more parent-molecule SMILES. This experimental scorer returns all
rows and an explicit strict eligibility mask. Exclude flagged alias rows before
benchmarking. Scores are uncalibrated ranking evidence, not potency estimates.
"""
import hashlib,math
from pathlib import Path
import numpy as np
from rdkit import Chem,DataStructs,rdBase
from rdkit.Chem import rdFingerprintGenerator as fg
from rdkit.Chem.MolStandardize.rdMolStandardize import Uncharger
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
_DESCRIPTOR=Path(__file__).resolve().parent.parent/'direct'/'ligand.py'
if hashlib.sha256(_DESCRIPTOR.read_bytes()).hexdigest()!='e827bad0aa6bdc661d0f3f3313278257d207745fb1905aec79e98c3bfeb6f98d':raise RuntimeError('Unrecognized descriptor implementation')
if __package__ and '.' in __package__:
 from ..direct.ligand import ligand_array
else:
 import importlib.util as _lib
 _spec=_lib.spec_from_file_location('_aigis18_ligand',Path(__file__).resolve().parent.parent/'direct'/'ligand.py')
 _mod=_lib.module_from_spec(_spec);_spec.loader.exec_module(_mod);ligand_array=_mod.ligand_array
PACK_SHA='b486459d7f91ca81400315ac1c3b7183f275964de6a7d5652943df39d479f809'
AXIS_SHA='aa8a70f71fe1c5a18bdcff89775e0eff44031f172fc5b9d4b977781e1281a8ec'
VERSIONS={'numpy':'1.26.4','rdkit':'2024.03.4'}
GEN=(fg.GetMorganGenerator(radius=2,fpSize=2048),
 fg.GetMorganGenerator(radius=2,fpSize=2048,atomInvariantsGenerator=fg.GetMorganFeatureAtomInvGen()),
 fg.GetRDKitFPGenerator(maxPath=6,fpSize=2048),fg.GetAtomPairGenerator(fpSize=2048,includeChirality=True),
 fg.GetTopologicalTorsionGenerator(fpSize=2048,includeChirality=True))
POPCOUNT=np.unpackbits(np.arange(256,dtype='u1')[:,None],1).sum(1,dtype='u1')
def _digest(arr):return hashlib.sha256(arr).hexdigest().encode('ascii')
def _normalize(a):return a/np.maximum(np.sqrt((a*a).sum(-1,keepdims=True)),1.e-12)
def _top(z,k):return np.argsort(-z,axis=1,kind='stable')[:,:k].astype('i4')
def _key(m):
 k=Chem.MolToInchiKey(m)
 if len(k)!=27:raise ValueError('A resolvable parent InChIKey is required')
 return k[:14].encode('ascii')
class Spatial:
 """Immutable scoring arrays. No evaluation data or original contact files required."""
 def __init__(self,path,strict_versions=True):
  if strict_versions and (rdBase.rdkitVersion!=VERSIONS['rdkit']or np.__version__!=VERSIONS['numpy']):
   raise RuntimeError(f'Validated dependencies required: {VERSIONS}')
  with Path(path).open('rb')as f:
   if hashlib.file_digest(f,'sha256').hexdigest()!=PACK_SHA:raise ValueError('Unknown score pack')
   f.seek(0)
   with np.load(f,allow_pickle=False)as source:self.a={k:source[k]for k in source.files}
  a=self.a;self.accessions=a['acc'];self.support=a['support'];self.observed=a['observed'];self.axis_sha256=str(a['axis_sha256'])
  if len(self.accessions)!=20429 or self.axis_sha256!=AXIS_SHA or _digest(('\n'.join(self.accessions)+'\n').encode('ascii')).decode()!=AXIS_SHA:
   raise ValueError('Incorrect protein axis')
  self.prior=self.observed.astype('f')*math.log(19017/1412)
  self.conn=frozenset(a['conn']);self.hashes=tuple(frozenset(row)for row in a['hashes']);self.scaffold=frozenset(a['scaffold'])
  self.counts=POPCOUNT[a['reference_fp']].sum(1,dtype='i4')
  for v in a.values():v.flags.writeable=False
 def featurize(self,smiles,proximity=True):
  ss=[smiles]if isinstance(smiles,str)else list(smiles)
  if not ss:raise ValueError('Expected one or more nonempty parent SMILES')
  u=Uncharger();fp=np.empty((len(ss),5,256),'u1');hit=np.zeros(len(ss),bool)
  same=np.zeros((len(ss),5),bool);series=np.zeros(len(ss),bool);nearest=np.full(len(ss),np.nan,'f')
  for i,s in enumerate(ss):
   if not isinstance(s,str)or not s or any(c.isspace()for c in s):raise ValueError('Each item must be a single SMILES')
   m=Chem.MolFromSmiles(s)
   if m is None or not m.GetNumHeavyAtoms()or len(Chem.GetMolFrags(m))!=1:raise ValueError('Expected a resolved single parent molecule')
   hit[i]=_key(m)in self.conn or _key(u.uncharge(m))in self.conn
   for j,g in enumerate(GEN):
    fp[i,j]=np.frombuffer(DataStructs.BitVectToBinaryText(g.GetFingerprint(m)),dtype='u1')
    same[i,j]=fp[i,j].any()and _digest(fp[i,j])in self.hashes[j]
   st=MurckoScaffoldSmiles(mol=m,includeChirality=False)
   series[i]=bool(st)and _digest(st.encode('ascii'))in self.scaffold
   if proximity:
    common=POPCOUNT[self.a['reference_fp']&fp[i,0]].sum(1,dtype='i4')
    union=self.counts+POPCOUNT[fp[i,0]].sum(dtype='i4')-common
    nearest[i]=(common/np.maximum(union,1)).max()
  return fp,ligand_array(ss),dict(identity_alias=hit,fingerprint_alias=same,scaffold_alias=series,
   nearest_morgan=nearest,eligible=~(hit|same.any(1)))
 def _block(self,fp,descriptor):
  a=self.a;chem=_normalize(np.arcsinh(descriptor/a['scale']))@a['phys_proj']*.5
  for j,m in enumerate(a['fp_proj']):
   r=_normalize(np.unpackbits(fp[:,j],axis=1).astype('f'))
   chem+=(r@m)*math.sqrt(.75/5)
  def similarity(prefix):
   u=lambda name:a[prefix+'_'+name]
   z=np.clip((chem-u('loc'))/u('sd'),-5.,5.)@u('A').T
   z=z-z.mean(1,keepdims=True)
   z=(z/np.sqrt((z*z).mean(1,keepdims=True)+1.e-5))*u('gain')+u('bias')
   v=_normalize((z/(1.+np.exp(-z)))@u('B').T)
   return (v@u('keys').T)*16.
  scores=[]
  for seed in range(3):
   local=similarity('site'+str(seed)).reshape(len(chem),20429,4)+a['prior']
   mx=local.max(2);v=np.log(np.exp(local-mx[:,:,None]).sum(2))+mx
   fallback=similarity('fallback'+str(seed))
   scores.append(np.where(a['has_af'][None],v,fallback))
  return np.stack(scores).mean(0)+self.prior
 def score(self,five,physical):
  """Return [queries, 20429] float32 evidence. This low-level API omits eligibility checks."""
  fp=np.asarray(five);p=np.asarray(physical,dtype='f')
  if fp.dtype!=np.uint8 or fp.shape!=(len(fp),5,256)or p.shape!=(len(fp),32)or not len(fp)or not np.isfinite(p).all():
   raise ValueError('Expected [N,5,256] uint8 and [N,32] finite float inputs')
  out=[];width=16
  for i in range(0,len(fp),width):
   r=fp[i:i+width];u=p[i:i+width];n=len(r)
   if n!=width:
    h=np.minimum(np.arange(width),n-1);r=r[h];u=u[h]
   out.append(self._block(r,u)[:n])
  z=np.vstack(out)
  if not np.isfinite(z).all():raise ArithmeticError('Nonfinite scores')
  return z
 def predict(self,smiles,k=10):
  """Ranks, accessions, proximity and eligibility. Ties use ascending fixed row ID."""
  if not isinstance(k,int)or not 1<=k<=int((~self.support).sum()):raise ValueError('Invalid k')
  fp,p,flags=self.featurize(smiles);z=self.score(fp,p)
  ids=_top(z,k);u=_top(np.where(self.support[None],-np.inf,z),k)
  return dict(ids=ids,accessions=self.accessions[ids],scores=np.take_along_axis(z,ids,1),unsupported_ids=u,
    unsupported_scores=np.take_along_axis(z,u,1),unsupported_accessions=self.accessions[u],axis_sha256=self.axis_sha256,**flags)

