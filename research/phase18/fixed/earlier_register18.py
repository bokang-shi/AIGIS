"""Recover the mixed-vintage 3,532 public development cases from original assets.

Official primary orders and the signed historical advance are reproduced
first. No confirmation cases, other development cohorts' labels, or model
parameters from different Broad masks are used to predict an earlier case.
"""
from bench import *
from series_paths18 import digest,compressed
from earlier_sources18 import PINS
E=ALL-N
ROOT=OUT/'earlier'
EXPORT=(RUN/'inputs/fixed'if ON_CX3 else ROOT)/'prior_earlier.npz'
CHECK=REPORT/'earlier_identification.json'
S=slice(N,None)
def ids_from_strings(lines,fp):
 from rdkit import Chem,rdBase
 from rdkit.Chem import rdFingerprintGenerator
 from rdkit.Chem.MolStandardize.rdMolStandardize import Uncharger
 conv=Uncharger()
 gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
 data=[]
 with rdBase.BlockLogs():
  for line,s in zip(lines,fp,strict=True):
   mol=Chem.MolFromSmiles(line)
   assert mol is not None
   actual=np.packbits(gen.GetFingerprintAsNumPy(mol),bitorder='little')
   np.testing.assert_array_equal(actual,s[0])
   keys=[Chem.MolToInchiKey(mol),Chem.MolToInchiKey(conv.uncharge(mol))]
   assert all(len(k)==27 for k in keys)
   data.append([keys[0][:14],keys[1][:14],hashlib.sha256(s[0]).hexdigest()])
 return np.array(data,'S64')
def identities(lines,fp,fold,donors):
 assert sha(donors)==PINS['donor_keys.npz']
 d=read(donors,'conn','neutral','hfp')
 assert len(d['conn'])==481044
 keys=ids_from_strings(lines,fp)
 rosters=np.unique(np.r_[d['conn'],d['neutral']])
 alert=np.column_stack((np.isin(keys[:,0],rosters),np.isin(keys[:,1],rosters),np.isin(keys[:,2],d['hfp'])))
 np.testing.assert_array_equal(alert.sum(0),[0,0,10])
 assert np.unique(keys[:,0]).size==np.unique(keys[:,1]).size==E
 from scipy.sparse import csr_matrix
 from scipy.sparse.csgraph import connected_components
 tokens,link=np.unique(keys,return_inverse=True)
 x=csr_matrix((np.ones(keys.size,'i4'),(np.repeat(np.arange(E),3),link.ravel())),shape=(E,len(tokens)))
 n,clusters=connected_components(x@x.T,directed=False)
 code=np.unique(np.column_stack((clusters,fold)),axis=0)
 across=np.bincount(code[:,0],minlength=n)>1
 return keys,alert,clusters,across[clusters]
def select(ids,l,r):
 assert np.isfinite(l[ids>=0]).all()and np.isfinite(r[ids>=0]).all()
 idx=np.argsort(-np.where(ids>=0,l,-1.e8),axis=1,kind='stable')[:,:10]
 j=np.argsort(-take(r,idx),axis=1,kind='stable')
 return take(ids,take(idx,j))
def earlier_bank():
 d=bank(True);a={}
 for k,v in d.items():
  if k in ('pos','neg'):continue
  a[k]=v[S]if len(v)==ALL else v
 assert a['n'].min()>=1 and a['n'].sum()==5125 and a['nw'].sum()==1073
 assert not np.intersect1d(a['groups'],d['groups'][:N]).size
 np.testing.assert_array_equal(np.bincount(a['fold']),np.repeat(883,4))
 np.testing.assert_array_equal(a['orig'],a['rank_review'])
 np.testing.assert_array_equal(a['orig'],a['rank_full'])
 return a
def files():
 from aigis.phase15.molecular.assets import Assets
 p=Assets(R);v=R/'phase14_2026-12-19/fusion'
 h=R/'phase15_promotion_2026-12-20/witness/full/history.npz'
 base=HERE.parents[1];codes=base/'phase17_2026-12-20/core';old=base/'phase16_2026-12-20/core'
 source=Path.home()/'Documents/AIGIS/src/aigis/phase17'
 items=[p.mol/'public_chem.npz',p.outputs/'study_context/C.npz',p.outputs/'study_context/P23.npz',p.mol/'mapping.npz',
   B.parent/'evaluation/donor_keys.npz',h,C/'episodes/early_384.npz',C/'episodes/early_order.npz',C/'episodes/consistent_order.npz',
   R16/'devpanel.npz',B/'bank_dev.npz',v/'eligible14.npz',v/'general34.npz',p.outputs/'forward34/split.npz',
   *[R16/f'posterior/start_{k}.npz'for k in ('solo','prior','leader','witness')],
   source/'studies.py',codes/'endpool17.py',codes/'live_check17.py',codes/'other_era17.py',
   base/'phase14_2026-12-19/experiments/general14.py',base/'phase15_2026-12-19/molecular/public34.py',
   old/'change16.py',old/'contrast16.py']
 assert set(PINS)=={p.name for p in items}
 for p in items:assert sha(p)==PINS[p.name],str(p)
 return {p.name:p for p in items}
def register():
 from aigis.phase17.studies import measured_library,advance
 assert not ON_CX3
 paths=files();a=earlier_bank()
 z=read(paths['public_chem.npz'],'fp','sm','order','dev')
 raw=read(paths['split.npz'],'dev')['dev']
 np.testing.assert_array_equal(z['order'],raw[z['dev']])
 np.testing.assert_array_equal(z['dev'],read(paths['general34.npz'],'ids')['ids'])
 gates=read(paths['eligible14.npz'],'with_target','excluded','C','B','P23','calib')
 np.testing.assert_array_equal(np.flatnonzero(gates['with_target']&~gates['excluded']),z['dev'])
 for name in ('B','C','P23','calib'):assert not gates[name][z['dev']].any()
 anchors=read(paths['history.npz'],'fp','group','fold','bank')
 for name,expected in [('fp',z['fp']),('group',a['groups']),('fold',a['fold']),('bank',a['bank'])]:
  np.testing.assert_array_equal(anchors[name][S],expected)
 assert len(np.unique(z['fp'],axis=0))==E
 key,mark,identity,across=identities(z['sm'].astype(str),z['fp'],a['fold'],paths['donor_keys.npz'])
 live=~mark.any(1);approved=live&~across
 q=read(paths['early_384.npz'],'ids','sim')
 assert q['ids'].shape==q['sim'].shape==(E,384)
 assert q['ids'].min()>=0 and q['ids'].max()<658360 and (np.diff(q['sim'],axis=1)<=0).all()
 candidates=read(paths['start_solo.npz'],'ids','value')
 ids=candidates['ids'][S];l,r=candidates['value'][S].transpose(2,0,1)
 validate(ids,a['ok'],pad=True)
 coordinates=read(paths['devpanel.npz'],'ids','dist')
 np.testing.assert_array_equal(ids,coordinates['ids'][S])
 near=coordinates['dist'][S].max(1);np.testing.assert_array_equal(near,a['sim'])
 history=measured_library(R,658360)
 binary,quantitative=history.contrasts(q['ids'],q['sim'],ids)
 current=advance(binary,quantitative,near,l,r,ids>=0,.68)
 old=read(paths['early_order.npz'],'solo','balanced','high','shuffled')
 np.testing.assert_array_equal(select(ids,l,r),old['solo'][S])
 rank=select(ids,l,r+current)
 np.testing.assert_array_equal(rank,a['orig'])
 np.testing.assert_array_equal(rank,read(paths['consistent_order.npz'],'top')['top'][S])
 pinned=dict(sm=z['sm'],fp=z['fp'],native=ids,activation=l,ranking=r,boost=current,
     similarity=near,raw=z['order'],fold=a['fold'],groups=a['groups'],ok=a['ok'],matched=mark,
     access=live,clean=approved,cluster=identity,digest=np.array(digest(key)))
 out=compressed(EXPORT,**pinned)
 print('early registered',out,out.stat().st_size,sha(out),'strict',approved.sum())
 done(CHECK.stem,[out],code=sha(Path(__file__)),pins=PINS,stamp=sha(HERE/'earlier_sources18.py'),groups=np.unique(a['groups']).size,
    positions=E*10,changed=0,eligible=2117,queries=E,historical_repeats=mark.sum(0).tolist(),across_folds=across.sum(),
    within_fp=np.unique(identity).size,usable=live.sum(),strict=approved.sum(),labels_transferred=0,matched_identity=digest(key),
    note='Mixed vintage public development only. C, B, P23 and calibration gates rechecked. Chronology not claimed. C/P23 footprint matches excluded from the experimental transfer.')
 return a,old,pinned,paths
if __name__=='__main__':register()

