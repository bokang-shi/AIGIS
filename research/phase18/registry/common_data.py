"""Derive strictly filtered common and study-filtered training sets for new receiver fits.

No dependence on any outcome of an external query. Only frozen, precomputed
development-panel eligibility and identity masks enter this preparation.
"""
from core import *
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from types import SimpleNamespace as NS
import argparse
F=Z/'full';O=F/'phase17'
D=O/'deploy';D.mkdir(exist_ok=True)
T=O/'fits';T.mkdir(exist_ok=True)
E=Z.parent/'evaluation'
S=W.parent.parent/'phase17_2026-12-20/protein'
sys.path.insert(0,str(S))
SC=A/'phase16_2026-12-20/response/matched/blocks.npz'
BANK=R17/'molecule.npy'
COHORTS={'common':('offaxis','offaxis_c34_clean','offaxis_natural'),'bdb':('offaxis_bdb',)}
PSEUDO=('sequence','family')
FOLDS=('full',*PSEUDO)
def array_digest(x):return hashlib.sha256(x.tobytes()).hexdigest()
def available(blocks,train,proposed):
 z=blocks
 duplicate=np.isin(z['keys'][:,proposed],np.unique(z['keys'][:,train])).any(0)
 duplicate|=np.isin(z['fp'][proposed],z['fp'][train])
 duplicate|=(z['sc'][proposed]>=0)&np.isin(z['sc'][proposed],z['sc'][train])
 return ~duplicate
def dataset(prefix,fold='full'):
 assert prefix in COHORTS and fold in FOLDS
 dest=T/prefix/fold;dest.mkdir(exist_ok=True,parents=True)
 return dest
def train_index(prefix,axis,st):
 tr=None;panels=[]
 for panel in COHORTS[prefix]:
  d=read(E/(panel+'.npz'),'train17','omit_doc17','omit_lig_cp','t','axis_size','study_conn','study_fp','study_scaffold')
  rows=np.flatnonzero(d['train17'])
  if np.isin(st['doc'][rows],d['omit_doc17']).any()or np.isin(st['lig'][rows],d['omit_lig_cp']).any():raise ValueError('Forbidden training cohort')
  te=np.unique(d['t']);assert (axis['t'][te]<0).all()
  target=st['t'][rows]
  keep=(axis['legacy_to_row'][target]>=0)&~np.isin(axis['legacy_seq_group'][target],axis['seq_group'][te])
  cleaned=rows[keep]
  if tr is None:tr=cleaned
  assert np.array_equal(cleaned,tr)
  panels.append(dict(panel=panel,eligible=len(rows),excluded=int((~keep).sum()),positions=len(te),query_overlap=int((d['study_conn']|d['study_fp']|d['study_scaffold']).sum())))
 assert len(tr)=={'common':328797,'bdb':326594}[prefix]
 return tr,panels
def choose(axis,st,tr,fold):
 # A held protein has no sequence duplicate on the training side. The family
 # set removes connected Pfam-components including all their attached donors.
 t=np.unique(st['t'][tr]);r=axis['legacy_to_row'][t]
 clones=axis['seq_group'][r,None]==axis['seq_group'][r][None,:]
 family=sp.load_npz(F/'pfam.npz')[r].astype('f')
 graph=sp.csr_matrix(clones)
 if fold=='family':graph=graph+family@family.T
 k,component=connected_components(graph,directed=False)
 components=component[np.searchsorted(t,st['t'][tr])]
 weights=np.bincount(components,minlength=k)
 # Balance measured observation mass across four groups. Select a non-giant
 # group deterministically, with no use of any positive or weak labels.
 order=np.argsort(-weights,kind='stable')
 assigned=np.full(k,-1,'i4');loads=np.zeros(4,'i8')
 for idx in order:
  j=int(loads.argmin());assigned[idx]=j;loads[j]+=weights[idx]
 hold=assigned[component]==(2 if fold=='family'else 3)
 lost=t[hold];assert hold.any()and not hold.all()
 if fold=='family':assert (family[hold]@family[~hold].T).nnz==0
 assert not np.isin(axis['legacy_seq_group'][t[hold]],axis['legacy_seq_group'][t[~hold]]).any()
 mask=np.isin(st['t'][tr],lost)
 docs=np.unique(st['doc'][tr[mask]])
 known=np.unique(st['doc'][tr[~mask]])
 # Hold an additional small set of whole studies for familiar-target
 # gate examples. Never split a document across training and evaluation.
 choices=np.setdiff1d(known,docs)
 docs=np.union1d(docs,np.random.default_rng(503 if fold=='family'else 617).choice(choices,len(choices)//20,replace=False))
 keep=~np.isin(st['doc'][tr],docs)
 train=tr[keep];probe=tr[~keep]
 cols=read(SC,'keys','fp','sc')
 probe=probe[available(cols,np.unique(st['lig'][train]),st['lig'][probe])]
 assert len(train)>100000 and len(probe)>1000
 assert not np.isin(st['doc'][train],st['doc'][probe]).any()
 assert not np.isin(st['t'][train],lost).any()
 return train,probe,lost,dict(groups=int(k),group_sizes=loads.tolist(),pseudo_held=len(lost),removed_studies=len(docs))
def draw_reference(train,st,seed=41788):
 ids=np.unique(st['i'][train])
 return np.sort(np.random.default_rng(seed).choice(ids,2048,replace=False))
def prepare(prefix):
 axis=read(F/'axis.npz');st=read(R17/'study.npz','i','t','doc','ids','lig')
 assert np.array_equal(st['ids'][st['i']],st['lig'])
 train,eligibility=train_index(prefix,axis,st)
 src=[SC,F/'axis.npz',F/'pfam.npz',R17/'study.npz',*[E/(p+'.npz')for p in COHORTS[prefix]]]
 out=[];summaries=[]
 for fold in FOLDS:
  base=dataset(prefix,fold);path=base/'indices.npz'
  if fold=='full':tr,te,held,meta=train,np.empty(0,'i8'),np.empty(0,'i4'),{}
  else:tr,te,held,meta=choose(axis,st,train,fold)
  refs=draw_reference(tr,st)
  donors=np.unique(st['t'][tr]);assert np.all(axis['legacy_to_row'][donors]>=0)
  summary=dict(fold=fold,records=len(tr),probes=len(te),probe_queries=len(np.unique(st['i'][te])),donors=len(donors),ligands=len(np.unique(st['i'][tr])),tr_digest=array_digest(tr),**meta)
  summaries.append(summary)
  print(prefix,summary,flush=True)
  npz(path,tr=tr,probe=te,held=held,reference=refs,donors=donors,tr_digest=summary['tr_digest'],axis_sha256=axis['axis_sha256'])
  out.append(path)
 npz(D/(prefix+'_training.npz'),tr=train,tr_digest=array_digest(train));out.append(D/(prefix+'_training.npz'))
 final(f'full/phase17/fits/{prefix}/splits',[W/'common_data.py'],src,out,cohort=prefix,eligibility=eligibility,splits=summaries)
def bank(prefix,fold):
 path=dataset(prefix,fold)
 st=read(R17/'study.npz','i','t','doc','lig','e','y','ids')
 x=read(path/'indices.npz')
 tr=x['tr'];assert array_digest(tr)==str(x['tr_digest'])
 t=st['t'][tr];donors=x['donors'];target=np.searchsorted(donors,t)
 np.testing.assert_array_equal(donors[target],t)
 ids,lig=np.unique(st['i'][tr],return_inverse=True);lig=lig.ravel()
 h=NS(prefix=prefix,fold=fold,path=path,tr=tr,donors=donors,library=ids,target=target,lig=lig,st=st,reference=x['reference'],held=x['held'],probe=x['probe'])
 h.ligand=st['lig'][tr];h.y=st['y'][tr];h.doc=st['doc'][tr];h.endpoint=st['e'][tr]
 h.count=np.bincount(target,minlength=len(donors));h.source=(st['ids'][ids]>=246571).astype('i1')
 h.raw=np.load(BANK,mmap_mode='r')
 assert np.all(np.isin(h.reference,h.library))
 return h
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('prefix',nargs='+',choices=COHORTS)
 for name in p.parse_args().prefix:prepare(name)

