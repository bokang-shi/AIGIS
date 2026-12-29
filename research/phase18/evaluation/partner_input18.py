"""Publication-aware, training-only directed donor co-assessment.

The two allowed historical receiver banks are sufficient. No held evaluation
outcome or molecule is used to fit these edge functions or their controls.
Molecular rows are joined by verified historical row numbers, and conflicts
inside a study and molecule are excluded from all edge counts.
"""
from pathlib import Path
from types import SimpleNamespace
import gc,os,sys,hashlib
import scipy.sparse as sp
import numpy as np
import psutil
import set_data18 as sm
import rank_service18 as service

if not sm.LOCAL:raise RuntimeError('Use the local vetted manifests')
if not __debug__:raise RuntimeError('Assertions required')
R=sm.R;ROOT=R/'evaluation';REG=R/'registry';H=sm.HERE
OUT=ROOT/'partner'
DATE=REG/'date'
N=20429
SOURCES={'prot0':'a3d3c357dffba92178ca97bef3b8c2242123636156c2ba4a94b018bed7185bdf',
         'family1':'b45ff2bae010303b4bd80ad5bcb0a98cbebdda1e4bf9f84e34568dfb78dcfed9'}
DIMS=service.rd.PAIRED
def memory():
 active=psutil.Process().memory_info().rss
 if active>1.91*2**30 or psutil.virtual_memory().available<2*2**30:
  raise MemoryError('Local resource margin')
 return int(active/2**20)
def marker(*args):
 sm.log(*args,'active_MB',memory())

def received(name,manifest):
 assert name in SOURCES
 root=DATE/'deploy'
 bank=root/(name+'.npz')
 card=sm.load(bank.with_suffix('.json'))
 assert card['fit']==name and card['publication_guard_sha256']==sm.GATE and card['axis_sha256']==sm.AXIS
 assert card['sha256']==SOURCES[name]==sm.sha(bank)
 z=sm.read(bank,'axis_sha256','donors','library','group','lig','target','label','acc','legacy')
 assert str(z['axis_sha256'])==sm.AXIS and len(z['acc'])==N
 axis=sm.read(REG/'full/axis.npz','acc','axis_sha256','legacy_to_row','seq_group')
 sm.same(z['acc'],axis['acc'])
 dest=axis['legacy_to_row'][z['donors']]
 assert len(np.unique(dest))==len(dest) and dest.min()>=0
 sm.same(np.sort(dest),np.flatnonzero(z['group']==2))
 f=root/(name+'_training.npz');idx=DATE/f'fits/{name}/full/indices.npz'
 t=sm.read(f,'tr','tr_digest','guard')
 a=sm.read(idx,'tr','reference','guard','tr_digest','axis_sha256')
 for k,v in t.items():sm.same(v,a[k])
 assert str(t['guard'])==sm.GATE and str(a['axis_sha256'])==sm.AXIS
 guard=ROOT/'publication_guard18.npz';assert sm.sha(guard)==sm.GATE
 tr=t['tr']
 references=a['reference']
 assert len(references)==2048 and np.isin(references,z['library']).all()
 assert np.all(np.diff(tr)>0)
 assert len(tr)==card['observations']==len(z['label'])
 g=sm.read(guard,'conservative_keep17','doc_index')
 assert g['conservative_keep17'][tr].all()
 study=R.parent/'phase17_2026-12-20/protein/study.npz'
 rec=DATE/f'reference/{name}.json'
 info=sm.load(rec)
 assert info['publication_guard_sha256']==sm.GATE
 assert sm.sha(regref:=rec.with_suffix('.npz'))==info['outputs'][f'registry/date/reference/{name}.npz']['sha256']
 assert sm.sha(idx)==info['inputs'][f'registry/date/fits/{name}/full/indices.npz']['sha256']
 assert sm.sha(study)==info['inputs']['runtime/aigis/phase17_2026-12-20/protein/study.npz']['sha256']
 # Only identifiers and publication registration from the historical index.
 # Responses are drawn exclusively from the already-vetoed receiver bundle.
 o=sm.read(study,'doc','i','t')
 doc=o['doc'][tr]
 assert not np.isin(doc,g['doc_index']).any()
 sm.same(o['i'][tr],z['library'][z['lig']])
 sm.same(o['t'][tr],z['donors'][z['target']])
 assert np.isin(z['label'],[0,1]).all()
 manifest.update(fit=name,bank=sm.sha(bank),receipt=sm.sha(bank.with_suffix('.json')),selection=sm.sha(f),
         reference=sm.sha(regref),reference_receipt=sm.sha(rec),guard=sm.GATE,axis=sm.AXIS,study=sm.sha(study),
         axis_file=sm.sha(REG/'full/axis.npz'),indices=sm.sha(idx),training=sm.stamp(tr),approved=len(tr))
 return z,dest,doc,axis['seq_group']

def training(name):
 proof={}
 z,d,doc,sg=received(name,proof)
 k=len(d);m=len(z['library'])
 units=doc.astype('i8')*m+z['lig']
 ids,row=np.unique(units,return_inverse=True);row=row.ravel()
 key=row.astype('i8')*k+z['target']
 cases,i,back=np.unique(key,return_index=True,return_inverse=True)
 sides=np.bincount(back.ravel(),weights=z['label']).astype(int)
 total=np.bincount(back.ravel())
 discard=(sides>0)&(sides<total)
 keep=~discard
 sign=sides>0
 col=cases%k;r=cases//k
 def relation(mask):
  return sp.csr_matrix((np.ones(mask.sum(),'i4'),(r[mask],col[mask])),shape=(len(ids),k))
 obs=relation(keep);active=relation(keep&sign)
 def pairs(left,right):
  x=(left.T@right).toarray()
  np.fill_diagonal(x,0)
  return x
 mm=pairs(obs,obs);aa=pairs(active,active);aw=pairs(active,obs-active)
 assert ((aa+aw)<=mm).all()
 sm.same(mm.T,mm);sm.same(aa.T,aa)
 proof.update(donors=k,documents=len(np.unique(doc)),cases=len(ids),distinct=len(cases),
       duplicates=len(key)-len(cases),conflicts=int(discard.sum()),multi=int((np.diff(obs.indptr)>1).sum()),
       directed_measured=int(mm.sum()),directed_active=int(aa.sum()),directed_weak=int(aw.sum()),
       active_sources=int((aa.sum(1)>0).sum()),measured_edges=int((mm>0).sum()),
       active_edges=int((aa>0).sum()),weak_edges=int((aw>0).sum()),
       outcomes={name:sm.stamp(x)for name,x in zip(('assayed','active','weak'),(mm,aa,aw))})
 return SimpleNamespace(d=d,group=z['group'],sequence=sg,mm=mm,aa=aa,aw=aw,proof=proof,k=k,name=name,
      units=ids//m,all_doc=doc,all_target=z['target'],obs=obs,active=active)

def relations(s):
 # Materialize only the rectangular donor x reviewed relation bank, one view
 # at a time. Raw pair data and frozen representations remain read-only.
 d=s.d
 link=service.ProteinPairs(REG/'full')
 v=np.empty((len(DIMS),len(d),N),'f2')
 marker('registry validated',s.name)
 for j,key in enumerate(DIMS):
  if key in link.sparse:
   x=link.sparse.pop(key)
   z=(x[d]@x[:N].T).toarray()
   del x
  elif key=='physical':
   z=link.physical[d,:N].toarray()
  else:
   x=link.dense.pop(key)
   z=x[d]@x.T
   del x
  assert z.shape==(len(d),N)and np.isfinite(z).all()
  v[j]=z
  del z;gc.collect()
  marker(key)
 del link;gc.collect()
 s.proof.update(relations=sm.sha(H/'pair_projection.json'),relation_code=sm.sha(H/'rank_service18.py'),dimensions=list(DIMS))
 s.proof.update(raw=hashlib.sha256(memoryview(v).cast('B')).hexdigest())
 return v
if __name__=='__main__':
 for name in SOURCES:
  s=training(name)
  print(name,s.proof)
  if '--matrix'in sys.argv and name=='prot0':
   v=relations(s);marker(v.shape,v.dtype);del v;gc.collect()
