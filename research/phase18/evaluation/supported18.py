"""Inference-only loader for direct donor-supported historical-axis challenge.

No withheld-target split. First check the common fit against panel() with no hold.
Then call prediction_view() to express measured-only secondary ranking without
modifying the original training mask. Test labels are used only for evaluation.
"""
from pathlib import Path
import hashlib,numpy as np
NAME='supported_late'

def read(path,*keys):
 with np.load(path,allow_pickle=False) as x:return {k:x[k]for k in keys or x.files}
def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for part in iter(lambda:f.read(1<<20),b''):h.update(part)
 return h.hexdigest()
def hash_arrays(data,keys):
 h=hashlib.sha256()
 for k in keys:
  v=np.ascontiguousarray(data[k])
  h.update(k.encode()+v.tobytes())
 return h.hexdigest()
def groupcheck(data):return hash_arrays(data,['lig','ix','target','tr','x','label','t','q','y','hold'])
def roster(data):return hash_arrays(data,['axis_sha256','key','stdkey','scaffold','hfp','q','t','y','acc','seq_sha256','doc_id','report_pair','report_doc','report_year','report_endpoint','train17'])
def panel(inputs,training,registry):
 path=Path(inputs)/'evaluation'/(NAME+'.npz')
 d=read(path)
 a=read(Path(registry)/'axis.npz','axis_sha256','legacy_to_row','t','acc','seq_sha256')
 assert len(a['t'])==20429 and str(a['axis_sha256'])==str(d['axis_sha256'])=='aa8a70f71fe1c5a18bdcff89775e0eff44031f172fc5b9d4b977781e1281a8ec'
 assert str(d['roster_sha256'])==roster(d)
 s=read(Path(training)/'study.npz','t','i','y','px','e','lig','doc')
 assert d['train17'].shape==(328829,) and d['train17'].all()
 assert len(s['t'])==328829 and not len(d['omit_doc17'])
 assert not len(d['omit_lig_cp']) and int(d['broad_collisions'])==0
 assert d['report_year'].min()==2024 and d['report_year'].max()==2025
 target=a['legacy_to_row'][s['t']]
 tr=np.flatnonzero(d['train17']&(target>=0))
 lig,x=np.unique(s['i'][tr],return_inverse=True)
 t=d['t'];q=d['q'];y=d['y'];n=len(a['acc'])
 assert len(tr)==328797 and len(lig)==238750 and np.unique(target[tr]).size==1593
 assert np.isin(t,np.unique(target[tr])).all() and np.all(a['t'][t]>=0)
 assert np.array_equal(d['acc'],a['acc'][t]) and np.array_equal(d['seq_sha256'],a['seq_sha256'][t])
 assert np.all(np.diff(q.astype('i8')*n+t)>0) and np.isin(y,[0,1]).all()
 ix=np.arange(len(d['five']),dtype='i8')
 assert np.array_equal(np.unique(q),ix) and d['five'].shape==(len(ix),5,256)
 p=dict(name=NAME,tr=tr,x=x.ravel().astype('i4'),target=target[tr],label=s['y'][tr],px=s['px'][tr],
   end=s['e'][tr],source=(s['lig'][tr]>=246571).astype('i4'),trdoc=s['doc'][tr],lig=lig,ix=ix,
   q=q,t=t,y=y,hold=np.empty(0,'i4'),doc=d['report_doc'],n=n,conflicts=int(d['conflicts']),
   packed=d['five'],group=d['scaffold_group'],doc_weight=d['doc_weight'],focus=d['focus'],
   roster_sha256=str(d['roster_sha256']),source_sha=str(d['source_sha']),panel_sha256=digest(path))
 assert hash_arrays(p,['lig','target','tr','x','label'])==str(d['training_sha256'])
 assert groupcheck(prediction_view(p))==str(d['source_sha'])
 return p

def prediction_view(p):
 assert p['name']==NAME and not len(p['hold'])
 assert np.isin(p['t'],p['target']).all()
 v=dict(p,hold=np.unique(p['t']).astype('i4'))
 assert groupcheck(v)==p['source_sha']
 return v
