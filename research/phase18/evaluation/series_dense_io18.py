"""Shared provenance and checked paths for the first-study library investigation."""
from pathlib import Path
import os,json,hashlib,time,argparse
import numpy as np
HERE=Path(__file__).resolve().parent
ENGINE=HERE.parent/'engine'
PLAN=HERE/'series_dense_sources.json'
LOCK='14d8808c95dd92544d0aaba9706134a904079918dbdd118f488f27e6b3add389'
AXIS='aa8a70f71fe1c5a18bdcff89775e0eff44031f172fc5b9d4b977781e1281a8ec'
ARMS=('offaxis','supported_late')
SPECIAL=('activity','align','contrast','graph','biological')
WEIGHT=np.asarray([.26,.26,.13,.20,.15],'f')
PARTS=8
ORIGINALS=('align_event','complete_change','graph_priority','late_event','biological_event','contrast_event')
def sha(f):
 with Path(f).open('rb')as h:return hashlib.file_digest(h,'sha256').hexdigest()
def pin(f,h):
 if sha(f)!=h:raise ValueError('Changed source '+str(f))
 return f
def read(f,*names):
 with np.load(f,allow_pickle=False)as d:return {k:d[k]for k in (names or d.files)}
def load(f):return json.loads(f.read_text('utf8'))
def stamp(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def text(f,v):
 f.parent.mkdir(exist_ok=True,parents=True)
 body=json.dumps(v,sort_keys=True,indent=1,ensure_ascii=True,allow_nan=False)+'\n'
 with f.open('x',encoding='utf8',newline='\n')as h:h.write(body)
def save(path,**data):
 path.parent.mkdir(exist_ok=True,parents=True)
 if path.exists():
  old=read(path)
  assert set(old)==set(data)
  for k,v in old.items():np.testing.assert_array_equal(v,data[k])
  return
 tmp=path.with_suffix('.tmp.'+str(os.getpid()))
 with tmp.open('xb')as f:np.savez_compressed(f,**data)
 tmp.replace(path)
def contract():
 z=load(pin(PLAN,LOCK))
 assert z['axis']==AXIS
 pin(HERE/'FIRST_LIBRARY_PLAN.md',z['plan'])
 return z
def locations(local=False):
 if local:
  root=Path.home()/'Documents/Ballester-runtime/aigis/phase18_2026-12-25'
  return root,root,root,root/'remote/publication/results/library_response'
 r=Path(os.environ['RUN']).resolve()
 return r,r/'workstation',r/'inputs',r/'publication/results/library_response'
def archive():return locations()[-1]/'first_library'
def scratch():
 root=Path(os.environ['EPHEMERAL'])
 assert root.is_absolute()and os.environ.get('PBS_JOBID')and not root.resolve().is_relative_to(Path(os.environ['RUN']).resolve())
 return root/'aigis/phase18_2026-12-25/first_library'/LOCK[:16]
def units(slot):
 return ('training',0,3220)if slot==1 else ('current',(slot-2)*47751//PARTS,(slot-1)*47751//PARTS)
def prefix(slot):
 assert 1<=slot<=PARTS+1
 return 'historical'if slot==1 else 'screened_'+str(slot-2)
def raw_path(slot):return scratch()/(prefix(slot)+'.npy')
def log_path(slot):return archive()/'dense'/(prefix(slot)+'.json')
def poses(slot,*,local=False):
 z=contract();h=load(pin(HERE/'joint_horizon_sources.json',z['horizon']))
 r,w,i,_=locations(local)
 panel=w/'publication/results/horizon'
 reg=w/'evaluation/broad_joint'
 key,start,end=units(slot)
 if slot==1:
  roster=read(pin(reg/'first_library/registration.npz',z['registration']),'index','origin','check')
  q=roster['origin'];ix=roster['index']
  old=z['source'];tag='horizon_support_2021_04'
  label=w/'publication/journal'/f'{tag}.json'
  info=load(pin(label,old[tag]))
  path=panel/'2021_04/molecular.npz'
  expected={k.replace(chr(92),'/'):v for k,v in info['files'].items()}
  v=read(pin(path,expected['publication/results/horizon/2021_04/molecular.npz']),'x','ids','origin')
  np.testing.assert_array_equal(v['origin'][ix],q)
  f=r.parent/'phase17_2026-12-20/protein/molecule.npy'if local else i/'training/molecule.npy'
  molecules=np.load(pin(f,h['vectors']),mmap_mode='r',allow_pickle=False)
  return dict(x=v['x'][ix],ids=v['ids'][ix],molecule=molecules[q],test=roster['check'],origin=q)
 batch=read(pin(reg/'registration.npz',h['registration']),'origin','sources')
 assert len(batch['origin'])==47751
 rows=np.arange(start,end)
 src=batch['sources'][rows]
 output={'origin':rows}
 for j,tag in enumerate(ARMS):
  use=src==j
  if not use.any():continue
  pos=batch['origin'][rows[use]]
  digest=h['panels'][tag]
  path=panel/'2023_05'/(tag+'.npz')
  chem=read(pin(path,digest['chemistry']),'x','ids','origin')
  vec=read(pin(i/'evaluation'/(tag+'_features.npz'),digest['vectors']),'molecule')
  old=read(pin(panel/('aggregate_'+tag+'.npz'),digest['views']),'origin',*ORIGINALS)
  np.testing.assert_array_equal(chem['origin'][pos],pos)
  np.testing.assert_array_equal(old['origin'][pos],pos)
  for k,a in [('x',chem['x'][pos]),('ids',chem['ids'][pos]),('molecule',vec['molecule'][pos]),
    ('test',np.stack([old[key][pos,:12]for key in ORIGINALS],1))]:
   if k not in output:output[k]=np.empty((len(rows),*a.shape[1:]),a.dtype)
   assert output[k].dtype==a.dtype
   output[k][use]=a
 assert np.isin(src,[0,1]).all()
 return output
