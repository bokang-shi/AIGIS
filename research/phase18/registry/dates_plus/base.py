"""Private human development supplement. Metadata-only operations until explicit release gates."""
from pathlib import Path
import hashlib,json,time,datetime,os,sys,re,shutil,gc,collections,gzip,contextlib
import numpy as np
import pandas as pd
from types import SimpleNamespace as NS
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2];EH=HERE.parents[1]/'evaluation'
sys.path.insert(0,str(EH))
import source34 as db
from panelio import BASE,OUT as E,R,E as P,REG as Z,C13,M16,P16,O,sha,load,stamp,logjson
X=Z/'dates_plus';db.OUT=X
F=Z/'full';T=BASE/'chemistry';FLOW=Z/'horizon_flow';ARCH=HERE.parent/'horizon_flow'
ARC=HERE.parents[2]
WRAW=R/'phase15_2026-12-19/molecular/w_input/observations.npz'
WTAB=C13/'breadth/table.npz'
MAP=R/'phase15_2026-12-19/molecular/mapping.npz'
BID=R/'phase13_2026-12-18/analogues/indices/B.npz'
CID=BID.with_name('C.npz')
POS=R/'phase4b/2026-12-06/manifests/compound_disjoint_keep_positions.npy'
IDS=R/'phase7/2026-12-10/iteration2/tables/allowed_reference.tsv.gz'
BASE_FP=R/'phase11/2026-12-12/pursuit/pretrain/packed_r2.npy'
COLD=P16/'core/displacement/cold_scope.npz'
GUARD=E/'publication_guard18.npz';VETO=E/'broad_document_veto.npz'
TRAIN=Z/'date/deploy/common_training.npz'
AX='aa8a70f71fe1c5a18bdcff89775e0eff44031f172fc5b9d4b977781e1281a8ec'
AXFILE='e6c37e9d4c7f170a8a3fed7fbb15290e3703990c23ef0f3f8bf4f40418d8b2ad'
GATE='ec48cd4cbf1d932da19f19e0046569bcc735a2e2f6b2bede673c7e88f75475a9'
CP='43667eb8a85fc7c76ece0dce43a748915241ab7c967900a5b3a96f9334f06516'
AUX='75f7b69c696b5ff54950716f09f7df76f2651923530244beee50c8af4f2260e4'
PANELS={'offaxis':'f328432fb4a40a3f03143794fe40cc687d977d94526ee37db4f97bacfe51a232',
 'supported_late':'4e92b86890e8135c536a9825b56b70347109680e5c1ed06d2693f9f527f077fc'}
def volume():
 g=shutil.disk_usage(X).free/2**30
 assert g>=4.54,('storage safety floor',g)
 return g
def tag(p):
 for root,prefix in [(X,'dates'),(R,'aigis'),(HERE,'code'),(HERE.parents[1],'phase18')]:
  if p.is_relative_to(root):return prefix+'/'+p.relative_to(root).as_posix()
 raise KeyError(p)
def locate(k):
 key,_,tail=k.partition('/')
 root={'dates':X,'aigis':R,'code':HERE,'phase18':HERE.parents[1]}[key]
 p=(root/tail).resolve()
 assert p.is_relative_to(root)
 return p
def hashes(paths):
 return {tag(p):sha(p)for p in sorted(set(paths))}
def checked(file,expected):
 assert file.is_file()and sha(file)==expected,file.name
 return file
def report(file):
 return json.loads(file.read_bytes())
def digest(v):
 # Stream the array's logical data, with no access to other NPZ members.
 return hashlib.sha256(memoryview(np.ascontiguousarray(v)).cast('B')).hexdigest()
def compact(path,**arrays):
 volume();p=path.with_suffix('.tmp'+str(os.getpid()))
 with p.open('wb')as f:
  assert all(np.asarray(z).dtype.kind!='O'for z in arrays.values())
  np.savez_compressed(f,axis=AX,**arrays)
 p.replace(path)
def write_table(path,df):
 volume();tmp=path.with_suffix('.tmp'+str(os.getpid()))
 df.to_csv(tmp,sep='\t',index=False,compression={'method':'gzip','mtime':0,'compresslevel':5},lineterminator='\n')
 tmp.replace(path)
def table(path,**kw):
 return pd.read_table(path,keep_default_na=False,**kw)
def close(path,src,created,**annotations):
 volume()
 logjson(path,dict(axis=AX,sources=hashes(src),outputs=hashes(created),**annotations))
def valid(path):
 data=report(path);assert data['axis']==AX
 for group in ('sources','outputs'):
  for k,h in data[group].items():checked(locate(k),h)
 return data
def pins():
 check=report(HERE/'approved.json')
 assert check['files'][tag(GUARD)]==GATE and check['files'][tag(TRAIN)]==CP
 return check
def fixed(path):
 return checked(path,pins()['files'][tag(path)])
def named(path,*keys):
 v=load(path,*keys);d=pins()['members'][tag(path)]
 for k,a in v.items():assert digest(a)==d[k],(path,k)
 return v
@contextlib.contextmanager
def db34():
 stamp('db34 headroom',round(volume(),2))
 with db.db34()as c:
  with c.cursor()as cur:
   cur.execute("SET LOCAL temp_file_limit='48MB'")
   cur.execute("SET LOCAL work_mem='24MB'")
   cur.execute('SET LOCAL max_parallel_workers_per_gather=0')
   cur.execute("SELECT chembl_release_id,creation_date FROM chembl_release WHERE chembl_release_id IN (33,34) ORDER BY 1")
   info=[(k,v.strftime('%Y-%m-%d'))for k,v in cur.fetchall()]
   assert info==[(33,'2023-05-31'),(34,'2024-03-28')]
  yield c
 volume()
def panel_keys():
 out={};cached={}
 for name,h in PANELS.items():
  p=checked(E/(name+'.npz'),h)
  z=load(p,'conn','neutral','hfp','scaffold','doc_id','five')
  assert z['five'].dtype==np.uint8 and z['five'].shape[1:]==(5,256)
  assert all(hashlib.sha256(v).hexdigest()==s for v,s in zip(z['five'][:,0],z['hfp']))
  for k,v in z.items():
   if k=='five':
    for j in range(5):
     rows=v[:,j]
     d=np.fromiter((hashlib.sha256(x).digest()for x in rows if x.any()),dtype='V32')
     out.setdefault('f'+str(j),[]).append(d)
   else:out.setdefault(k,[]).append(v)
  cached[name]=len(z['conn'])
 out={k:np.unique(np.concatenate(v))for k,v in out.items()}
 out['chem']=np.unique(np.concatenate([out['conn'],out['neutral']]))
 for k in ('chem','scaffold','doc_id'):out[k]=out[k][out[k]!='']
 return out,cached

