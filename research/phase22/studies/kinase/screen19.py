"""Contract for blocked development analysis. Compare after all 424 scores exist."""
from pathlib import Path
import numpy as np,os,sys,json,csv,hashlib,time,ctypes,subprocess
from functools import lru_cache
from types import SimpleNamespace as NS
HERE=Path(__file__).resolve().parent
RUN=Path(os.environ['XIX'])
FILES=RUN/'inputs/kinase';OUT=RUN/'results/kinase';WEIGHTS=RUN/'models/kinase'
CODE='eeb06811d5d38e03587c0b859ec6ba181ab2a8fbf0fb62e1d0744e527dc9a958'
FOLDS=('pkis','catalytic','hms','clinical')
STUDIES=('pkis1','pkis2','hotspot','gao','hms','kirhub')
METRICS='measured positive map10 map10cap hit1 hit10 hits precision recall mrr average_precision auroc mcc10'.split()
P=424;N=947
THREADS=int(os.getenv('THREADS',2))
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,values):
 p.parent.mkdir(exist_ok=True,parents=True);t=p.with_suffix('.tmp'+str(os.getpid()))
 t.write_text(json.dumps(values,sort_keys=True,indent=1,default=str)+'\n');t.replace(p)
def read(p):return json.loads(p.read_text())
def table(p,rows):
 p.parent.mkdir(exist_ok=True,parents=True)
 with p.open('w',encoding='utf8',newline='')as h:
  w=csv.DictWriter(h,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(rows)
def save(p,**kw):
 p.parent.mkdir(exist_ok=True,parents=True);t=p.with_suffix('.tmp'+str(os.getpid()))
 with t.open('wb')as f:np.savez_compressed(f,**kw)
 t.replace(p)
@lru_cache(None)
def metric():
 if os.name=='nt':lib=RUN.parent/'phase13_2026-12-18/competition/lib/panelstats.dll'
 else:
  lib=Path(os.environ['TMPDIR'])/('panel19_'+str(os.getpid())+'.so')
  subprocess.run(['g++','-O3','-std=c++14','-fPIC','-fopenmp','-shared',str(HERE/'panelstats.cpp'),'-o',str(lib)],check=True)
 fn=ctypes.CDLL(str(lib)).scores8;fn.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*3;fn.restype=ctypes.c_int
 return fn
def evaluate(y,z,common):
 y=np.ascontiguousarray(np.where(common[None,:]&np.isfinite(y),y>65.,-1),dtype='i1')
 z=np.ascontiguousarray(z,dtype='f');assert y.shape==z.shape and z.shape[1]==P and np.isfinite(z).all()
 out=np.empty((len(z),len(METRICS)),dtype='d')
 assert metric()(len(z),P,THREADS,z.ctypes.data,y.ctypes.data,out.ctypes.data)==0
 return out
def summary(x):
 seen=x[:,0]>0;pos=x[:,1]>0;mix=pos&(x[:,1]<x[:,0])
 v=dict(n=int(seen.sum()),with_hits=int(pos.sum()),mixed=int(mix.sum()),measured=int(x[:,0].sum()),positive=int(x[:,1].sum()))
 for j,key in enumerate(METRICS[2:],2):
  use=seen if key in ('hits','precision')else mix if key=='auroc' else (mix&(x[:,0]>10))if key=='mcc10'else pos
  v[key]=float(x[use,j].mean()) if use.any()else np.nan
 return v
def score(rows):
 return float(np.nanmean([.60*x['map10']+.30*x['auroc']+.10*x['hit1']for x in rows]))
def series(out,y,z,axis,studies,method,tag='common'):
 res=evaluate(y,z,axis)
 rows=[dict(sample=tag,method=method,study=k,**summary(res[studies==k]))for k in dict.fromkeys(studies.tolist())]
 means={k:float(np.mean([r[k]for r in rows]))for k in METRICS[2:]}
 rows.append(dict(sample=tag,method=method,study='equal_study',**{k:sum(r[k]for r in rows)for k in ('n','with_hits','mixed','measured','positive')},**means))
 for r in rows:r['objective']=score([r])
 out.extend(rows)
 return rows[-1],res
