"""Data paths, hashing, atomic files, controls for out-of-catalogue prediction."""
import os,json,sys,hashlib,time,math,csv,io
from pathlib import Path
import numpy as np
R=Path(os.environ.get('RUN',Path.home()/'Documents/Ballester-runtime/aigis/phase18_2026-12-25'))
W=Path(os.environ.get('WORK',R.parent/'phase17_2026-12-20'))
B=Path(os.environ.get('BIO',R))/'inputs'
I=R/'inputs';O=R/'results';J=R/'journal';M=R/'models';F=R/'reports'
LOCAL='RUN' not in os.environ
if LOCAL:
 I=R
 B=W/'protein'
A=I/'registry';D=I/'training' if not LOCAL else B;SLOT=int(os.environ.get('SLOT',1))
SCR=Path(os.environ.get('SCR',R/'scratch'));TH=int(os.environ.get('THREADS',2))
SCOPE=os.getenv('AIGIS_X18_SCOPE','frozen')
if SCOPE not in ('frozen','publication'):raise ValueError('Unknown training bank scope')
if SCOPE=='publication':
 # This changes only the destinations for newly fitted components.
 SCR=SCR/SCOPE;O=R/SCOPE/'results';F=R/SCOPE/'reports';M=R/SCOPE/'models';J=R/SCOPE/'journal'
def sha(p):
 with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p,*keys):
 with np.load(p,allow_pickle=False)as a:return {k:a[k] for k in keys or a.files}
def tmp(p):
 p.parent.mkdir(exist_ok=True,parents=True)
 return p.with_name(p.name+'.tmp.'+str(os.getpid()))
def save(p,**kw):
 q=tmp(p)
 with q.open('wb')as f:np.savez(f,**kw)
 q.replace(p)
def arr(p,x):
 q=tmp(p)
 with q.open('wb')as f:np.save(f,x,allow_pickle=False)
 q.replace(p)
def text(p,t):
 q=tmp(p);q.write_text(t,encoding='utf-8');q.replace(p)
def load(p):return json.loads(p.read_text('utf8'))
def write(p,x):text(p,json.dumps(x,indent=1,sort_keys=True,allow_nan=False,default=lambda x:x.item())+'\n')
def table(p,t):
 t=list(t);assert t
 s=io.StringIO();w=csv.DictWriter(s,fieldnames=list(dict.fromkeys(k for r in t for k in r)),delimiter='\t',lineterminator='\n')
 w.writeheader();w.writerows(t);text(p,s.getvalue())
def stamp(*a):print(time.strftime('%FT%TZ',time.gmtime()),*a,flush=True)
def done(name,files,**kw):
 b=dict(job=os.getenv('PBS_JOBID','local'),slot=SLOT,release=os.getenv('REL','local'),utc=time.strftime('%FT%TZ',time.gmtime()),files={str(p.relative_to(R)):sha(p)for p in files},**kw)
 write(J/(name+'.json'),b)
 stamp('COMMITTED',name,len(files))
def verified(name,check=True):
 v=load(J/(name+'.json'))
 if check:
  for k,h in v['files'].items():assert sha(R/k)==h,k
 return v
def check_inputs(tag):
 info=load(I/(tag+'.json'))
 for name,m in info.items():
  p=I/name;assert p.stat().st_size==m['bytes'] and sha(p)==m['sha'],name
 return info
def normal(x,eps=1.e-8):
 x=x.astype('f');return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(eps)
def common_axis(path=A):
 z=read(path/'axis.npz')
 assert len(z['acc'])>=20327 and len(z['acc'])==len(set(z['acc']))
 t=z['t'];ii=t>=0
 assert (z['legacy_to_row'][t[ii]]==np.nonzero(ii)[0]).all()
 assert np.array_equal(z['legacy_acc'][t[ii]],z['acc'][ii])
 return z
def split(name):
 assert name in ('prot0','family1'),name
 a=read(B/'study.npz');b=read(B/(name+('.npz' if LOCAL else '_split.npz')))
 tr,te,held=[b[k]for k in ('tr','te','held')]
 assert not np.isin(a['t'][tr],held).any()
 assert np.isin(a['t'][te],held).all()
 for k in ['i','doc','lig']:assert not np.intersect1d(a[k][tr],a[k][te]).size,k
 return a,b
