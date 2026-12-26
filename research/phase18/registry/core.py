"""Utilities for the Phase XVIII release-pinned protein registry."""
import csv,gzip,hashlib,json,os,platform,sys,tempfile
from pathlib import Path
import numpy as np
W=Path(__file__).resolve().parent
ROOT=W.parents[2]
R=Path(os.getenv('BALLESTER_RUNTIME',Path.home()/'Documents/Ballester-runtime'))
A=R/'aigis'
C=R/'biological_augmentation/2026-12-02'
BA=C/'processed'
U=C/'raw/uniprot'
BIO=ROOT/'biological_augmentation'
R17=A/'phase17_2026-12-20/protein'
H=A/'phase12_2026-12-15/human_esm'
AX=A/'phase13_2026-12-18/competition/outputs/ppb36/axes.tsv'
MASK=A/'phase15_promotion_2026-12-20/witness/full/history.npz'
RELEASE='2026_04'
Z=Path(os.getenv('AIGIS_REGISTRY',A/'phase18_2026-12-25/registry'))
Z.mkdir(exist_ok=True,parents=True)
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(s):return hashlib.sha256(s.encode('ascii')).hexdigest()
def label(p):
 for root,name in [(W,'code'),(Z,'registry'),(R,'runtime'),(ROOT,'Ballester')]:
  if p.is_relative_to(root):return name+'/'+p.relative_to(root).as_posix()
 raise ValueError(p)
def files(ps):
 return {label(p):dict(size=p.stat().st_size,sha256=sha(p))for p in ps}
def read(p,*keys):
 with np.load(p,allow_pickle=False)as z:return {k:z[k] for k in (keys or z.files)}
def tmp(p):return p.with_name(p.name+'.partial.'+str(os.getpid()))
def npy(p,a):
 t=tmp(p)
 with t.open('wb')as f:np.save(f,a,allow_pickle=False)
 t.replace(p)
def npz(p,**kw):
 t=tmp(p)
 assert all(np.asarray(v).dtype.kind!='O' for v in kw.values())
 with t.open('wb')as f:np.savez(f,**kw)
 t.replace(p)
def write(p,data):
 t=tmp(p);t.write_text(data,encoding='utf-8',newline='\n');t.replace(p)
def dump(p,obj):write(p,json.dumps(obj,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+'\n')
def table(p,rows):
 rows=iter(rows);r=next(rows);t=tmp(p)
 with t.open('w',encoding='utf-8',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(r),delimiter='\t',lineterminator='\n')
  w.writeheader();w.writerow(r);w.writerows(rows)
 t.replace(p)
def tsv(p):
 with (gzip.open if p.name.endswith('.gz') else open)(p,'rt',encoding='utf-8-sig',newline='')as f:
  yield from csv.DictReader(f,delimiter='\t')
def seqread(p):
 with (gzip.open if p.name.endswith('.gz')else open)(p,'rt',encoding='ascii')as f:
  head=None;buf=[]
  for line in f:
   if line.startswith('>'):
    if head is not None:yield head,''.join(buf)
    head=line[1:].strip();buf=[]
   else:buf.append(line.strip())
  if head is not None:yield head,''.join(buf)
def verify_download(p):
 d=json.loads(p.with_name(p.name+'.download.json').read_text('utf-8'))
 assert d['release']==RELEASE and d['bytes']==p.stat().st_size and d['sha256']==sha(p),p
 return d
def final(name,src,inp,out,**extra):
 obj=dict(name=name,release=RELEASE,code=files([W/'core.py',*src]),inputs=files(inp),outputs=files(out),python=platform.python_version(),numpy=np.__version__,**extra)
 dump(Z/(name+'.json'),obj)
 print(name,'OK',len(inp),'sources',len(out),'outputs',flush=True)
def load_axis():
 a=read(Z/'axis.npz')
 assert digest('\n'.join(a['acc'])+'\n')==str(a['axis_sha256'])
 assert len(a['acc'])==20327 and len(a['legacy_acc'])==2637
 return a

