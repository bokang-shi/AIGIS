"""Read authorized D ligand identities only, from a local public ChEMBL 34 archive."""
from pathlib import Path
import numpy as np
import os,sys,time,csv,json,hashlib,subprocess
from array import array
ROOT=Path(os.environ['AIGIS_RUNTIME'])
A=ROOT/'aigis'
R=A/'phase13_2026-12-18/competition/outputs'
H=R/'hcb';D=H/'D';M=A/'phase19_2026-12-26/modern'
DEST=M/'response01';DATA=DEST/'training.npz';CARD=DEST/'training.json'
PG=ROOT/'postgresql/pgsql/bin/pg_restore.exe'
DMP=ROOT/'downloads/chembl_34/chembl_34_postgresql/chembl_34_postgresql.dmp'
T=2607;N=862077;Q=1170
HERE=Path(__file__).resolve().parent
tic=time.time()
def say(*v):print(round(time.time()-tic,2),*v,flush=True)
def sha(f):
 with f.open('rb')as h:return hashlib.file_digest(h,'sha256').hexdigest()
def note(f,payload):
 f.parent.mkdir(parents=True,exist_ok=True);temp=f.with_suffix('.tmp'+str(os.getpid()))
 temp.write_text(json.dumps(payload,indent=1,sort_keys=True,allow_nan=False)+'\n',encoding='utf8')
 temp.replace(f)
def save(f,**kw):
 f.parent.mkdir(parents=True,exist_ok=True);temp=f.with_suffix('.tmp'+str(os.getpid()))
 with temp.open('wb')as h:np.savez_compressed(h,**kw)
 temp.replace(f)
FILES={M/'atlas/join.npz':'fc44eda119e7fed472d0afa11790356f24c9c010ea50e34c9844d959cad230b5',M/'atlas/join.json':'9b152c66ef093e7ce2b5bc6f4b97a54dcafbad7adc4bd0fd27c68e6ac1d0b232',PG:'ed7a834eb9a8da78fd00c949b8a3af96c25df9ff2bd5dbf17865fc8e594d6489',DMP:'372f798c58e5126c04dfca79106249335a85ba6b7b6230dafb1b13085639ce49',
 H/'where_D.npz':'2ece7abcbe923bfda0f9ce87194fb75bac8240f783fb99538ad08d693490f675',
 D/'index.npz':'16336f79d0d7b2c164b3d62f06b371d4cb2a8ed0d410788476508fa6bf821d36',
 D/'queries.npz':'845b4c64e6f587a44cecf981acdf9f1bf7bbcfc49d30d49c3d41041b2dae87f9',
 R/'approval/measurements.tsv':'ff1e874cb3591ca4b6152b33e275364989a1cf2c48f257151c39ad73c2562ae7',
 M/'target.tsv':'81620645426c8ba5aaa7987e0b2249ec74795e2de8d5b6b0a1618edbd3c563e4',
 R/'breadth/parts.npz':'0696569bedbf747a6bf363e10b189b32686a2ad78fb4f0239a22c975dd70f0d7',
 R/'breadth/table.npz':'747daf37c580315c6788dc733d359b70d2bc8c3cbc05446cce363e650f49f019'}
FAMILY=(b'Ki',b'Kd',b'IC50',b'EC50')
CODE=(b'=',b'<',b'<=',b'>',b'>=')
def stream(table,names):
 # The historical stream contract is Phase XIII archive34. Only COPY rows are consumed.
 args=[str(PG),'--data-only','-t',table,'-f','-',str(DMP)]
 with subprocess.Popen(args,stdout=subprocess.PIPE,bufsize=2**20)as p:
  started=False;finished=False;extent=max(names)+1
  for line in p.stdout:
   if not started:
    if line.startswith(b'COPY '):
     cols=line.decode().split('(')[1].split(')')[0].split(', ')
     assert all(cols[j]==name for j,name in names.items())
     started=True
    continue
   if finished:continue
   if line.startswith(b'\\.'):finished=True;continue
   yield line.rstrip(b'\r\n').split(b'\t',extent)
  assert p.wait()==0 and started and finished
def blocks(loc):
 for cond,ptr,path in [(loc>=0,loc,R/'breadth/blocks'),(loc<0,-1-loc,H/'extra')]:
  ix=np.flatnonzero(cond);part=ptr[ix]//8192
  for j in np.unique(part):
   k=ix[part==j];yield path/f'{j*8192:07d}.npz',k,ptr[k]%8192
def verify_groups():
 loc=np.load(H/'where_D.npz')['loc']
 assert len(loc)==N
 sc=np.load(R/'breadth/parts.npz')['sc'][loc.clip(0)].copy()
 keys=np.load(R/'breadth/table.npz')['key'][loc.clip(0)].copy()
 for path,j,k in blocks(loc):
  with np.load(path)as v:
   if (loc[j]<0).all():
    keys[j]=v['key'][k];sc[j]=v['sc'][k]
   else:np.testing.assert_array_equal(v['sc'][k],sc[j])
 with np.load(D/'queries.npz')as w:
  assert len(w['key'])==Q and (keys!=b'').all()
  assert not np.intersect1d(w['key'],keys).size
  novel=~((sc!=b'')&np.isin(sc,w['sc']))
 return novel
def docs():
 # The only field used from the earlier, already studied comparison table is document ID.
 with (R/'approval/measurements.tsv').open('rb')as h:
  assert h.readline().split(b'\t')[2]==b'doc'
  return {s.split(b'\t',3)[2]for s in h}
def axis():
 with (M/'target.tsv').open('r',encoding='utf-8-sig')as h:rows=list(csv.DictReader(h,delimiter='\t'))
 assert len(rows)==2611
 with np.load(M/'atlas/join.npz')as v:
  targets=v['target'];np.testing.assert_array_equal(np.array([r['acc']for r in rows])[targets],v['accession'])
 a=np.array([int(r['tid'])for r in rows],dtype='i4')[targets]
 assert len(np.unique(a))==len(a)==T
 return a
def extract():
 if CARD.is_file():
  r=json.loads(CARD.read_text());assert sha(DATA)==r['file']and sha(Path(__file__))==r['script']
  say('REUSED',sha(CARD));return
 for p,key in FILES.items():assert sha(p)==key,p.name
 skip=docs();novel=verify_groups()
 dd=np.load(D/'index.npz')['lig'];assert len(dd)==N and len(np.unique(dd))==N
 allowed={b'CHEMBL'+str(r).encode():i for i,r in enumerate(dd)}
 say('INPUT',len(allowed),int(novel.sum()),len(skip))
 mol={r[0]:allowed[r[2]]for r in stream('molecule_dictionary',{0:'molregno',2:'chembl_id'})if r[2]in allowed}
 assert len(mol)==N;del allowed
 targets=axis();ax={b'CHEMBL'+str(v).encode():j for j,v in enumerate(targets)}
 a={r[0]:ax[r[5]]for r in stream('target_dictionary',{0:'tid',1:'target_type',3:'tax_id',5:'chembl_id'})
   if r[1]==b'SINGLE PROTEIN'and r[3]==b'9606'and r[5]in ax}
 assert len(a)==T
 assays={r[0]:(a[r[12]],int(r[3]==b'F'))for r in stream('assays',{0:'assay_id',3:'assay_type',12:'tid',14:'confidence_score'})
     if r[14]==b'9' and r[12]in a and r[3]in (b'B',b'F')}
 say('REGISTRY',len(mol),len(a),len(assays))
 values=array('d');records=array('i')
 for r in stream('activities',{0:'activity_id',1:'assay_id',2:'doc_id',4:'molregno',5:'standard_relation',6:'standard_value',7:'standard_units',8:'standard_flag',9:'standard_type',11:'data_validity_comment',12:'potential_duplicate'}):
  if r[4]not in mol or r[1]not in assays or r[2]in skip or not r[2].isdigit():continue
  if r[7]!=b'nM'or r[9]not in FAMILY or r[5]not in CODE or r[8]!=b'1':continue
  if r[11]not in (b'\\N',b'Manually validated',b'')or r[12]==b'1'or r[6]==b'\\N':continue
  val=float(r[6])
  if not (0<val<1.e20):continue
  t,k=assays[r[1]]
  records.extend((mol[r[4]],t,FAMILY.index(r[9]),k,CODE.index(r[5]),int(r[2]),int(r[1]),int(r[0])))
  values.append(val)
  if len(values)%500000==0:say('RETAINED',len(values))
 del mol,assays
 r=np.frombuffer(records,dtype='i4').reshape(-1,8);v=np.frombuffer(values,dtype='d')
 assert len(r)>50000 and len(v)==len(r)and np.isfinite(v).all()
 assert r[:,0].min()>=0 and r[:,0].max()<N and r[:,1].min()>=0 and r[:,1].max()<T
 assert not np.intersect1d(r[:,5],np.array([int(b)for b in skip if b.isdigit()])).size
 h=np.lexsort((r[:,7],r[:,5],r[:,2],r[:,1],r[:,0]))
 save(DATA,records=r[h],nm=v[h],novel=novel,targets=targets)
 summary=dict(rows=len(r),exact=int((r[:,4]==0).sum()),molecules=len(np.unique(r[:,0])),proteins=len(np.unique(r[:,1])),
  documents=len(np.unique(r[:,5])),endpoints=np.bincount(r[:,2]).tolist(),strict=int(novel[r[:,0]].sum()))
 note(CARD,dict(inputs={p.relative_to(ROOT).as_posix():v for p,v in FILES.items()},
  comparison_docs_excluded=len(skip),summary=summary,verified_connectivity=True,file=sha(DATA),bytes=DATA.stat().st_size,
  script=sha(Path(__file__)),design=sha(HERE/'APPROVED_RESPONSE.md')))
 say('READY',summary,sha(CARD))
if __name__=='__main__':extract()
