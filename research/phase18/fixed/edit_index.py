"""Build structural neighbourhood keys for the exact pre-proteome development universe.

Read only the 658,360 historical ligand rows and 18,324 later development molecules.
Keep compact keys and measured chemical descriptors, never a second molecule archive.
"""
import os,sys,time,hashlib,csv,json,re,sqlite3
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor,as_completed
from rdkit import Chem,RDLogger,rdBase
from rdkit.Chem import rdMMPA,rdFingerprintGenerator as fp
from rdkit.Chem.Scaffolds import MurckoScaffold as scaff
from rdkit.Chem import rdMolDescriptors as props
RDLogger.DisableLog('rdApp.*')
HERE=Path(__file__).resolve().parent
BASE=Path.home()/'Documents/Ballester-runtime/aigis'
FOLDER=BASE/'phase18_2026-12-25/fixed/edits'
SOURCE=BASE/'phase15_2026-12-19/molecular/mapping.npz'
POS=BASE/'phase4b/2026-12-06/manifests/compound_disjoint_keep_positions.npy'
DB=BASE/'phase2d/2026-12-04/reference/reference.sqlite'
EXP=BASE/'phase12_expansion_2026-12-16/chem'
HIST=BASE/'phase16_2026-12-20/core/molecular/packed.npy'
QUERIES=BASE/'phase13_2026-12-18/competition/outputs/local/23.npz'
C=BASE/'phase17_2026-12-20/core'
H=658360;N=18324;TOTAL=H+N;STEP=2048
GEN=fp.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
TOKEN=re.compile(r'\[[^\]]+\]|Br|Cl|[A-Zbcnops]')
def number(s):return sum(1 for k in TOKEN.findall(s)if not k.startswith('[*')and k!='[H]')
def digest(s):return hashlib.blake2b(s.encode(),digest_size=16).digest()
def sha(p):
 with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(p,**kwargs):
 z=p.with_suffix('.part.'+str(os.getpid()))
 with z.open('wb')as f:np.savez(f,**kwargs)
 z.replace(p)
def write(p,value):
 z=p.with_suffix('.part.'+str(os.getpid()))
 z.write_text(json.dumps(value,indent=1,sort_keys=True,ensure_ascii=True)+'\n','utf8');z.replace(p)
def printlog(*x):print(time.strftime('%FT%TZ',time.gmtime()),*x,flush=True)
def get(f,*fields):
 with np.load(f,allow_pickle=False)as r:return {k:r[k]for k in fields}
def resolve():
 m=get(SOURCE,'raw','qid','patid')
 pos=np.load(POS)[m['raw']]
 assert np.all(np.diff(pos)>0)and len(pos)+len(m['patid'])==H and len(m['qid'])==N
 # Temp tables remain entirely in memory. The on-disk reference is immutable.
 cur=sqlite3.connect(DB.as_uri()+'?mode=ro&immutable=1',uri=True)
 cur.execute('PRAGMA temp_store=MEMORY');cur.execute('CREATE TEMP TABLE included(pos INTEGER PRIMARY KEY)')
 cur.executemany('INSERT INTO included VALUES (?)',((int(i),)for i in pos))
 data=[None]*TOTAL
 for i,(key,s)in enumerate(cur.execute('SELECT ref.position,ref.smiles FROM included i JOIN reference ref ON ref.position=i.pos ORDER BY ref.position')):
  assert key==pos[i];data[i]=s
 cur.close()
 idx=np.r_[m['patid'],m['qid']].astype('i4')
 assert len(np.unique(idx))==len(idx)
 seq=np.argsort(idx);keys=idx[seq]
 for base in np.unique(keys//4096)*4096:
  lo,hi=np.searchsorted(keys,[base,base+4096]);x=get(EXP/f'{base:07d}.npz','mid','sm')
  w=np.searchsorted(x['mid'],keys[lo:hi])
  assert np.array_equal(x['mid'][w],keys[lo:hi])
  for row,key in zip(seq[lo:hi],w):data[len(pos)+int(row)]=x['sm'][key].decode('utf8')
 assert all(isinstance(x,str)and len(x)>0 for x in data)
 return data
def makeorder():
 # Running order affects wall clock only. Fit inputs are remapped by global integer ID.
 z=get(C/'response/dice_384.npz','ids')['ids']
 queue=[np.arange(H,TOTAL)];seen=np.zeros(H,bool)
 for start,end in [(0,4),(4,12),(12,32),(32,64),(64,128),(128,384)]:
  cand=np.unique(z[:,start:end]);queue.append(cand[~seen[cand]]);seen[cand]=True
 queue.append(np.flatnonzero(~seen))
 order=np.concatenate(queue).astype('i4');assert np.array_equal(np.sort(order),np.arange(TOTAL))
 return order
def features(s,expected):
 # Align the exact source structure before computing any new structural evidence.
 m=Chem.MolFromSmiles(s)
 if m is None:return (1,None)
 r2=np.packbits(GEN.GetFingerprintAsNumPy(m),bitorder='little')
 if not np.array_equal(r2,expected):return (2,None)
 Chem.RemoveStereochemistry(m)
 parts=Chem.GetMolFrags(m,asMols=True)
 if len(parts)>1:m=max(parts,key=lambda f:f.GetNumHeavyAtoms())
 size=m.GetNumHeavyAtoms()
 desc=(size,props.CalcNumHBA(m),props.CalcNumHBD(m),props.CalcTPSA(m),
   props.CalcNumRotatableBonds(m),props.CalcNumRings(m),props.CalcNumAromaticRings(m),
   props.CalcFractionCSP3(m),props.CalcNumHeteroatoms(m),Chem.GetFormalCharge(m))
 scaffold=scaff.GetScaffoldForMol(m)
 if scaffold.GetNumHeavyAtoms()>=5:
  plain=digest(Chem.MolToSmiles(scaffold,False))
  generic=digest(Chem.MolToSmiles(scaff.MakeScaffoldGeneric(scaffold),False))
 else:plain=generic=b''
 edits={}
 # Atom correspondence is carried by the marked attachment, and only the larger
 # fragment can be a core. No artificial ligand or reaction is generated.
 if 7<=size<=95:
  for _,pair in rdMMPA.FragmentMol(m,minCuts=1,maxCuts=1,maxCutBonds=36,resultsAsMols=False):
   a,b=pair.split('.');na,nb=number(a),number(b)
   if na+nb!=size:continue
   if na<nb:a,b,na,nb=b,a,nb,na
   if na<.55*size or na<7 or not nb:continue
   k=digest(a);edits[k]=(digest(b),na)
 if len(edits)>36:raise AssertionError('fragment count')
 return 0,(plain,generic,desc,edits)
def shard(index,ids,smiles,expected,src):
 path=FOLDER/f'r{index:06d}.npz';spec=path.with_suffix('.json')
 if spec.is_file()and path.is_file():
  meta=json.loads(spec.read_text())
  if meta['release']==src and sha(path)==meta['digest']:return meta
 n=len(ids);desc=np.zeros((n,10),'f');token=np.zeros((n,2),'V16');status=np.zeros(n,'i1')
 count=np.zeros(n,'i4');edits=[];deco=[];core=[]
 for j,(s,f)in enumerate(zip(smiles,expected)):
  try:state,x=features(s,f)
  except (RuntimeError,ValueError,OverflowError,TypeError):
   status[j]=3;continue
  if state:status[j]=state;continue
  plain,generic,desc[j],cuts=x
  if plain:token[j,0]=plain;token[j,1]=generic
  count[j]=len(cuts)
  for k,(v,b)in cuts.items():edits.append(k);deco.append(v);core.append(b)
 args=dict(ids=ids,desc=desc,scaffold=token,status=status,ncut=count.astype('i1'),
  edits=np.asarray(edits,'V16'),sub=np.asarray(deco,'V16'),core=np.asarray(core,'i1'))
 assert count.sum()==len(edits)
 put(path,**args)
 meta=dict(release=src,digest=sha(path),rows=n,cuts=len(edits),status=np.bincount(status,minlength=4).tolist(),shard=index)
 write(spec,meta);return meta
def main(workers=5):
 FOLDER.mkdir(parents=True,exist_ok=True);start=time.time()
 source=sha(HERE/'edit_index.py');data=resolve()
 packed=np.load(HIST,mmap_mode='r');dev=get(QUERIES,'five')['five']
 assert packed.shape==(H,5,256)and dev.shape==(N,5,256)
 order=makeorder();printlog('verified integer alignment',len(data),'rdkit',rdBase.rdkitVersion)
 if '--smoke'in sys.argv:
  tests=[]
  for j in np.r_[np.arange(0,H,H//110),np.arange(H,TOTAL,200)]:
   tests.append(features(data[j],packed[j,0]if j<H else dev[j-H,0]))
  printlog(len(tests),'status',np.bincount([state for state,_ in tests]),'mean cuts',np.mean([len(v[-1])for state,v in tests if state==0]))
  return
 h=hashlib.sha256()
 for s in data:h.update(s.encode());h.update(b'\n')
 src={'code':source,'rdkit':rdBase.rdkitVersion,'molecule_content':h.hexdigest(),'source_mapping':sha(SOURCE),'mask':sha(POS),'order':hashlib.sha256(order).hexdigest(),'fingerprints':sha(HIST),'query':sha(QUERIES)}
 write(FOLDER/'source.json',src)
 jobs=[];total=0;errors=np.zeros(4,'i8');frags=0
 with ProcessPoolExecutor(max_workers=workers)as pool:
  def submit(index):
   ids=order[index:index+STEP]
   expected=np.empty((len(ids),256),'u1')
   s=ids<H;expected[s]=packed[ids[s],0];expected[~s]=dev[ids[~s]-H,0]
   return pool.submit(shard,index,ids,[data[j]for j in ids],expected,src)
  pending={};seeds=iter(range(0,len(order),STEP))
  def add():
   i=next(seeds,None)
   if i is None:return
   task=submit(i);pending[task]=i
  for _ in range(2*workers):add()
  while pending:
   task=next(as_completed(pending));idx=pending.pop(task);row=task.result()
   assert row['shard']==idx;jobs.append(row);total+=row['rows'];errors+=row['status'];frags+=row['cuts']
   if len(jobs)<=4 or len(jobs)%12==0:printlog('rows',total,'cuts',frags,'status',errors.tolist(),'elapsed',round(time.time()-start,1))
   add()
 assert total==TOTAL and errors[0]/total>.98
 record={'sources':src,'size':TOTAL,'historical':H,'development':N,'status':errors.tolist(),'cuts':frags,
  'elapsed_seconds':round(time.time()-start,2),'output_hashes':{str(j['shard']):j['digest']for j in jobs}}
 write(FOLDER/'complete.json',record)
 write(HERE/'reports/edit_index.json',{k:v for k,v in record.items()if k!='output_hashes'})
 printlog('committed',total,frags,errors.tolist())
if __name__=='__main__':main()

