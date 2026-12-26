"""Training-only raw molecular vocabulary shards and blind development encoding.

All structures must reproduce the historical 2048-bit radius-two profile.
An invalid or unaligned structure receives no supplemental motif evidence.
A complete reason ledger is retained. No target or response is loaded herein.
"""
from bench import *
from alias_projection18 import FILE,MEASURED,MOLECULES,validate_inputs,library,PINS,NREF
from series_paths18 import digest,compressed
import multiprocessing,concurrent.futures,gc
from rdkit import Chem,rdBase,RDLogger
from rdkit.Chem import rdFingerprintGenerator as fg
RDLogger.DisableLog('rdApp.*')
STRUCTURE=RUN/'inputs/fixed/motif_structure.npz'if ON_CX3 else OUT/'motif/structure.npz'
MAPPING=(RUN/'inputs/fixed'if ON_CX3 else OUT/'breadth/concordance')/'agreement.npz'
STRUCT_SHA='a235dd5c00c4a0ba2902a6d9d754d43ecc1185f2895d727700453f9d9f9bc57e'
MAP_SHA='bdda3ba1da090e653ec9669fd9d0237b1633a01e46458e72f6115a963a39705f'
H=1095873;TOTAL=H+N;PARTS=4;STEP=2048
ROLE='original_only'
CACHE=(Path(os.environ['SCR'])/'fixed'if ON_CX3 else OUT/'motif/test')/'motif'
MODEL=MODELS/'motif';DIR=OUT/'motif'
FIELDS=('environment','function','torsion','pair')
TYPES=('u4','u4','u8','u4')
GENERATORS=(fg.GetMorganGenerator(radius=3,includeChirality=True),
 fg.GetMorganGenerator(radius=3,atomInvariantsGenerator=fg.GetMorganFeatureAtomInvGen(),includeChirality=False),
 fg.GetTopologicalTorsionGenerator(includeChirality=True),
 fg.GetAtomPairGenerator(minDistance=1,maxDistance=15,includeChirality=False))
CHECK=fg.GetMorganGenerator(radius=2,includeChirality=False,fpSize=2048)
SIGNATURE='2024.03.4'
def registered():
 assert rdBase.rdkitVersion==SIGNATURE
 assert sha(STRUCTURE)==STRUCT_SHA and sha(MAPPING)==MAP_SHA
 raw=read(STRUCTURE);indices=read(MAPPING,'index')['index']
 rep=raw['representatives'];offset=raw['offset']
 assert len(rep)==H and len(offset)==TOTAL+1 and offset[-1]==len(raw['smiles'])
 assert np.diff(offset).min()>0 and len(indices)==NREF
 assert np.array_equal(indices[rep],np.arange(H))
 return raw
def shard_name(slot):return 'motif_lexicon_'+str(slot)
def plan(slot):
 assert 0<=slot<PARTS
 spec=dict(role=ROLE,trial=slot,parts=PARTS,shard=STEP,training=H,original=N,source=sha(Path(__file__)),
       archive=STRUCT_SHA,mapping=MAP_SHA,fingerprints=PINS,rdkit=SIGNATURE,fields=FIELDS,labels=0)
 key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
 return spec,key,CACHE/'lexicon'/key[:20]
def chunks(slot):
 return [(i,min(i+STEP,TOTAL))for j,i in enumerate(range(0,TOTAL,STEP))if j%PARTS==slot]
def read_smiles(raw,i):
 lo,hi=raw['offset'][i:i+2]
 return raw['smiles'][lo:hi].tobytes().decode('utf8')
def molecule(smiles,expected):
 m=Chem.MolFromSmiles(smiles)
 if m is None or not m.GetNumHeavyAtoms():return None,-1
 if '.'in smiles:
  parts=Chem.GetMolFrags(m,asMols=True)
  major=max(parts,key=lambda h:h.GetNumHeavyAtoms())
  choices=[major,m]
 else:choices=[m]
 for i,x in enumerate(choices):
  if np.array_equal(np.packbits(CHECK.GetFingerprintAsNumPy(x),bitorder='little'),expected):
   return x,1+i
 return None,-2
def transform(line,fp):
 try:
  m,n=molecule(line,fp)
  if m is None:return n,()
  sig=tuple(g.GetSparseCountFingerprint(m).GetNonzeroElements()for g in GENERATORS)
  if any(len(q)>65534 for q in sig):return -4,()
  return n,sig
 except (RuntimeError,ValueError,TypeError,OverflowError):return -3,()
def encode(words,fp):
 n=len(words);tag=np.empty(n,'i1')
 size=np.zeros((n,len(FIELDS)),'u2')
 vals=[([],[])for _ in FIELDS]
 for i,(line,check)in enumerate(zip(words,fp,strict=True)):
  tag[i],tokens=transform(line,check)
  if tag[i]>0:
   for j,values in enumerate(tokens):
    vals[j][0].extend(values);vals[j][1].extend(values.values());size[i,j]=len(values)
 out=dict(status=tag,sizes=size)
 for j,(name,dtype)in enumerate(zip(FIELDS,TYPES,strict=True)):
  keys,counts=vals[j]
  assert not keys or min(keys)>=0 and max(keys)<=np.iinfo(dtype).max
  out[name+'_id']=np.asarray(keys,dtype)
  out[name+'_tf']=np.minimum(np.asarray(counts,'i4'),31).astype('u1')
  assert len(keys)==len(counts)==int(size[:,j].sum())
 assert not size[tag<0].any()and (size[tag>0,:2]>0).all()
 return out
def shard(bounds):
 start,stop=bounds
 name=DEST/f'{start:07d}.npz';card=name.with_suffix('.json')
 if card.exists()and name.is_file():
  note=json.loads(card.read_text())
  if note['code']==CODE and note['digest']==sha(name):return note
 lines=[read_smiles(RAW,i)for i in range(start,stop)]
 z=encode(lines,FP[start:stop])
 put(name,**z)
 hist=z['status'][:max(0,H-start)]
 score=z['status'][len(hist):]
 note=dict(code=CODE,digest=sha(name),bytes=name.stat().st_size,first=start,last=stop,terms=z['sizes'].sum(0).tolist(),
   training=np.bincount(hist.astype('i4')+4,minlength=7).tolist(),test_structure=np.bincount(score.astype('i4')+4,minlength=7).tolist())
 jwrite(card,note)
 return note
def work(slot):
 global RAW,FP,DEST,CODE
 assert ON_CX3 and sys.platform.startswith('linux')
 t=time.time();RAW=registered();inputs,query=validate_inputs()
 config,CODE,DEST=plan(slot)
 DEST.mkdir(parents=True,exist_ok=True)
 refs=library(inputs)
 FP=np.empty((TOTAL,256),'u1')
 FP[:H]=refs[RAW['representatives'],0]
 FP[H:]=query[:,0]
 del refs,query;gc.collect()
 log('registered molecular fingerprint checks',slot,TOTAL,round(time.time()-t,1))
 records=[]
 todo=chunks(slot)
 with concurrent.futures.ProcessPoolExecutor(max_workers=THREADS,mp_context=multiprocessing.get_context('fork'))as pool:
  for note in pool.map(shard,todo):
   records.append(note)
   if len(records)%12==1:log('unfolded chemistry shards',len(records),len(todo),round(time.time()-t,2))
 assert [(v['first'],v['last'])for v in records]==todo
 totals={key:np.sum([u[key]for u in records],axis=0,dtype='i8').tolist()for key in ('training','test_structure','terms')}
 for row in ('training','test_structure'):
  a=np.asarray(totals[row])
  if a.sum():assert (a[-2:].sum()/a.sum())>.98,(slot,row,a)
 done(shard_name(slot),[],configuration=config,signature=CODE,summary=totals,records=records,seconds=time.time()-t)
 log('checked historical profiles',slot,totals,round(time.time()-t,1))
def inventory():
 cards=[];paths=[]
 for j in range(PARTS):
  data=REPORT/(shard_name(j)+'.json')
  rec=json.loads(data.read_text());spec,key,location=plan(j)
  assert rec['signature']==key and rec['configuration']==json.loads(json.dumps(spec))
  for r in rec['records']:
   f=location/f"{r['first']:07d}.npz"
   assert r['code']==key and r['digest']==sha(f)
   paths.append((r['first'],r['last'],f))
  cards.append(sha(data))
 paths.sort()
 assert paths[0][0]==0 and paths[-1][1]==TOTAL
 assert all(paths[i-1][1]==paths[i][0]for i in range(1,len(paths)))
 return paths,cards
def fixture():
 assert not ON_CX3
 t=time.time();raw=registered()
 x=read(FILE,'raw')['raw']
 query=read(MOLECULES,'fp')['fp'][:,0]
 ref=np.load(MEASURED,mmap_mode='r')
 rng=np.random.default_rng(1519)
 first=np.flatnonzero(raw['representatives']<len(ref))
 old=rng.choice(first,size=240,replace=False)
 oldq=rng.choice(N,size=96,replace=False)
 row=np.flatnonzero(raw['representatives']>=len(ref))
 broad=rng.choice(row,size=240,replace=False)
 source=x[raw['representatives'][broad]-len(ref)]
 fp=np.empty((len(broad),256),'u1')
 base=R/'phase13_2026-12-18/competition/outputs/breadth/blocks'
 for segment in np.unique(source//8192):
  which=np.flatnonzero(source//8192==segment)
  fp[which]=read(base/f'{segment*8192:07d}.npz','x')['x'][source[which]%8192,0]
 j=np.r_[old,broad,H+oldq]
 initial=np.concatenate([ref[raw['representatives'][old],0],fp,query[oldq]])
 strings=[read_smiles(raw,k)for k in j]
 before=time.time();z=encode(strings,initial);elapsed=time.time()-before
 assert (z['status']>0).mean()>.99
 wrong=initial[:1].copy();wrong[0,1]^=4
 assert encode(strings[:1],wrong)['status'][0]==-2
 other=encode(strings[::-1],initial[::-1])
 np.testing.assert_array_equal(z['sizes'],other['sizes'][::-1])
 assert sorted(a for u in range(PARTS)for a,b in chunks(u))==list(range(0,TOTAL,STEP))
 print('verified molecular feature stream',len(j),np.unique(z['status'],return_counts=True),z['sizes'].mean(0),elapsed,time.time()-t)
if __name__=='__main__':fixture()if '--fixture'in sys.argv else work(SLOT-1)

