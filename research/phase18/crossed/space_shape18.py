"""Geometry of a fixed training-only prefix. No responses enter this job."""
from paths18 import *
from rdkit import Chem,rdBase,DataStructs
from rdkit.Chem import rdFingerprintGenerator as fg,rdMolDescriptors as rd,AllChem
import itertools,concurrent.futures
from scipy.spatial.distance import pdist
HERE=Path(__file__).resolve().parent
V=R if LOCAL else R/'workstation'
TAGS=('bindingdb','biosnap')
SPLITS=20
CAP=10
NATOM=10
DEPTH=20
L=NATOM*(NATOM+1)//2*DEPTH
FPRINT=(fg.GetMorganGenerator(radius=2,fpSize=2048),
 fg.GetMorganGenerator(radius=2,fpSize=2048,atomInvariantsGenerator=fg.GetMorganFeatureAtomInvGen()),
 fg.GetRDKitFPGenerator(maxPath=6,fpSize=2048),fg.GetAtomPairGenerator(fpSize=2048,includeChirality=True),
 fg.GetTopologicalTorsionGenerator(fpSize=2048,includeChirality=True))
PLAN=load(HERE/'space_inputs18.json')
def inputs(tag):
 assert tag in TAGS
 p=V/'crossed/space'/(tag+'.npz');assert sha(p)==PLAN[tag]['archive']
 h=read(p,'sm','digests');assert len(h['sm'])==len(h['digests'])==PLAN[tag]['n']
 return h
def original(row):
 m=Chem.MolFromSmiles(str(row[1]))
 assert m is not None
 d=hashlib.sha256(b''.join(DataStructs.BitVectToBinaryText(g.GetFingerprint(m))for g in FPRINT)).hexdigest()
 assert d==row[2].decode('ascii'),('fingerprint mismatch',int(row[0]),rdBase.rdkitVersion)
 return m
def pairs(m):
 def category(a,g):
  i=a.GetAtomicNum()
  if a.GetFormalCharge()!=0:return 0 if a.GetFormalCharge()>0 else 1
  if i==6:return 2 if a.GetIsAromatic()else 3
  if i in (7,8):
   if g&1 and g&2:return 4
   if g&1:return 5
   return 6
  if i in (9,17,35,53):return 7
  if i in (15,16):return 8
  return 9
 atom=np.array([category(a,g)for a,g in zip(m.GetAtoms(),rd.GetFeatureInvariants(m))],dtype='i4')
 a,b=np.triu_indices(len(atom),1)
 io,jo=atom[a],atom[b]
 index=np.maximum(io,jo)*(np.maximum(io,jo)+1)//2+np.minimum(io,jo)
 return index*DEPTH,a,b
def histogram(base,distance):
 d=np.minimum(distance,DEPTH-1.00001)
 i=np.floor(d).astype('i4');w=d-i
 assert np.isfinite(d).all()and d.min(initial=0)>=0
 h=np.bincount(base+i,weights=1.-w,minlength=L)+np.bincount(base+i+1,weights=w,minlength=L)
 assert abs(h.sum()-len(base))<1.e-5 and len(h)==L
 return h
def prep(row):
 original_molecule=original(row)
 frags=Chem.GetMolFrags(original_molecule,asMols=True,sanitizeFrags=True)
 m=max(frags,key=lambda x:(x.GetNumHeavyAtoms(),x.GetNumAtoms()))
 heavy=m.GetNumHeavyAtoms();rot=rd.CalcNumRotatableBonds(m)
 base,i,j=pairs(m)
 z=dict(meta=np.array([heavy,rot,len(frags),0,0,0,0],dtype='i4'),topological=histogram(base,1.23*Chem.GetDistanceMatrix(m)[i,j]),
        first=np.zeros(L),mean=np.zeros(L),spread=np.zeros(L),shape=np.zeros(120))
 if m.GetNumAtoms()<4 or heavy>90:
  z['meta'][6]=1;return z
 seed=(181371+int(row[0])*37+int(row[2][:6],16))%(2**30)
 n=CAP if rot>=4 else 6
 params=AllChem.ETKDGv3()
 params.randomSeed=seed;params.numThreads=1;params.pruneRmsThresh=.38
 params.maxIterations=70;params.enforceChirality=True
 h=Chem.AddHs(m)
 try:
  conformers=list(AllChem.EmbedMultipleConfs(h,n,params))
  if not conformers:
   z['meta'][5]=1;params.useRandomCoords=True;params.maxIterations=32
   conformers=list(AllChem.EmbedMultipleConfs(h,2,params))
  if not conformers:
   z['meta'][6]=2;return z
  if AllChem.MMFFHasAllMoleculeParams(h):
   optimized=AllChem.MMFFOptimizeMoleculeConfs(h,numThreads=1,maxIters=500)
   z['meta'][4]=sum(k==0 for k,_ in optimized)
  # ETKDG does not reorder the atoms of the input when hydrogens are added.
  assert [a.GetAtomicNum()for a in h.GetAtoms()][:m.GetNumAtoms()]==[a.GetAtomicNum()for a in m.GetAtoms()]
  coords=[];usr=[]
  for cid in conformers:
   p=h.GetConformer(cid).GetPositions()[:m.GetNumAtoms()]
   assert np.isfinite(p).all()
   coords.append(histogram(base,pdist(p)))
   u=rd.GetUSRCAT(h,confId=cid)
   assert len(u)==60 and np.isfinite(u).all()
   usr.append(u)
  z.update(first=coords[0],mean=np.mean(coords,axis=0),spread=np.std(coords,axis=0),
           shape=np.r_[np.mean(usr,axis=0),np.std(usr,axis=0)])
  z['meta'][3]=len(coords)
 except (RuntimeError,ValueError,OverflowError)as err:
  z['meta'][6]=3
 return z
def init():
 global suppress
 suppress=rdBase.BlockLogs()
def data(slot):
 assert 1<=slot<=SPLITS
 for tag,start,num in [(TAGS[0],1,15),(TAGS[1],16,5)]:
  if start<=slot<start+num:
   h=inputs(tag)
   loc=np.arange(slot-start,len(h['sm']),num,dtype='i4')
   rows=[(int(i),h['sm'][i],h['digests'][i])for i in loc]
   return tag,loc,rows
def work(slot):
 assert not LOCAL and SCOPE=='publication'
 t=time.time();tag,loc,rows=data(slot)
 key='conf3d_'+str(slot)
 if (J/(key+'.json')).exists():
  b=verified(key);assert b['source']==sha(Path(__file__)) and b['roster']==PLAN[tag];return
 stamp('start',tag,slot,len(loc),rdBase.rdkitVersion,TH)
 root=O/'crossed/space';result=[]
 with concurrent.futures.ProcessPoolExecutor(max_workers=TH,initializer=init)as pool:
  for i,r in enumerate(pool.map(prep,rows,chunksize=3)):
   result.append(r)
   if i in (0,99,249,399):stamp('rows',i+1,round(time.time()-t,2))
  trial=[0,len(rows)//2,len(rows)-1]
  for j,r in zip(trial,pool.map(prep,[rows[k]for k in trial])):
   for name,v in r.items():np.testing.assert_allclose(v,result[j][name],rtol=1.e-6,atol=1.e-6)
 array={k:np.asarray([v[k]for v in result],dtype=('i4'if k=='meta'else'f')) for k in result[0]}
 assert all(np.isfinite(x).all()for x in array.values())
 stats=np.bincount(array['meta'][:,6],minlength=4)
 assert stats[0]>.85*len(rows)
 p=root/(tag+'_'+str(slot)+'.npz');save(p,ids=loc,**array)
 done(key,[p],tag=tag,source=sha(Path(__file__)),roster=PLAN[tag],rdkit=rdBase.rdkitVersion,success=int(stats[0]),
       failed_or_skip=stats[1:].tolist(),conformers=int(array['meta'][:,3].sum()),seconds=time.time()-t,replay=trial)
def combine():
 assert SCOPE=='publication' and not LOCAL
 key='conf3d_merge'
 if (J/(key+'.json')).exists():verified(key);return
 pins={};files=[];coverage=[]
 for tag,slots in zip(TAGS,(range(1,16),range(16,21))):
  parts=[]
  for slot in slots:
   name='conf3d_'+str(slot);m=verified(name)
   assert m['tag']==tag and m['source']==sha(Path(__file__))and m['roster']==PLAN[tag]
   pins[name]=sha(J/(name+'.json'))
   parts.append(read(O/'crossed/space'/(tag+'_'+str(slot)+'.npz')))
  loc=np.concatenate([z['ids']for z in parts]);order=np.argsort(loc)
  assert np.array_equal(loc[order],np.arange(PLAN[tag]['n']))
  a={k:np.concatenate([z[k]for z in parts])[order]for k in parts[0]}
  p=O/'crossed/space'/(tag+'.npz');save(p,**a);files.append(p)
  meta=a['meta']
  assert ((meta[:,3]>0)==(meta[:,6]==0)).all()
  coverage.append(dict(tag=tag,molecules=len(meta),generated=int((meta[:,3]>0).sum()),conformers=int(meta[:,3].sum()),
       converged=int(meta[:,4].sum()),multi=int((meta[:,3]>1).sum()),disconnected=int((meta[:,2]>1).sum()),
       fallback=int(meta[:,5].sum()),size=int((meta[:,6]==1).sum()),failed=int((meta[:,6]==2).sum()),invalid=int((meta[:,6]==3).sum())))
 p=F/'crossed/space/coverage.tsv';table(p,coverage);files.append(p)
 done(key,files,source=sha(Path(__file__)),inputs=pins,coverage=coverage)
if __name__=='__main__':
 if '--combine'in sys.argv:combine()
 else:work(SLOT)
