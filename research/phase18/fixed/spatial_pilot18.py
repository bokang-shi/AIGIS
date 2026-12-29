"""Outcome-blind conformer feasibility for the fixed human retrospective task."""
from series_paths18 import *
from rdkit import Chem,rdBase
from rdkit.Chem import rdDistGeom,rdMolDescriptors
from scipy.spatial.distance import pdist
H=481044
FILES=(RUN/'inputs/fixed'if ON_CX3 else SERIES)
SOURCES={'series_wide.npz':'cab585ee49067bb234f1c82e3d1673f3d128de82159b1afb6bca2670b37d7ff1',
 'series_original.npz':'53ec1b207b6bfb2b36a02c5bc8b576759719dbe1a79217fd91bb452c2166793e'}
SIZE=H+N
K=3
SEED=423771
def records():
 z=[]
 for name,n in zip(SOURCES,(H,N)):
  f=FILES/name;assert sha(f)==SOURCES[name]
  a=read(f,'smiles_bytes','smiles_offset')
  b=a['smiles_bytes'].tobytes();offset=a['smiles_offset']
  assert len(offset)==n+1 and offset[0]==0 and offset[-1]==len(b)and np.all(np.diff(offset)>0)
  z.append((b,offset))
 return z
def line(data,i):
 b,ix=data[int(i>=H)]
 j=i-H if i>=H else i
 return b[ix[j]:ix[j+1]].decode('utf8')
def model(text):
 m=Chem.MolFromSmiles(text)
 if m is None or m.GetNumHeavyAtoms()<2:return None,-1
 parts=Chem.GetMolFrags(m,asMols=True)
 if len(parts)>1:m=max(parts,key=lambda p:p.GetNumHeavyAtoms())
 m=Chem.RemoveHs(m)
 if m.GetNumAtoms()<2:return None,-1
 status=1 if m.GetNumAtoms()<=68 and rdMolDescriptors.CalcNumRotatableBonds(m)<=19 else -2
 return m,status
def sample(m,seed,hydrogen,count=K):
 p=rdDistGeom.ETKDGv3();p.numThreads=1;p.maxIterations=15;p.pruneRmsThresh=.38
 p.randomSeed=seed;p.enforceChirality=True
 n=m.GetNumAtoms()
 db=Chem.AddHs(m)if hydrogen else Chem.Mol(m)
 ids=rdDistGeom.EmbedMultipleConfs(db,count,p)
 if not len(ids):return None
 xyz=np.stack([db.GetConformer(int(i)).GetPositions()[:n]for i in ids])
 if not np.isfinite(xyz).all():return None
 return xyz
def seed_for(text):
 return 1+int(hashlib.sha256(text.encode()).hexdigest()[:7],16)
def test():
 tic=time.time();data=records()
 rng=np.random.default_rng(SEED)
 ix=np.r_[rng.choice(H,144,replace=False),H+rng.choice(N,48,replace=False)]
 rows=[]
 for n,i in enumerate(ix):
  s=line(data,int(i))
  with rdBase.BlockLogs():
   m,flag=model(s)
   rec=dict(index=int(i),query=int(i>=H),status=flag,atoms=m.GetNumAtoms()if m else 0)
   if flag==1:
    first=time.perf_counter()
    z=sample(m,seed_for(s),False)
    rec['heavy']=time.perf_counter()-first
    rec['confs']=0 if z is None else len(z)
    if n%4==0:
     first=time.perf_counter()
     exact=sample(m,seed_for(s),True)
     rec['explicit']=time.perf_counter()-first
     rec['explicit_confs']=0 if exact is None else len(exact)
     if z is not None and exact is not None:
      a,b=pdist(z[0]),pdist(exact[0])
      ctrl=Chem.GetDistanceMatrix(m)[np.triu_indices(m.GetNumAtoms(),1)]
      rec.update(corr=np.corrcoef(a,b)[0,1],baseline=np.corrcoef(ctrl,b)[0,1])
    if z is not None and n in (0,1,144,145):
     np.testing.assert_array_equal(z,sample(m,seed_for(s),False))
     rec.update(check=1)
  rows.append(rec)
  if (n+1)%48==0:log('outcome-blind timing',n+1,time.time()-tic)
 stat={}
 for key in ['heavy','explicit','corr','baseline','confs','explicit_confs']:
  x=np.asarray([r[key]for r in rows if key in r])
  stat[key]=dict(n=len(x),mean=float(x.mean()),median=float(np.median(x)),p90=float(np.quantile(x,.90)),max=float(x.max()),gt0=int((x>0.).sum()))
 log('pilot',stat)
 done('spatial_pilot',[table('spatial_pilot',rows)],summary=stat,inputs=SOURCES,implementation=sha(Path(__file__)),
   python=sys.version,rdkit=rdBase.rdkitVersion,labels_used=0,eligible=sum(v['status']==1 for v in rows),rows=len(ix),
   estimated_heavy_cpu_hours=stat['heavy']['mean']*SIZE/3600.,estimated_explicit_cpu_hours=stat['explicit']['mean']*SIZE/3600.)
if __name__=='__main__':test()
