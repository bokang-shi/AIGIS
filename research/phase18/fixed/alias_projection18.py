"""Query-local nonnegative chemical reconstruction and matched nulls.

Input consists only of the pinned training fingerprints, development molecular
fingerprints and independently generated neighbour IDs. No receptor target,
measurement, paper ID or label can enter the compiled search objective.
"""
from bench import *
from series_paths18 import compressed,digest
import ctypes as ct,subprocess,shutil,gc
CPP=HERE/'alias_projection18.cpp';INCLUDE=HERE/'series_neighbors.cpp'
WHERE=OUT/'breadth/concordance'
FILE=(RUN/'inputs/fixed'if ON_CX3 else WHERE)/'ligand_projection.npz'
MEASURED=Path(os.environ['WORK'])/'phase17/input/measured.npy'if ON_CX3 else R16/'molecular/packed.npy'
BLOCKS=(Path(os.environ['WORK'])/'resources'if ON_CX3 else R)/'phase13_2026-12-18/competition/outputs/breadth/blocks'
MOLECULES=(RUN/'inputs/fixed'if ON_CX3 else OUT/'direction')/'direction18.npz'
TMP=(Path(os.environ['SCR'])/'fixed/alias'if ON_CX3 else WHERE/'test')
PINS={FILE.name:'e0867f0ad36ee808780888d12474496572fc07c7deb2ecdb944d88f04da6ef0a',
 'reference':'43c583fc86b7d68de74a3c023297d17ef860ef0636a8f7ec21dd4bcdec902a2c',
 MOLECULES.name:'e87faab2d88c1b4eca7fc1d6cb616ce165332d02e8b36cec5b29cc7003b3dbd3'}
NREF=1401655;PRIMARY=658360;WIDTH=160
ARMS=('similarity','radial','projection','rotation','volume','permuted')
RESULT=WHERE/'weighted.npz'
def compile_kernel():
 compiler=os.environ.get('CXX')or shutil.which('g++')
 if not compiler and os.name=='nt':compiler=r'C:\rtools45\x86_64-w64-mingw32.static.posix\bin\g++.exe'
 if not compiler:raise RuntimeError('g++ is required')
 version=subprocess.run([compiler,'--version'],capture_output=True,text=True,check=True).stdout.splitlines()[0]
 code=dict(compiler=version,source=sha(CPP),include=sha(INCLUDE))
 key=hashlib.sha256(json.dumps(code,sort_keys=True).encode()).hexdigest()[:20]
 folder=TMP/key;folder.mkdir(parents=True,exist_ok=True)
 target=folder/('scores.dll'if os.name=='nt'else'scores.so')
 if not target.exists():
  tmp=target.with_name(str(os.getpid())+'_'+target.name)
  flags=['-O3','-std=c++17','-fopenmp','-ffp-contract=off','-shared','-static'if os.name=='nt'else'-fPIC']
  env=os.environ.copy();env.update(TMPDIR=str(folder),TEMP=str(folder),TMP=str(folder))
  env['PATH']=str(Path(compiler).parent)+os.pathsep+env['PATH']
  subprocess.run([compiler,*flags,str(CPP),'-o',str(tmp)],check=True,env=env)
  tmp.replace(target)
 handle=ct.CDLL(str(target))
 f=handle.alias_projection;f.argtypes=[ct.c_int]*4+[ct.c_void_p]*5;f.restype=ct.c_int
 code['library']=sha(target)
 return f,code
def project(f,index,query,bank):
 assert query.ndim==3 and query.shape[1:]==bank.shape[1:]==(5,256)
 assert query.dtype==bank.dtype==np.uint8
 assert index.dtype==np.int32 and index.shape[0]==len(query)
 assert (index>=-1).all()and index.max()<len(bank)
 assert all(v.flags.c_contiguous and v.ctypes.data%8==0 for v in (query,bank,index))
 y=np.empty((*index.shape,6),'f');diag=np.empty((len(query),10),'f')
 status=f(len(query),len(bank),index.shape[1],THREADS,*(v.ctypes.data for v in (index,query,bank,y,diag)))
 assert not status and np.isfinite(y).all()and np.isfinite(diag).all()
 assert not y[index<0].any()and (y>=0.).all()and np.all(y.sum(1)>0.)
 assert np.max(diag[:,:2])<5.e-7
 assert np.all(diag[:,6]<=diag[:,7]+1.e-6)
 return y,diag
def exact(x):
 b=np.unpackbits(x,axis=2).astype('i4')
 ret=np.zeros((len(x),)*2,'d')
 for j in range(5):
  q=b[:,j].astype('d')
  common=q@q.T
  sizes=q.sum(1)
  ret+=common/(sizes[:,None]+sizes-common).clip(min=1)
 return ret/5.
def reference(query,donor,matrix):
 from scipy.optimize import nnls
 score=exact(np.concatenate((donor,query[None]),axis=0))
 def kernel(u):return u*(.35+.65*u**2)
 similarity=score[:-1,-1];training=kernel(score[:-1,:-1]);np.fill_diagonal(training,1.)
 signal=kernel(similarity);signal-=.12*signal.max()
 np.testing.assert_allclose(matrix[:,0],similarity,atol=1.e-7)
 np.testing.assert_allclose(matrix[:,1],np.maximum(signal,0.)/1.30,atol=1.e-7)
 order=np.argsort(-similarity,kind='stable')
 perm=order.copy()
 for start in range(0,len(order),16):
  block=order[start:start+16];perm[block]=np.roll(block,-max(1,len(block)//2))
 for key,gram in enumerate((training,training[perm][:,perm])):
  # Independent exact nonnegative least squares formulation.
  a=np.linalg.cholesky(gram+.30*np.eye(len(donor)))
  target=np.linalg.solve(a,signal)
  x,error=nnls(a.T,target)
  np.testing.assert_allclose(x,matrix[:,key+2],atol=1.e-5,rtol=5.e-5)
  # Verify all selected volume gains by direct Schur complements.
  chosen=[];direct=np.zeros(len(donor))
  radial=np.maximum(signal,0.)/1.30
  for j in range(20):
   residual=np.diag(gram).copy()
   if chosen:
    m=gram[chosen]
    residual-=np.sum(m*np.linalg.solve(m[:,chosen],m),axis=0)
    residual[chosen]=0.
   score0=radial*radial*np.maximum(residual,0.)
   k=int(np.argmax(score0))
   if score0[k]<1.e-14:break
   direct[k]=np.sqrt(score0[k]/(j+1));chosen.append(k)
  np.testing.assert_allclose(matrix[:,key+4],direct,atol=1.e-6,rtol=2.e-6)
def fixture(f):
 rng=np.random.default_rng(64332)
 base=rng.integers(256,size=(260,5,256),dtype='u1')
 q=base[:9].copy()
 idx=np.stack([rng.choice(np.arange(9,len(base)),size=50,replace=False)for _ in q]).astype('i4')
 idx[3:,-4:]=-1
 y,d=project(f,idx,q,base)
 rows=np.array([3,1,3,8,0])
 t,diag=project(f,idx[rows],q[rows],base)
 np.testing.assert_array_equal(t,y[rows]);np.testing.assert_array_equal(diag,d[rows])
 for i in (0,3,8):
  use=idx[i]>=0;reference(q[i],base[idx[i,use]],y[i,use])
 log('verified numeric NNLS, sparse volume, matched controls, repeats')
def validate_inputs():
 assert sha(FILE)==PINS[FILE.name]and sha(MEASURED)==PINS['reference']and sha(MOLECULES)==PINS[MOLECULES.name]
 z=read(FILE,'representative','raw','blocks','fingerprint')
 ref=z['representative']
 assert digest(ref)=='4722a1b02d729bfcc6082392b2cee08ff26881b3a03d3985b25544b173cee22a'
 assert ref.shape==(N,WIDTH)and ref.max()<NREF
 q=read(MOLECULES,'fp')['fp'];assert q.shape==(N,5,256)
 return z,q
def library(z):
 data=np.empty((NREF,5,256),'u1')
 ref=np.load(MEASURED,mmap_mode='r')
 assert ref.shape==(PRIMARY,5,256)and ref.dtype==np.uint8
 data[:PRIMARY]=ref;del ref
 keys=z['raw'];pins=json.loads(str(z['blocks']))
 assert len(keys)==NREF-PRIMARY and np.all(np.diff(keys)>0)
 count=PRIMARY
 for first in np.unique(keys//8192)*8192:
  start,stop=np.searchsorted(keys,(first,first+8192))
  assert count==PRIMARY+start
  idx=keys[start:stop]-first
  path=BLOCKS/f'{first:07d}.npz'
  assert sha(path)==pins[path.name],path
  packet=read(path,'x','valid');assert packet['valid'][idx].all()
  data[PRIMARY+start:PRIMARY+stop]=packet['x'][idx]
  count=PRIMARY+stop
 assert count==NREF and digest(data)==str(z['fingerprint'])
 log('verified all',count,'training fingerprints')
 return data
def main():
 assert ON_CX3
 start=time.time()
 z,q=validate_inputs()
 f,source=compile_kernel();fixture(f)
 config=dict(inputs=PINS,implementation=source,code=sha(Path(__file__)),channels=ARMS,arms=6,slots=WIDTH)
 key=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
 data=library(z)
 rows=[];diagnostics=[]
 for first in range(0,N,768):
  sl=slice(first,min(first+768,N))
  path=TMP/key[:20]/f'projection{first}.npz';receipt=path.with_suffix('.json')
  if path.exists()and receipt.exists()and json.loads(receipt.read_text())==dict(configuration=key,sha=sha(path)):
   old=read(path);values,diag=old['weight'],old['diagnostic']
  else:
   values,diag=project(f,z['representative'][sl],q[sl],data)
   compressed(path,weight=values,diagnostic=diag)
   jwrite(receipt,dict(configuration=key,sha=sha(path)))
  rows.append(values);diagnostics.append(diag)
  if len(rows)%4==0:log('resolved chemistry',sl.stop,'elapsed',round(time.time()-start,1))
 weight=np.concatenate(rows);diag=np.concatenate(diagnostics)
 assert weight.shape==(N,WIDTH,len(ARMS))
 pick=np.array([0,18,823,17,8212,N-1,0])
 exact0,check=project(f,z['representative'][pick],q[pick],data)
 np.testing.assert_array_equal(exact0,weight[pick])
 np.testing.assert_array_equal(check,diag[pick])
 for i in pick[:3]:
  idx=z['representative'][i];live=idx>=0
  reference(q[i],data[idx[live]],weight[i,live])
 del data;gc.collect()
 path=compressed(RESULT,weight=weight,diagnostic=diag,channels=np.asarray(ARMS))
 done('alias_projection',[path],configuration=config,key=key,elapsed=time.time()-start,
   max_gap=float(diag[:,:2].max()),min_shift=float((diag[:,7]-diag[:,6]).min()),median_shift=float(np.median(diag[:,7]-diag[:,6])),
   rotated=int(diag[:,4].sum()),mean_drift=float(diag[:,5].mean()),median_nonzero=np.median((weight>0.).sum(1),axis=0).tolist(),
   queries=N,source_labels=0,identity='unique five-view profile closest appearances from the two registered banks')
 log('projection ready',path,time.time()-start)
if __name__=='__main__':
 if '--fixture'in sys.argv:
  z,q=validate_inputs();f,spec=compile_kernel();fixture(f)
 else:main()

