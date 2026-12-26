"""Immutable material and directory declarations for historical transfer."""
from bench import *
import gc
PANEL=(RUN/'inputs/evaluation'if ON_CX3 else OUT.parent/'evaluation')/'supported_late.npz'
SOURCE=(RUN/'inputs/fixed'if ON_CX3 else OUT/'series')/'series18.npz'
CUTS=(RUN/'inputs/fixed'if ON_CX3 else OUT/'direction')/'scope18.npz'
FP=Path(os.environ['WORK'])/'phase17/input/measured.npy'if ON_CX3 else R16/'molecular/packed.npy'
SERIES=OUT/'series';PERSIST=MODELS/'series'
TEMP=(Path(os.environ['SCR'])/'fixed' if ON_CX3 else OUT)/'series/work'
MODEL=PERSIST/'index'
HISTORICAL=237348;FRESH=45119;UNION=HISTORICAL+FRESH
LABELS=('stereo','features','core')
PINS={'series18.npz':'6ae5cb1cc8213cdbceb12f9167f59244c2347fb24829b6e13981215dc8a335c5',
 'scope18.npz':'d75cd7ff9e9bfc70340b5d3f25b6de960d4f02f839a2eb148bae0c370d5bf067',
 'supported_late.npz':'4e92b86890e8135c536a9825b56b70347109680e5c1ed06d2693f9f527f077fc',
 'fingerprints':'43c583fc86b7d68de74a3c023297d17ef860ef0636a8f7ec21dd4bcdec902a2c'}
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).view('u1')).hexdigest()
def check_material():
 for x in (SOURCE,CUTS,PANEL):assert sha(x)==PINS[x.name],x
 assert sha(FP)==PINS['fingerprints']
def compressed(path,**kw):
 atomic(path,lambda f:np.savez_compressed(f,**kw))
 with np.load(path,allow_pickle=False)as z:
  for k in kw:np.testing.assert_array_equal(kw[k],z[k])
 return path
def vectors(z):
 # Query structures are the only panel fields used by this loader.
 a=np.load(FP,mmap_mode='r')
 recipient=read(PANEL,'five')['five']
 assert a.shape==(658360,5,256)and recipient.shape==(FRESH,5,256)
 x=np.empty((UNION,5,256),'u1')
 for first in range(0,HISTORICAL,4096):
  sl=slice(first,min(first+4096,HISTORICAL))
  x[sl]=a[z['broad_index'][sl]]
 x[HISTORICAL:]=recipient
 return x

