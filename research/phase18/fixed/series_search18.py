"""Portable OpenMP search with an independent tiny exact numerical check."""
from series_paths18 import *
import ctypes as ct, subprocess,shutil
from scipy.sparse import csr_matrix
from functools import lru_cache
CPP=HERE/'series_neighbors.cpp'
@lru_cache(1)
def native():
 compiler=os.environ.get('CXX')or shutil.which('g++')
 if not compiler and os.name=='nt':compiler=r'C:\rtools45\x86_64-w64-mingw32.static.posix\bin\g++.exe'
 if not compiler:raise RuntimeError('g++ must be loaded before running this job')
 version=subprocess.run([compiler,'--version'],capture_output=True,text=True,check=True).stdout.splitlines()[0]
 key=hashlib.sha256((version+sha(CPP)).encode()).hexdigest()[:18]
 folder=TEMP/'native'/key;folder.mkdir(exist_ok=True,parents=True)
 libfile=folder/('series.dll'if os.name=='nt'else'series.so')
 if not libfile.exists():
  dest=folder/(str(os.getpid())+'_'+libfile.name)
  flags=['-O3','-std=c++17','-fopenmp','-ffp-contract=off','-shared','-static'if os.name=='nt'else'-fPIC']
  env=os.environ.copy();env.update(TMPDIR=str(folder),TEMP=str(folder),TMP=str(folder))
  env['PATH']=str(Path(compiler).parent)+os.pathsep+env['PATH']
  subprocess.run([compiler,*flags,str(CPP),'-o',str(dest)],check=True,env=env)
  try:dest.replace(libfile)
  except PermissionError:
   if not libfile.exists():raise
 lib=ct.CDLL(str(libfile))
 for name,count in [('series_binary',6),('series_sparse',9)]:
  f=getattr(lib,name)
  f.argtypes=[ct.c_int]*4+[ct.c_void_p]*count
  f.restype=ct.c_int
 return lib,dict(code=sha(CPP),compiler=version,runtime=sha(libfile))
def indices(m):
 a=np.ascontiguousarray(m.indices,dtype='i4')
 b=np.ascontiguousarray(m.indptr,dtype='i4')
 n,p=m.shape
 if m.nnz>=2**31 or a.min(initial=0)<0 or a.max(initial=0)>=p or not m.has_canonical_format:raise ValueError('sparse term index')
 if b.shape!=(n+1,)or b[0]!=0 or b[-1]!=len(a)or np.any(np.diff(b)<0):raise ValueError('sparse term offsets')
 return b,a,np.ascontiguousarray(m.data,dtype='f')
def out_check(ids,values,nr):
 assert np.isfinite(values).all()and values.min()>=0 and values.max()<=1.00001
 assert ids.min()>=-1 and ids.max()<nr and np.all(np.diff(values,axis=-1)<=0.)
 assert np.all(values[ids<0]==0)
 return ids,values
def binary(q,d,nq,nd,k):
 assert (q.shape,d.shape)==((len(q),5,256),(len(d),5,256))
 assert (nq.shape,nd.shape)==((len(q),5),(len(d),5))
 for a,kind in zip((q,d,nq,nd),('u1','u1','u2','u2')):
  assert a.dtype==np.dtype(kind)and a.flags.c_contiguous and a.ctypes.data%8==0
 ids=np.empty((len(q),2,k),'i4');values=np.empty_like(ids,dtype='f')
 status=native()[0].series_binary(len(q),len(d),k,THREADS,*(x.ctypes.data for x in (q,d,nq,nd,ids,values)))
 if status:raise RuntimeError('binary search failed '+str(status))
 return out_check(ids,values,len(d))
def sparse(q,d,k):
 if q.shape[1]!=d.shape[1]:raise ValueError('different donor vocabulary')
 q=q.tocsr();q.eliminate_zeros();q.sort_indices()
 dic=d.T.tocsr();dic.eliminate_zeros();dic.sort_indices()
 mass=np.ascontiguousarray(d.sum(1).A1,'f')
 ids=np.empty((q.shape[0],k),'i4');values=np.empty_like(ids,dtype='f')
 params=(*indices(q),*indices(dic),mass,ids,values)
 assert np.all(params[2]>0)and np.all(params[5]>0)
 assert np.isfinite(params[2]).all()and np.isfinite(params[5]).all()
 status=native()[0].series_sparse(q.shape[0],d.shape[0],k,THREADS,*(x.ctypes.data for x in params))
 if status:raise RuntimeError('sparse search failed '+str(status))
 return out_check(ids,values,d.shape[0])
def scalar_binary(q,d,width):
 pop=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(1).astype('u1')
 req=pop[q].sum(2).astype('u2');base=pop[d].sum(2).astype('u2')
 ii,v=binary(q,d,req,base,width)
 for j in range(len(q)):
  numerator=2*pop[d&q[j]].sum(2)
  x=(numerator/(req[j]+base).clip(1)).astype('f')
  mean=x.sum(1)*np.float32(.2)
  for arm,raw in enumerate((mean,.52*x[:,0]+.23*x.max(1)+.25*mean)):
   keep=np.argsort(-raw,kind='stable')[:width]
   np.testing.assert_array_equal(ii[j,arm],keep)
   np.testing.assert_allclose(v[j,arm],raw[keep],atol=1.e-6)
def probe():
 rng=np.random.default_rng(671493)
 q=rng.integers(0,256,(29,5,256),dtype='u1')
 d=rng.integers(0,256,(133,5,256),dtype='u1')
 d[:4]=q[0]
 scalar_binary(q,d,27)
 x=rng.integers(0,18,(126,375)).astype('f')
 x[x>3]=0;x[0]=0;x[42]=x[55]
 ii,v=sparse(csr_matrix(x[:23]),csr_matrix(x[23:]),17)
 for j in range(23):
  a=x[j];r=x[23:]
  common=np.minimum(a[None,:],r).sum(1)
  exact=.77*(2*common/(a.sum()+r.sum(1)).clip(1))+.23*(common/max(1.,a.sum()))
  keep=np.argsort(-exact,kind='stable')[:17]
  np.testing.assert_allclose(v[j],exact[keep],atol=1.e-6)
  np.testing.assert_array_equal(ii[j],np.where(exact[keep]>0,keep,-1))
 log('verified both native searches including ties and absent terms',native()[1])
if __name__=='__main__':probe()

