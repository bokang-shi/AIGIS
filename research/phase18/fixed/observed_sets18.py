"""Conditioned report-set log likelihood, exact marginals, small independent tests.

A query's measured counts enter the training likelihood only. Inference uses
a training-only cardinality distribution, never the query's reported counts.
The unreported class is an observation category, not a measured negative.
"""
from bench import *
from itertools import combinations
from pathlib import Path
from scipy.special import logsumexp
from functools import lru_cache
import ctypes as ct,subprocess,shutil
BASE=Path(os.environ['SCR'])/'fixed'if ON_CX3 else OUT
CPP=HERE/'observed_sets18.cpp'
@lru_cache(1)
def library():
 compiler=os.environ.get('CXX')or shutil.which('g++')
 if not compiler and os.name=='nt':compiler=r'C:\rtools45\x86_64-w64-mingw32.static.posix\bin\g++.exe'
 if not compiler:raise RuntimeError('load g++ before running observed sets')
 version=subprocess.run([compiler,'--version'],capture_output=True,text=True,check=True).stdout.splitlines()[0]
 key=hashlib.sha256((version+sha(CPP)).encode()).hexdigest()[:18]
 folder=BASE/'observed/native'/key;folder.mkdir(exist_ok=True,parents=True)
 libfile=folder/('sets.dll'if os.name=='nt'else'sets.so')
 if not libfile.exists():
  dest=folder/(str(os.getpid())+'_'+libfile.name)
  flags=['-O3','-std=c++17','-fopenmp','-ffp-contract=off','-shared','-static'if os.name=='nt'else'-fPIC']
  env=os.environ.copy();env.update(TMPDIR=str(folder),TEMP=str(folder),TMP=str(folder))
  env['PATH']=str(Path(compiler).parent)+os.pathsep+env['PATH']
  subprocess.run([compiler,*flags,str(CPP),'-o',str(dest)],check=True,env=env)
  try:dest.replace(libfile)
  except PermissionError:
   if not libfile.exists():raise
 module=ct.CDLL(str(libfile));api=module.observed_sets
 api.argtypes=[ct.c_int]*3+[ct.c_void_p]*5;api.restype=ct.c_int
 return api,dict(code=sha(CPP),compiler=version,runtime=sha(libfile))
def marginal(offset,counts,scores):
 offset=np.ascontiguousarray(offset,'i4')
 counts=np.ascontiguousarray(counts,'i4')
 scores=np.ascontiguousarray(scores,'d')
 rows=len(offset)-1;n=len(scores)
 assert counts.shape==(rows,2)and scores.shape==(n,2)
 assert offset[0]==0 and offset[-1]==n
 p=np.empty_like(scores);logz=np.empty(rows,'d')
 status=library()[0](rows,n,THREADS,*(x.ctypes.data for x in (offset,counts,scores,p,logz)))
 if status:raise ArithmeticError('invalid assignment normalization '+str(status))
 return p,logz
class Objective:
 def __init__(self,offset,y,weight,kind):
  assert kind in ('conditional','independent','unconditional','active')
  self.kind=kind
  self.start=np.ascontiguousarray(offset,'i4')
  self.observations=np.column_stack((y==1,y==-1)).astype('d')
  if kind=='active':self.observations[:,1]=0.
  self.counts=np.add.reduceat(self.observations,self.start[:-1],axis=0).astype('i4')
  self.left=self.counts.copy();self.left[:,1]=0
  self.right=self.counts.copy();self.right[:,0]=0
  self.history=[]
  assert self.start[-1]==len(y)==len(weight)
  assert np.min(np.diff(self.start))>0 and np.max(np.diff(self.start))<=72
  self.weight=np.asarray(weight,'d')[:,None]
 def fitted(self,scores):
  if self.kind in ('conditional','active'):
   z,normalizer=marginal(self.start,self.counts,scores)
  elif self.kind=='independent':
   z,z1=marginal(self.start,self.left,scores)
   y,z2=marginal(self.start,self.right,scores)
   z[:,1]=y[:,1];normalizer=z1+z2
  else:
   raw=np.column_stack((scores,np.zeros(len(scores))))
   total=logsumexp(raw,axis=1)
   z=np.exp(scores-total[:,None]);normalizer=np.add.reduceat(total,self.start[:-1])
  return z,normalizer
 def __call__(self,scores,dataset):
  assert scores.shape==self.observations.shape
  p,logz=self.fitted(scores)
  cost=logz-np.add.reduceat((scores*self.observations).sum(1),self.start[:-1])
  assert np.isfinite(cost).all()and cost.min()>-1.e-6
  self.history.append(float(np.average(cost,weights=self.weight[self.start[:-1],0])))
  grad=(p-self.observations)*self.weight
  # Exact diagonal for each class, including the exclusivity constraint.
  # The full cross-candidate Hessian is not required by the tree engine.
  hess=(p*(1.-p))*self.weight
  return grad,hess
def brute(x,a,w):
 found=[]
 for i in combinations(np.arange(len(x)),a):
  for j in combinations(np.setdiff1d(np.arange(len(x)),i),w):
   z=np.zeros_like(x);z[list(i),0]=1.;z[list(j),1]=1.
   found.append(z)
 state=np.stack(found);scores=(state*x[None]).sum((1,2))
 total=logsumexp(scores)
 return np.einsum('k,kji->ji',np.exp(scores-total),state),total
def checks():
 rng=np.random.default_rng(72341)
 records=[];jobs=[];ptr=[0];exact=[];normal=[]
 for n in range(1,9):
  for u in range(min(n+1,4)):
   for v in range(min(n-u+1,4)):
    x=rng.normal(size=(n,2))*rng.uniform(.3,3.)
    est,z=brute(x,u,v)
    records.append(x);jobs.append([u,v]);ptr.append(ptr[-1]+n);exact.append(est);normal.append(z)
 x=np.vstack(records);pred,val=marginal(ptr,jobs,x)
 np.testing.assert_allclose(pred,np.vstack(exact),atol=2.e-12,rtol=2.e-12)
 np.testing.assert_allclose(val,normal,atol=2.e-12,rtol=2.e-12)
 # Constants cannot change the order or assignment law at fixed counts.
 shift=np.array([3500.,-1300.])
 delta,value=marginal(ptr,jobs,x+shift)
 np.testing.assert_allclose(pred,delta,atol=3.e-12)
 np.testing.assert_allclose(value,val+np.array(jobs)@shift,atol=4.e-12)
 # Direct gradient and diagonal curvature test on multi-active, multi-weak
 # reports. The single and repeated-query routes are tested separately.
 y=np.array([1,-1,0,1,0,-1,1,1,0,0,-1,0],dtype='i1')
 t=rng.normal(size=(len(y),2));first=[0,6,12];step=1.e-5
 for mode in ('conditional','active','unconditional','independent'):
  model=Objective(first,y,np.ones(len(y)),mode)
  g,h=model(t,None)
  def loss(raw):return model.fitted(raw)[1].sum()-np.sum(raw*model.observations)
  for i,j in np.ndindex(t.shape):
   u=t.copy();u[i,j]+=step
   v=t.copy();v[i,j]-=step
   np.testing.assert_allclose(g[i,j],(loss(u)-loss(v))/(2*step),atol=2.e-8)
   np.testing.assert_allclose(h[i,j],(model(u,None)[0][i,j]-model(v,None)[0][i,j])/(2*step),atol=2.e-8)
 return dict(exhaustive=len(jobs),rows=len(x),max_probability_error=float(np.abs(pred-np.vstack(exact)).max()),
       max_normalization_error=float(np.abs(val-np.array(normal)).max()),derivatives=4*t.size)
if __name__=='__main__':print(checks())
