"""Empirical training cardinalities, exact posterior AP utility and optimal shortlist ordering."""
from bench import *
from itertools import combinations
from pathlib import Path
from scipy.special import logsumexp
from functools import lru_cache
import ctypes as ct,subprocess,shutil
BASE=Path(os.environ['SCR'])/'fixed'if ON_CX3 else OUT
CPP=HERE/'observed_ap18.cpp'
@lru_cache(1)
def library():
 compiler=os.environ.get('CXX')or shutil.which('g++')
 if not compiler and os.name=='nt':compiler=r'C:\rtools45\x86_64-w64-mingw32.static.posix\bin\g++.exe'
 if not compiler:raise RuntimeError('load g++ before running observed sets')
 version=subprocess.run([compiler,'--version'],capture_output=True,text=True,check=True).stdout.splitlines()[0]
 key=hashlib.sha256((version+sha(CPP)).encode()).hexdigest()[:18]
 folder=BASE/'observed/native'/key;folder.mkdir(exist_ok=True,parents=True)
 libfile=folder/('ap.dll'if os.name=='nt'else'ap.so')
 if not libfile.exists():
  dest=folder/(str(os.getpid())+'_'+libfile.name)
  flags=['-O3','-std=c++17','-fopenmp','-ffp-contract=off','-shared','-static'if os.name=='nt'else'-fPIC']
  env=os.environ.copy();env.update(TMPDIR=str(folder),TEMP=str(folder),TMP=str(folder))
  env['PATH']=str(Path(compiler).parent)+os.pathsep+env['PATH']
  subprocess.run([compiler,*flags,str(CPP),'-o',str(dest)],check=True,env=env)
  try:dest.replace(libfile)
  except PermissionError:
   if not libfile.exists():raise
 module=ct.CDLL(str(libfile));api=module.joint_moments
 api.argtypes=[ct.c_int]*7+[ct.c_void_p]*9;api.restype=ct.c_int
 return api,dict(code=sha(CPP),compiler=version,runtime=sha(libfile))
from itertools import permutations
def prior(counts):
 # Empirical prior over reports represented in the candidate list. The
 # denominator is the number of measured actives in the list. Missed
 # nominations still count against the full AP in the external scorer.
 counts=np.asarray(counts)
 assert counts.dtype.kind in 'iu'and counts.shape[1]==3
 a,w,n=counts.T
 assert a.min()>=0 and w.min()>=0 and n.min()>0 and (a+w).max()<=12
 shape=(int(a.max())+1,int(w.max())+1)
 prob=np.zeros(shape,'d');ap=np.zeros_like(prob)
 prob[a,w]=n/n.sum()
 mask=a>0
 ap[a[mask],w[mask]]=n[mask]/n[mask].sum()/a[mask]
 assert abs(prob.sum()-1.)<1.e-10
 assert abs((ap*np.arange(len(ap))[:,None]).sum()-1.)<1.e-10
 return prob,ap
def moments(raw,ids,counts,*,independent=False,width=12,k=10):
 valid=ids>=0;n=len(raw)
 i,j=np.where(valid);offset=np.r_[0,np.cumsum(valid.sum(1))].astype('i4')
 assert raw.shape==(*ids.shape,2)and k<=width<=12 and valid.sum(1).min()>=width
 assert len(ids)>0 and np.all(valid.sum(1)<=72)
 prob,ap=prior(counts);a,w=prob.shape
 assert valid.sum(1).min()>=np.sum(counts[:,:2],axis=1).max()
 x=np.ascontiguousarray(raw[i,j],dtype='d')
 p=np.empty((len(x),3),'d')
 slot=np.empty((n,width),'i4');mom=np.empty((n,width,width),'d')
 order=np.empty((n,k),'i4');obj=np.empty((n,2),'d')
 status=library()[0](n,THREADS,width,k,a-1,w-1,int(independent),
    *(t.ctypes.data for t in (offset,prob,ap,x,p,slot,mom,order,obj)))
 if status:raise ArithmeticError('assignment posterior normalization '+str(status))
 rr=np.arange(n)[:,None]
 positions=j[offset[:-1,None]+slot]
 loc=take(positions,order)
 post=np.zeros((*ids.shape,3),'d');post[i,j]=p
 np.testing.assert_allclose(post[:,:,2].sum(1),1.,atol=1.e-10)
 np.testing.assert_allclose(take(post[:,:,2],positions),np.diagonal(mom,axis1=1,axis2=2),atol=1.e-10)
 np.testing.assert_allclose(mom,mom.transpose(0,2,1),atol=1.e-10)
 assert np.all((obj[:,1]+1.e-10>=obj[:,0])&(obj[:,1]<=1.+1.e-9))and np.all(ids[rr,loc]>=0)
 return dict(post=post,short=positions,indices=order,loc=loc,moment=mom,utility=obj)
def brute(raw,counts,independent,k):
 n=len(raw);prob,ap=prior(counts);p=np.zeros((n,3))
 both=np.zeros((n,n))
 for a,w,tally in counts:
  state=[]
  for first in combinations(range(n),a):
   valid=range(n)if independent else np.setdiff1d(np.arange(n),first)
   for second in combinations(valid,w):
    m=np.zeros((n,2));m[list(first),0]=1.;m[list(second),1]=1.
    state.append(m)
  state=np.stack(state);s=(state*raw[None]).sum((1,2))
  mass=np.exp(s-logsumexp(s));view=np.einsum('k,kji->ji',mass,state)
  p[:,:2]+=prob[a,w]*view
  p[:,2]+=ap[a,w]*view[:,0]
  both+=ap[a,w]*np.einsum('k,kj,ki->ji',mass,state[:,:,0],state[:,:,0])
 def utility(order):
  return sum(sum(both[j,t]for t in order[:i+1])/(i+1)for i,j in enumerate(order))
 best=max(utility(order)for order in permutations(range(n),k))
 return p,both,best,utility
def checks():
 rng=np.random.default_rng(319)
 err=0.;uerr=0.;batches=0
 for independent in (False,True):
  for n in (4,5,6,7):
   counts=np.array([[0,1,17],[2,1,23],[1,0,48],[1,1,31],[1,3,4],[3,0,8]])
   k=3;raw=rng.normal(size=(4,n,2))*rng.uniform(.35,4.)
   ids=np.tile(np.arange(n),(len(raw),1))
   packet=moments(raw,ids,counts,independent=independent,width=n,k=k)
   test=moments(raw[::-1]+np.array([[375.,-500.]]),ids,counts,independent=independent,width=n,k=k)
   np.testing.assert_array_equal(test['loc'][::-1],packet['loc'])
   np.testing.assert_allclose(test['post'][::-1],packet['post'],atol=1.e-12)
   for i in range(len(raw)):
    p,both,expected,utility=brute(raw[i],counts,independent,k)
    j=packet['short'][i];obs=packet['loc'][i]
    uerr=max(uerr,float(abs(utility(obs)-expected)))
    err=max(err,np.max(abs(p-packet['post'][i])),np.max(abs(both[j[:,None],j]-packet['moment'][i])))
    np.testing.assert_allclose(packet['utility'][i],[utility(j[:k]),expected],rtol=1.e-12,atol=1.e-12)
    batches+=1
 assert err<2.e-12 and uerr<2.e-12
 return dict(batches=batches,error=float(err),utility=uerr)
if __name__=='__main__':print(checks())

