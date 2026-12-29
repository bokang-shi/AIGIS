"""Regress molecular effects within both ligand and protein opportunity."""
from types import SimpleNamespace as NS
from concurrent.futures import ThreadPoolExecutor
import os,sys,subprocess,tempfile,time
import ctypes
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_solve,cho_factor,cholesky
from scipy.linalg.lapack import dtrtri
from scipy.sparse.csgraph import connected_components
import cycle_register20 as roster
from cycle_register20 import c,frame,source
from cycle_source20 import solver
FILES=roster.FILES+('CYCLE_LOSS.md','cycle_ops20.cpp','cycle_solver20.py')
LAMBDA=3.
TOL=2.e-7
LIMIT=350

def library():
    temp=tempfile.TemporaryDirectory(prefix='cycle_',dir=os.environ.get('TMPDIR'))
    target=Path(temp.name)/'operator.so'
    args=['g++','-fopenmp','-shared','-fPIC','-march=native','-ffp-contract=off','-O3','-std=c++17']
    subprocess.run([*args,str(c.HERE/'cycle_ops20.cpp'),'-o',str(target)],check=True)
    lib=ctypes.CDLL(str(target))
    lib.cycle20.argtypes=[ctypes.c_int]*4+[ctypes.c_void_p]*5
    lib.cycle20.restype=None
    return NS(tmp=temp,lib=lib,cmd=args,compiler=subprocess.check_output(['g++','--version']).decode().splitlines()[0])

def design(m):
    keep=np.bincount(m.q)[m.q]>1
    rows=np.flatnonzero(keep)
    selected=rows[np.argsort(m.t[rows],kind='stable')]
    ligand,q,qn=np.unique(m.q[selected],return_inverse=True,return_counts=True)
    proteins,t,tn=np.unique(m.t[selected],return_inverse=True,return_counts=True)
    if qn.min()<2 or tn.min()<1:raise ValueError('empty observation or singleton')
    return NS(ligand=ligand,protein=proteins,rows=selected,q=q.ravel().astype('i4'),t=t.ravel().astype('i4'),
             qn=qn.astype('d'),tn=tn.astype('d'),y=m.y[selected].astype('d'))

class Residual:
    def __init__(self,s):
        self.s=s
        o=sp.csr_matrix((np.ones(len(s.q),'d'),(s.q,s.t)),shape=(len(s.qn),len(s.tn)))
        if o.nnz!=len(s.q):raise ArithmeticError('repeated measurement')
        a=o.T@sp.diags(1./s.qn)@o
        components,key=connected_components(a,directed=False)
        self.reference=np.unique(key,return_index=True)[1]
        self.use=np.setdiff1d(np.arange(len(s.tn)),self.reference)
        z=np.diag(s.tn)-a.toarray()
        np.testing.assert_allclose(z.sum(0),0,atol=1.e-7,rtol=0)
        self.lu=cho_factor(z[np.ix_(self.use,self.use)],lower=True,check_finite=False)
        self.dim=len(s.q)-len(s.qn)-len(s.tn)+components
        if self.dim<=0:raise ArithmeticError('empty cycle space')
    def partial(self,val):
        s=self.s
        return val-(np.bincount(s.q,weights=val)/s.qn)[s.q]
    def __call__(self,val):
        u=self.partial(val)
        s=self.s;rhs=np.bincount(s.t,weights=u)
        b=np.zeros(len(s.tn))
        b[self.use]=cho_solve(self.lu,rhs[self.use],check_finite=False)
        return self.partial(u-b[s.t])
    def verify(self):
        s=self.s;gen=np.random.default_rng(8729)
        r=self(s.y)
        noise=gen.normal(size=len(s.qn))[s.q]+gen.normal(size=len(s.tn))[s.t]
        altered=self(s.y+noise)
        errors=[float(abs(np.bincount(s.q,weights=r)).max()),float(abs(np.bincount(s.t,weights=r)).max()),
                float(abs(r-self(r)).max()),float(abs(r-altered).max())]
        if not np.isfinite(r).all()or max(errors)>1.e-6:raise ArithmeticError(('additive effect',errors))
        return dict(maximum=max(errors),norm=solver.norm(r),dimension=self.dim,components=len(self.reference))

class Solve:
    def __init__(self,program,engine,s,x):
        self.code=program;self.e=engine;self.s=s;self.X=np.ascontiguousarray(x,'d')
        self.nt=len(s.tn);self.p=x.shape[1]
        self.P=Residual(s);self.check=self.P.verify()
        self.ptr=np.r_[0,s.tn.cumsum()].astype('i4')
        if self.ptr[-1]!=len(s.y)or self.X.shape[0]!=len(s.qn):raise ValueError('incidence matrix')
        c.eq(s.t,np.repeat(np.arange(self.nt),np.diff(self.ptr)))
        self.J=np.empty((self.nt,self.p,self.p),'d')
        eye=np.eye(self.p)
        def prep(j):
            idx=s.q[self.ptr[j]:self.ptr[j+1]]
            n=s.qn[idx]
            w=1.-1./n
            x=self.X[idx]
            mean=x.T@w/w.sum()
            z=(x-mean)*np.sqrt(w)[:,None]
            lo=cholesky(z.T@z+LAMBDA*eye,lower=True,check_finite=False)
            inv,info=dtrtri(lo,lower=1,overwrite_c=1)
            if info:raise ArithmeticError(('inverse',j))
            self.J[j]=inv
        with c.threadpool_limits(1,user_api='blas'):
            with ThreadPoolExecutor(max_workers=engine.threads)as pool:
                list(pool.map(prep,range(self.nt)))
    def op(self,x,adjoint=False):
        doses,names=(len(self.s.q),),(self.nt,self.p)
        if x.shape!=(doses if adjoint else names):raise ValueError('operator shape')
        out=np.empty(names if adjoint else doses,'d')
        coef=np.ascontiguousarray(x,'d')
        self.code.lib.cycle20(self.e.threads,self.nt,self.p,int(adjoint),
             source.pointer(self.ptr,'i4'),source.pointer(self.s.q,'i4'),source.pointer(self.X,'d'),
             source.pointer(coef,'d'),source.pointer(out,'d'))
        return out
    def normal(self,x):
        return self.op(self.P(self.op(x)),True)+LAMBDA*x
    def fit(self,response):
        t=time.perf_counter()
        s=self.s
        if response.shape!=s.y.shape:raise ValueError('response order')
        right=self.op(self.P(response.astype('d')),True)
        def pre(x):return self.e.multiply(self.J,x)
        def back(x):return self.e.multiply(self.J,x,True)
        r=pre(right);d=r.copy();z=np.zeros_like(d)
        g=float(np.sum(r*r))
        if g<1.e-14:raise ArithmeticError('empty gradient')
        initial=g
        for step in range(1,LIMIT+1):
            a=pre(self.normal(back(d)))
            denom=float(np.sum(d*a))
            if not denom>0:raise ArithmeticError('normal matrix')
            move=g/denom;z+=move*d;r-=move*a
            n=float(np.sum(r*r));ratio=np.sqrt(n/initial)
            if ratio<TOL:break
            d=r+(n/g)*d;g=n
        out=back(z)
        gap=solver.norm(self.normal(out)-right)/solver.norm(right)
        if not(ratio<TOL and gap<7.e-6):raise ArithmeticError(('convergence',step,ratio,gap))
        return out,dict(steps=step,ratio=float(ratio),equations=float(gap),seconds=round(time.perf_counter()-t,3))
def fixture(code,engine):
    rng=np.random.default_rng(811739)
    n,p,h=32,15,10
    idx,t=np.nonzero(rng.random(size=(n,h))<.5)
    y=rng.integers(0,2,size=len(t),dtype='i1')
    s=design(NS(q=idx,t=t,y=y));x=rng.normal(size=(len(s.qn),p))
    model=Solve(code,engine,s,x)
    dummy=np.column_stack((np.eye(len(s.qn))[s.q],np.eye(len(s.tn))[s.t]))
    hq=np.eye(len(s.q))-dummy@np.linalg.pinv(dummy)
    probe=rng.normal(size=len(s.q))
    error=float(abs(hq@probe-model.P(probe)).max())
    if error>1.e-10:raise ArithmeticError('nuisance')
    Z=(np.eye(len(s.tn))[s.t,:,None]*x[s.q,None,:]).reshape(len(s.q),-1)
    candidate=rng.normal(size=(len(s.tn),p))
    np.testing.assert_allclose(model.op(candidate),Z@candidate.ravel(),rtol=1.e-12,atol=1.e-12)
    np.testing.assert_allclose(model.op(probe,True).ravel(),Z.T@probe,rtol=1.e-12,atol=1.e-12)
    ref=np.linalg.solve(Z.T@hq@Z+LAMBDA*np.eye(Z.shape[1]),Z.T@hq@s.y)
    fitted,diagnostic=model.fit(s.y)
    e=float(abs(fitted.ravel()-ref).max())
    if e>4.e-6:raise ArithmeticError(('fit replay',e))
    return dict(projection=error,regression=e,residual=diagnostic['equations'],iterations=diagnostic['steps'])
