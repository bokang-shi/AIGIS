"""A receptor-local chemistry kernel for independent queries, with exposure controls."""
import os,tempfile,subprocess,ctypes
import numpy as np
import admit20 as c
import curve20 as cv
from pathlib import Path

WIDTH=12
KERNELS=('observed','reversed','independent')
FIELDS=tuple(cv.R[:11])+('leverage','absolute','first','norm2')
FILES=tuple(cv.CONFIG)+('dual20.cpp','dual20.py','DUAL.md')
ROOT=c.STORE/'dual_A'
CACHE=c.CACHE/'dual_A'

class Carrier:
    """A bound scanner supplies unique historical molecules and signed response roles."""
    def __init__(self,scanner):
        self.obj=scanner.obj
        self.z=scanner.z
        self.cnt=scanner.cnt
        self.directory=tempfile.TemporaryDirectory(prefix='dual20_',dir=os.environ.get('TMPDIR'))
        lib=Path(self.directory.name)/'dual.so'
        args=['g++','-O3','-std=c++17','-fPIC','-shared','-fopenmp','-march=native','-ffp-contract=off']
        self.toolchain=dict(compiler=subprocess.check_output(['g++','--version']).decode().splitlines()[0],flags=args)
        subprocess.run([*args,str(c.HERE/'dual20.cpp'),'-o',str(lib)],check=True)
        self.lib=ctypes.CDLL(str(lib))
        self.lib.dual20.restype=ctypes.c_int
        assert self.obj.code.max()<2048 and self.z.shape==(len(self.obj.ptr)-1,5,256)
    def project(self,fp,threads=1,sample=False):
        if fp.dtype!=np.uint8 or fp.ndim!=3 or fp.shape[1:]!=(5,256)or not len(fp):
            raise ValueError('Expected packed fingerprints')
        if not isinstance(threads,int)or not 1<=threads<=64:raise ValueError('threads')
        d=self.obj
        n=len(fp);m=d.support.shape[1]
        y=np.empty((n,m,len(KERNELS),len(FIELDS)),'f')
        witnesses=np.empty((n,m,WIDTH),'i4')if sample else None
        fp=np.require(fp,dtype='u1',requirements=['C','A'])
        pairs=((fp,'u1'),(self.z,'u1'),(self.cnt,'i2'),(d.ptr,'i4'),(d.target,'i2'),(d.code,'u2'),(d.support,'i4'),(y,'f'))
        p=cv.pointer(witnesses,'i4')if sample else ctypes.c_void_p()
        err=self.lib.dual20(len(self.z),n,m,threads,*(cv.pointer(a,t)for a,t in pairs),p)
        if err or not np.isfinite(y).all():raise ArithmeticError(('dual',err))
        return (y,witnesses)if sample else y

def sims(all_fp,x):
    """Moderately sized test bins, independently computed NumPy reference."""
    z=np.unpackbits(all_fp,axis=2).sum(2).astype('f8')
    q=np.unpackbits(x,axis=1).sum(1).astype('f8')
    overlap=np.unpackbits(all_fp&x[None],axis=2).sum(2).astype('f8')
    v=overlap/np.maximum(1.,z+q[None]-overlap)
    total=2.*v[:,0]
    for j in range(1,5):total+=v[:,j]
    return total
def reference(query,bank,code):
    """Direct dense inverse compared with the compiled two triangular solves."""
    n=len(bank)
    if not n:return np.zeros((len(KERNELS),len(FIELDS)))
    k=lambda x:.55*x**2+.45*x**5
    v=k(sims(bank,query)/6.)
    gram=k(np.stack([sims(bank,x)for x in bank])/6.)
    np.fill_diagonal(gram,1.)
    base=np.outer(v,v);sd=np.maximum(0.,1.-v*v)**.5
    factor=np.outer(sd,sd)
    residual=(gram-base)/np.where(factor>1.e-13,factor,1.)
    residual[factor<=1.e-13]=0.;np.fill_diagonal(residual,1.)
    modes=[gram,base+residual[::-1,::-1]*factor,base+np.diag(sd**2)]
    annotation=((code[:,None]>>np.arange(11))&1).astype('f8')
    result=[]
    for a in modes:
        z=a+.12*np.eye(n)
        x=np.linalg.solve(z,v)
        assert np.max(abs(z@x-v))<1.e-9
        result.append(np.r_[annotation.T@x,v@x,np.abs(x).sum(),x[0],x@x])
    return np.stack(result)
def check(model,fp):
    y,w=model.project(fp[:3],c.THREADS,True)
    a,b=model.project(fp[[2,1,2]],1,True)
    c.eq(a,y[[2,1,2]]);c.eq(b,w[[2,1,2]])
    c.eq(model.project(fp[:1]),y[:1])
    d=model.obj
    rng=np.random.default_rng(138426)
    targets=np.union1d(rng.choice(len(d.support[0]),size=32,replace=False),
                       np.argsort(d.support[0])[[-2,-1,0,1]])
    rows=np.repeat(np.arange(len(model.z),dtype='i4'),np.diff(d.ptr))
    error=[]
    for t in targets:
        ix=np.flatnonzero(d.target==t)
        for j in range(3):
            sim=sims(model.z[rows[ix]],fp[j])
            bucket=np.floor(sim*(65535./6.)+.5)
            best=np.lexsort((-rows[ix],-bucket))[:WIDTH]
            actors=rows[ix[best]]
            c.eq(w[j,t,:len(actors)],actors)
            c.eq(w[j,t,len(actors):],-1)
            ref=reference(fp[j],model.z[actors],d.code[ix[best]])
            error.append(np.max(abs(y[j,t]-ref)))
    assert max(error)<2.e-6
    return dict(test=c.sig(y),ids=c.sig(w),sets=len(error),max_error=max(error),
           eligible=np.sum(d.support[0]>0),ample=np.sum(d.support[0]>=WIDTH))
def bind():
    p=cv.inputs()
    sc=cv.Scanner()
    obj=sc.bind(p,cv.bank(p['address']),c.THREADS)
    return Carrier(sc),p,obj.stats
