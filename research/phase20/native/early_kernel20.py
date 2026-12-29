"""Molecule-only kernels on the independently screened earlier historical bank.

The implementation loads signed solver code shared with the later study, but
no subsequent clock's fitted parameters, historical census or candidate lists.
"""
from pathlib import Path
import hashlib
import sys
import os
from types import SimpleNamespace as NS

import numpy as np
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

EARLY='e3abb731e0a04ef97f0dc4a5dfc46b5d07ad1b909ca28f30cc770a5cd471d1cb'
SOLVERS='14d443fa42f9d1fe4f0580b447886362e96df9895c0bc362dcd2571ae2e01b37'
REGISTERED='2e7a65ffc200f18bbc5ab08940b9d1b7ba72785ec1feb71b88d1df003b1ba313'
SIZE=794027
TARGETS=2117
PROFILES=('direct','reverse','independent','protein','scrambled','panel',
          'consensus','relocated','moved','signed_null','exposure','conditional')
SEED=2801331
WIDTH=215


def sha(path):
    with Path(path).open('rb')as fd:
        return hashlib.file_digest(fd,'sha256').hexdigest()


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def ready():
    """Cross-check both source releases before using a single shared library."""
    require(__debug__,'Assertions required')
    base=Path(os.environ['XX'])/'releases'
    def bundle(key):
        location=(base/key[:16]).resolve(strict=True)
        manifest=location/'SHA256SUMS'
        require(sha(manifest)==key,'Unverified source manifest')
        for row in manifest.read_text().splitlines():
            digest,name=row.split('  ',1)
            f=(location/name).resolve(strict=True)
            require(f.is_relative_to(location) and sha(f)==digest,'Corrupt implementation')
        return location
    original=bundle(EARLY)
    solver=bundle(SOLVERS)
    for key in ('curve20.py','admit20.py','excess20.cpp'):
        require(sha(solver/'admission'/key)==sha(original/'admission'/key),'Different historical contract')
    first=original/'native'
    second=solver/'admission'
    # The shared scanner must compile the ligand kernel from the solver release.
    # Verify the legacy common files above before registering this search path.
    sys.path.insert(0,str(second))
    import admit20 as shared
    import curve20 as scanner
    require(shared.HERE.resolve()==second and Path(scanner.__file__).resolve().parent==second,
            'Isolate the verified admission solver root')
    sys.path.insert(0,str(first))
    import earlier_live20 as historical
    sys.path.insert(0,str(second))
    import dual_train20 as training
    import dual20 as d
    import wave20 as w
    import dual_graph20 as g
    require(Path(historical.__file__).resolve().parent==first and
        all(Path(m.__file__).resolve().parent==second for m in (training,d,w,g)),
        'Use an isolated Python process')
    require(historical.c is d.c and historical.census is d.cv and
            historical.c.S==TARGETS and d.WIDTH==12 and w.COUNT==24 and
            tuple(g.ARMS)==('union','null_union','biology','matched','panel') and
            all(training.ARMS[name][1]in g.ARMS+('',)for name in PROFILES),
            'Unexpected input or output dimensions')
    return NS(original=historical,d=d,g=g,w=w,train=training,c=historical.c)


def panel(worker,engine):
    """Earlier coverage only. CP and W give measured exposure. All includes B."""
    obj=worker.info
    require(len(obj.ptr)==SIZE+1 and len(obj.target)==1428889 and
            obj.support.shape==(12,TARGETS),'Wrong bank')
    n=np.diff(obj.ptr)
    require((n>0).all(),'Zero historical panel')
    all_support,signed=obj.support[:2].astype('i8')
    recorded=(obj.code&(1<<1))>0
    require(int(recorded.sum())==int(signed.sum()),'Measurement support mismatch')
    weight=np.repeat(1./np.sqrt(n),n).astype('f')
    def cosine(mask):
        a=csr_matrix((np.where(mask,weight,0.),obj.target,obj.ptr),copy=True,shape=(SIZE,TARGETS))
        a.sum_duplicates()
        require(a.nnz==len(weight),'Nonunique historical profile')
        a.eliminate_zeros()
        norms=np.asarray(a.power(2).sum(0)).ravel()
        result=(a.T@a).toarray()/np.sqrt((1.25+norms[:,None])*(1.25+norms[None,:]))
        np.fill_diagonal(result,0.)
        require(np.isfinite(result).all(),'Nonfinite coverage')
        return result.astype('f')
    hm={1:cosine(recorded),5:cosine(np.ones(len(weight),bool))}
    # Match coverage bins and split receptors with and without measured evidence.
    # True activations and response sizes of development queries never enter.
    rank=2*np.floor(np.log2(1+all_support)).astype('i4')+(signed>0)
    u=np.log1p(all_support)+.38*np.log1p(signed)
    assigned=engine.d.cv.shift(rank,u,np.random.default_rng(873129))
    reserve=engine.d.cv.shift(rank,np.log1p(signed),np.random.default_rng(719871))
    require(np.count_nonzero(assigned!=np.arange(TARGETS))>=.90*TARGETS,
            'Insufficient coverage-matched control')
    p=dict(eligible=worker.eligible,assay=hm,raw=worker.info.support[[4,5,6,7,8,1,2,0]].T,
           placement=assigned,alternative=reserve)
    bank,report=engine.w.kernels(p)
    # Preserve the unmodified scanner after sparse coexposure reductions.
    require(worker.info.stats['assignment']==engine.c.sig(worker.info.code)and
            worker.info.stats['support']==engine.c.sig(worker.info.support),
            'Historical scanner changed')
    return bank,dict(primary=engine.c.sig(worker.primary),controls=engine.c.sig(assigned),
                     no_exposure=int((all_support==0).sum()),no_sign=int((signed==0).sum()),
                     kernels=report,assignment=worker.info.stats['assignment'])


def witness(x):
    """Same equation as the later study with its population constant replaced."""
    require(x.ndim==4 and x.shape[1:]==(TARGETS,12,11),'Mismatched receptor census')
    a=x[:,:,(0,1,2,3,9,10),:7].astype('f8')
    m=a[...,0,None]
    r=a[...,1:4]
    sim=a[...,4:7]
    z=np.maximum(np.log(float(SIZE))-m-r,0.)
    distances=sim*sim*(1.+.14*z)/(1.+r/9.)
    y=2.7*distances[...,0]+1.3*distances[...,1]+.9*distances[...,2]
    require(np.isfinite(y).all() and y.min()>=0.,'Bad earlier coverage scores')
    return y


def chemistry_channels(x):
    direct=x[:,:,:4].reshape(*x.shape[:2],44)
    cp=x[:,:,4:9,(0,1,4,7)].reshape(*x.shape[:2],20)
    y=witness(x)[:,:,:4].astype('f')
    sim=x[:,:,(0,2,3),4].astype('f')
    return np.concatenate((direct,cp,y,y.max(axis=1,keepdims=True)-y,
                           sim.max(axis=1,keepdims=True)-sim),axis=2,dtype='f')


def parts(packed):
    require(packed.shape[-1]==WIDTH and packed.dtype==np.float16,'Kernel feature size')
    shape=packed.shape[:-1]
    chemistry=packed[...,:45].reshape(*shape,3,15)
    gp=packed[...,45:125].reshape(*shape,8,10)
    paired=packed[...,125:].reshape(*shape,5,3,6)
    return chemistry,gp,paired


def design(engine,family,original,packed):
    require(family in PROFILES,'Unexpected head')
    chem,gp,pair=parts(packed)
    h=engine.train.design(family,original,gp,chem,pair)
    require(np.isfinite(h).all(),'Bad molecular feature')
    return h


class Historical:
    def __init__(self,bank,threads=4):
        self.engine=ready()
        e=self.engine
        self.registration=e.original.Chemistry(Path(bank),REGISTERED,threads)
        self.eligible=self.registration.eligible
        self.threads=threads
        self.local=e.d.Carrier(self.registration.sc)
        with threadpool_limits(1,user_api='blas'):
            self.bank,self.record=panel(self.registration,e)
        # Check address integrity and that external clearance cannot override it.
        require(not self.registration.permitted(self.local.z[:3],np.ones(3,bool)).any(),
                'Primary-fingerprint veto inactive')

    def projected(self,x,local):
        """One inverse per molecule and kernel, with the receiver omitted."""
        e=self.engine
        out=np.zeros((*x.shape[:2],WIDTH),np.float16)
        ligand,gp,transferred=parts(out)
        ligand[:]=local
        signals=witness(x)
        both=np.concatenate([signals,e.g.extract(local)],axis=2)
        support=e.g.given(e.w.select(signals),both)
        for col,key in enumerate(e.g.ARMS):
            i=e.w.ARMS.index(key)
            a=e.w.project(self.bank[i],support)
            gp[:,:,i,:]=np.concatenate((a[:,:,:6],a[:,:,-4:]),axis=2)
            transferred[:,:,col]=a[:,:,6:-4].reshape(*x.shape[:2],3,6)
        require(np.isfinite(out).all(),'Non-finite solve')
        return out

    def fields(self,x,fp):
        require(x.shape==(len(fp),TARGETS,12,11) and x.dtype==np.float16,'Wrong earlier features')
        return self.projected(x,self.local.project(fp,self.threads).astype('f2'))

