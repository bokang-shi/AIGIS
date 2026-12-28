"""Build molecule-specific graphs for exactly the supplied nominations."""
from pathlib import Path
from types import SimpleNamespace as NS
import subprocess,tempfile,os,ctypes
import numpy as np
import admit20 as c
import curve20 as curve

WIDTH=72
K=12
class Builder:
    def __init__(self,biological,permutation,history_breadth,threads):
        self.dir=tempfile.TemporaryDirectory(prefix='bridge20_',dir=os.environ.get('TMPDIR'))
        so=Path(self.dir.name)/'links.so'
        flags=['g++','-O3','-std=c++17','-fPIC','-shared','-fopenmp','-march=native','-ffp-contract=off']
        self.toolchain=dict(version=subprocess.check_output(['g++','--version']).decode().splitlines()[0],flags=flags)
        subprocess.run([*flags,str(c.HERE/'carrier_edges20.cpp'),'-o',str(so)],check=True)
        self.lib=ctypes.CDLL(str(so));self.lib.graphs.restype=ctypes.c_int
        self.bio=np.ascontiguousarray(biological,'f')
        self.perm=np.ascontiguousarray(permutation,'i4')
        self.breadth=np.ascontiguousarray(history_breadth,'i2')
        self.threads=int(threads)
        assert self.bio.shape==(c.S,c.S) and np.isfinite(self.bio).all()
        assert self.breadth.ndim==1 and self.breadth.min()>0 and self.threads>0
        c.eq(np.sort(self.perm),np.arange(c.S));c.eq(self.bio.T,self.bio)
    def map(self,compact,profile,channels):
        ids=np.ascontiguousarray(compact,'i2')
        bank=np.ascontiguousarray(profile,'i4')
        history=np.ascontiguousarray(channels,'u1')
        n=len(ids)
        assert ids.shape==(n,WIDTH)and n>=1 and ids.min()>=-1 and ids.max()<c.S
        assert bank.shape==(n,WIDTH,K)and history.shape==(*bank.shape,6)
        assert not (bank[ids<0]>=0).any() and bank.min()>=-1 and bank.max()<len(self.breadth)
        nodes=np.zeros((n,WIDTH,K,2),'i2')
        context=np.zeros((n,WIDTH,K,10),'f')
        audit=np.zeros((n,5),'i4')
        args=[(ids,'i2'),(bank,'i4'),(history,'u1'),(self.breadth,'i2'),(self.bio,'f'),(self.perm,'i4'),
              (nodes,'i2'),(context,'f'),(audit,'i4')]
        err=self.lib.graphs(n,c.S,len(self.breadth),self.threads,*[curve.pointer(a,d) for a,d in args])
        if err:raise ArithmeticError(('inconsistent bipartite graph',err))
        assert np.isfinite(context).all() and nodes.max()<WIDTH*K and nodes.min()==0
        valid=bank>=0
        c.eq(history[:,:,:,0]>0,valid)
        c.eq(valid.sum((1,2)),audit[:,0])
        c.eq((context[:,:,:,0]>0).sum((1,2)),audit[:,2])
        c.eq((nodes[:,:,:,0]!=nodes[:,:,:,1]).sum((1,2)),audit[:,3])
        assert (audit[:,4]<=audit[:,3]).all()and (audit[:,3]<=audit[:,2]).all()
        breadth=np.where(valid,self.breadth[bank],0).astype('i2')
        return NS(nodes=nodes,context=context.astype('f2'),history=history,breadth=breadth,audit=audit)
def fixture(builder,ids,p,h):
    """Check aligned and rewired groups, leave-one-out averages, duplicate calls."""
    n=len(ids);assert n>=3
    r=np.array([n-1,0,1,0],int)
    x=builder.map(ids[r],p[r],h[r])
    for j,i in enumerate(r):
        y=builder.map(ids[i:i+1],p[i:i+1],h[i:i+1])
        for k in vars(x):c.eq(getattr(y,k)[0],getattr(x,k)[j])
        m=p[i].ravel()>=0
        t=np.repeat(ids[i],K)[m]
        g=x.nodes[j].reshape(-1,2)[m]
        values=x.context[j].reshape(-1,10)[m]
        role=h[i,...,0].ravel()[m]
        signs=np.array([0,1,-1,1,-1,0,0],int)[role]
        breadth=x.breadth[j].ravel()[m]
        c.eq(g[:,0,None]==g[None,:,0],p[i].ravel()[m,None]==p[i].ravel()[None,m])
        for v in range(2):
            mtx=g[:,v,None]==g[None,:,v]
            deg=mtx.sum(1)-1
            c.eq(deg,values[:,0])
            c.eq((mtx&(t[:,None]==t[None])).sum(1),np.ones(len(t)))
            for a in range(1,7):
                c.eq(np.bincount(g[:,0],role==a),np.bincount(g[:,1],role==a))
            for a in range(12):
                b=np.floor(np.log2(breadth))==a
                c.eq(np.bincount(g[:,0],b),np.bincount(g[:,1],b))
            for col in ([1,4]if v==0 else [7]):
                ixs=builder.perm[t]if col==4 else t
                z=builder.bio[ixs[:,None],ixs[None,:]]*mtx
                np.fill_diagonal(z,0.)
                denom=np.maximum(deg,1)
                u=np.stack([z.sum(1)/denom,z.max(1).clip(min=0),(z*signs[None]).sum(1)/denom],1)
                np.testing.assert_allclose(values[:,col:col+3],u,atol=.0005,rtol=.0001)
    return dict(calls=len(r),addresses=int(x.audit[:,0].sum()),signature=c.sig(x.context))

def registration(eligible,ids,entry,priority):
    native=np.asarray(ids)
    a=np.asarray(entry,'f');b=np.asarray(priority,'f')
    assert native.ndim==2 and native.shape[1]==WIDTH and a.shape==b.shape==native.shape
    assert np.all((native>=-1)&(native<c.T))
    remap=np.full(c.T+1,-1,'i2');remap[eligible]=np.arange(c.S)
    slots=remap[native];m=native>=0
    c.eq(slots>=0,m)
    assert np.isfinite(a[m]).all() and np.isfinite(b[m]).all()
    assert (m.sum(1)>=10).all()
    u=np.sort(slots,1)
    assert not ((u[:,:-1]>=0)&(np.diff(u,axis=1)==0)).any()
    return slots,np.where(m[:,:,None],np.stack([a,b],2),0.).astype('f')
def reindex(eligible,compact,z):
    slots,pri=registration(eligible,z['ids'],z['entry'],z['priority'])
    c.eq(np.sort(slots,1),np.sort(compact,1))
    r=np.arange(len(slots))[:,None]
    inv=np.full((len(slots),c.S+1),-1,'i2')
    inv[r,slots]=np.arange(WIDTH)
    dest=inv[r,compact];c.eq(slots[r,dest],compact)
    return pri[r,dest]
def pack_engine(engine,builder,fp,compact,threads):
    """Single-query or batch projection. No prior archive is addressed by query."""
    m=compact>=0
    ptr=np.r_[0,m.sum(1).cumsum()]
    u,v=engine.collect(fp,ptr,compact[m],threads)
    profile=np.full((*compact.shape,K),-1,'i4')
    hist=np.zeros((*compact.shape,K,6),'u1')
    profile[m]=u;hist[m]=v
    return builder.map(compact,profile,hist)
