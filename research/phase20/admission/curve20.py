"""Exact chemistry order census for the approved historical ligand catalogue."""
from pathlib import Path
from types import SimpleNamespace as NS
import admit20 as c
import numpy as np
import os,sys,tempfile,subprocess,ctypes
R=('all','signed','active','weak','C/P_active','C/P_weak','W_active','W_weak',
   'B_exposure','moved_active','moved_weak','moved_exposure')
D=('support','rank1','rank2','rank3','level1','level2','level3','excess','count','depth','near')
SIGNED=['43c583fc86b7d68de74a3c023297d17ef860ef0636a8f7ec21dd4bcdec902a2c',
        '8f5d06ca013af21d19dd449e20e0b6312dc8865469db5af20c92e1a8008a0924']
FILES=['measured.npy','broad.npy']
CP=658360
CONFIG=('admit20.py','curve20.py','excess20.cpp','CURVE.md')
def inputs():
    p=(c.OLDIN if c.REMOTE else c.LOCAL)/'profiles/late_inputs.npz'
    info=c.read(c.pin(p,c.PROFILES))
    assert len(info['address'])==953394 and info['fp'].shape==(18323,5,256)
    assert len(info['target'])==len(info['roles'])==2073160
    assert np.max(info['roles'])<128 and np.min(info['roles'])>0
    assert len(np.unique(info['address']))==len(info['address'])and info['address'].min()>=0
    return info
def bank(ids):
    if c.REMOTE:
        f=Path(os.environ['WORK'])/'phase17/input'
        paths=[f/name for name in FILES]
    else:
        f=c.XX.parent/'phase16_2026-12-20/core'
        paths=[f/'molecular/packed.npy',f/'evidence/broadfp.npy']
    b=np.empty((len(ids),5,256),'u1')
    for j,path in enumerate(paths):
        x=np.load(c.pin(path,SIGNED[j]),mmap_mode='r')
        assert x.shape==(CP if j==0 else 743295,5,256) and x.dtype==np.uint8
        take=np.flatnonzero((ids>=CP)==j)
        ref=ids[take]-j*CP
        for sl in np.array_split(np.argsort(ref),32):b[take[sl]]=x[ref[sl]]
    return b
def shift(key,within,random):
    # Rotate a sorted stratum among the closest adjacent entries, avoiding
    # fixed points except when a stratum has exactly one entry.
    n=len(key);perm=np.lexsort((random.random(n),within,key));group=key[perm]
    start=np.flatnonzero(np.r_[True,np.diff(group)!=0])
    end=np.r_[start[1:],n]
    repeat=end-start
    j=np.arange(n)
    r=j-np.repeat(start,repeat)
    p=j+1-2*(r%2)
    blockend=np.repeat(end,repeat);m=np.repeat(repeat,repeat)
    alone=m==1
    odd=(m%2==1)&~alone
    p[odd&(j==blockend-2)]=j[odd&(j==blockend-2)]+1
    p[odd&(j==blockend-1)]=j[odd&(j==blockend-1)]-2
    p[alone]=j[alone]
    assert np.all((p>=0)&(p<n))
    result=np.empty(n,'i4');result[perm]=perm[p]
    c.eq(np.sort(result),j);c.eq(key,key[result]);assert np.sum(result==j)==alone.sum()
    return result
def registration(x,counts,t=c.S):
    p,z,r=x['ptr'],x['target'],x['roles']
    sizes=np.diff(p);panel=np.repeat(sizes,sizes)
    assert len(p)==len(counts)+1 and sizes.min()>0 and p[0]==0 and p[-1]==len(r)
    assert np.all(z>=0) and np.all(z<t) and len(z)==len(r)
    increasing=np.diff(z)>0;increasing[p[1:-1]-1]=True
    assert increasing.all()
    cp=(r&15)!=0;w=(r&96)!=0
    ca=((r&5)!=0)&((r&10)==0);cn=((r&5)==0)&((r&10)!=0)
    wa=~cp&((r&96)==32);wn=~cp&((r&96)==64)
    unsigned=((r&16)!=0)&~cp&~(wa|wn)
    pos=ca|wa;neg=cn|wn;sgn=pos|neg
    ty=((z.astype('i4')*4+cp*2+~sgn)*12+np.floor(np.log2(panel)).astype('i4'))
    rng=np.random.default_rng(5372117)
    mi=shift(ty,rng.random(len(ty)),rng)
    c.eq(sgn,sgn[mi]);c.eq(cp,cp[mi]);c.eq(z,z[mi])
    code=np.ones(len(z),'u2')
    support=np.zeros((len(R),t),'i4')
    for j,val in enumerate((np.ones(len(z),bool),sgn,pos,neg,ca,cn,wa,wn,unsigned,pos[mi],neg[mi])):
        code[val]|=1<<j
        support[j]=np.bincount(z[val],minlength=t)
    support[-1]=support[0]
    c.eq(support[1],support[2]+support[3]);c.eq(support[2:4],support[9:11])
    c.eq(support[2:4],support[4:6]+support[6:8])
    assert not ((sgn&unsigned).any()or(pos&neg).any())
    decoy=shift(sizes,counts.sum(1,dtype='i4'),rng)
    d=np.abs(counts.sum(1)-counts[decoy].sum(1))
    stats=dict(roles=support.sum(1).tolist(),swapped_signs=int(np.sum(pos!=pos[mi])),
               swapped_profiles=int(np.sum(np.arange(len(decoy))!=decoy)),
               moved_bit_distance=np.quantile(d,[.5,.95,.99,1.]).tolist(),
               permutations=[c.sig(mi),c.sig(decoy)],support=c.sig(support),assignment=c.sig(code))
    return NS(ptr=p.astype('i4',copy=False),target=z.astype('i2',copy=False),code=code,
              support=support,decoy=decoy,stats=stats)
def pointer(a,dtype):
    assert a.flags.c_contiguous and a.dtype==np.dtype(dtype) and a.flags.aligned
    return ctypes.c_void_p(a.ctypes.data)
class Scanner:
    def __init__(self):
        self.dir=tempfile.TemporaryDirectory(prefix='scan20_',dir=os.environ.get('TMPDIR'))
        so=Path(self.dir.name)/'order.so'
        flags=['g++','-O3','-std=c++17','-fPIC','-shared','-fopenmp','-march=native','-ffp-contract=off']
        self.toolchain=dict(version=subprocess.check_output(['g++','--version']).decode().splitlines()[0],flags=flags)
        subprocess.run([*flags,str(c.HERE/'excess20.cpp'),'-o',str(so)],check=True)
        self.lib=ctypes.CDLL(str(so))
        self.lib.pop20.restype=None
        self.lib.scan20.restype=ctypes.c_int
    def bind(self,x,bank,threads):
        self.z=bank
        assert bank.shape==(len(x['ptr'])-1,5,256)
        self.cnt=np.empty((len(bank),5),'i2')
        self.lib.pop20(len(bank),threads,pointer(self.z,'u1'),pointer(self.cnt,'i2'))
        self.obj=registration(x,self.cnt,len(x['eligible']))
        return self.obj
    def predict(self,q,threads):
        a=self.obj;t=a.support.shape[1]
        assert q.shape[1:]==(5,256) and len(q)>0 and threads>=1
        out=np.empty((len(q),len(R),t,len(D)),'f4')
        args=[(q,'u1'),(self.z,'u1'),(self.cnt,'i2'),(a.ptr,'i4'),(a.target,'i2'),(a.code,'u2'),
              (a.decoy,'i4'),(a.support,'i4'),(out,'f4')]
        err=self.lib.scan20(len(self.z),len(q),t,threads,*[pointer(m,d)for m,d in args])
        if err:raise ArithmeticError(('marginal',err))
        if not np.isfinite(out).all():raise ArithmeticError('nonfinite scan')
        return out
