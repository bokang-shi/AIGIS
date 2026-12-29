"""Exact historical evidence for each supplied list. No pair responses from development."""
from pathlib import Path
from types import SimpleNamespace as NS
import os,ctypes,subprocess,tempfile
import numpy as np
import admit20 as c
import curve20 as curve
SOURCE=curve.CONFIG+('incidence20.cpp','incidence_inputs20.py','INCIDENCE.md')
SUPPORT='c3a47c700a8805d9326be7914e3daa610c7762b8f059d7151c8b215220149860'
ROOT=c.STORE/'incidence_A'
class Engine(curve.Scanner):
    def __init__(self):
        self.dir=tempfile.TemporaryDirectory(prefix='incidence20_',dir=os.environ.get('TMPDIR'))
        so=Path(self.dir.name)/'pair.so'
        flags=['g++','-O3','-std=c++17','-fPIC','-shared','-fopenmp','-march=native','-ffp-contract=off']
        self.toolchain=dict(version=subprocess.check_output(['g++','--version']).decode().splitlines()[0],flags=flags)
        subprocess.run([*flags,str(c.HERE/'incidence20.cpp'),'-o',str(so)],check=True)
        self.lib=ctypes.CDLL(str(so))
        self.lib.pop20.restype=None
        self.lib.incidence.restype=ctypes.c_int
    def bind(self,x,bank,threads):
        a=super().bind(x,bank,threads)
        t=len(x['eligible'])
        i=np.argsort(a.target,kind='stable')
        a.columns=np.r_[0,np.cumsum(np.bincount(a.target,minlength=t))].astype('i4')
        a.rows=np.repeat(np.arange(len(bank),dtype='i4'),np.diff(a.ptr))[i]
        a.roles=np.ascontiguousarray(a.code[i])
        assert a.columns[-1]==len(a.target) and a.rows.min()==0 and a.rows.max()==len(bank)-1
        return a
    def collect(self,fp,ptr,target,threads):
        a=self.obj;t=len(a.columns)-1
        n=len(fp)
        query=np.ascontiguousarray(fp,dtype='u1')
        ids=np.ascontiguousarray(target,dtype='i2')
        row=np.ascontiguousarray(ptr,dtype='i4')
        assert query.shape==(n,5,256) and ids.ndim==1 and row.shape==(n+1,)
        assert n>0 and row[0]==0 and row[-1]==len(ids)and np.all(np.diff(row)>0)
        assert ids.min()>=0 and ids.max()<t and threads>=1
        profile=np.full((len(ids),12),-1,'i4')
        features=np.zeros((len(ids),12,6),'u1')
        args=[(query,'u1'),(self.z,'u1'),(self.cnt,'i2'),(a.columns,'i4'),(a.rows,'i4'),
              (a.roles,'u2'),(row,'i4'),(ids,'i2'),(profile,'i4'),(features,'u1')]
        err=self.lib.incidence(n,len(self.z),t,threads,*[curve.pointer(x,d)for x,d in args])
        if err:raise ArithmeticError(('invalid target',err))
        keep=profile>=0
        c.eq(keep,features[:,:,0]>0)
        c.eq(keep.sum(1),a.support[0,ids].clip(max=12))
        assert profile.max()<len(self.z)
        return profile,features

def reference(e,fp,target):
    """Slow exact ordering and per-channel rounding, including zero-union channels."""
    a=e.obj
    start,end=a.columns[target:target+2]
    addr=a.rows[start:end]
    bits=a.roles[start:end]
    scores=np.zeros(len(addr),'i4')
    channels=np.zeros((len(addr),5),'u1')
    for j in range(0,len(addr),512):
        h=slice(j,j+512)
        x=e.z[addr[h]]
        both=np.unpackbits(x&fp,axis=-1).sum(-1,dtype='i4')
        total=np.unpackbits(x|fp,axis=-1).sum(-1,dtype='i4')
        rel=both/total.clip(min=1)
        score=2.*rel[:,0]
        for u in range(1,5):score+=rel[:,u]
        scores[h]=np.floor(score*(65535./6.)+.5)
        channels[h]=(both*255+total//2)//total.clip(min=1)
    ii=np.lexsort((-addr,-scores))[:12]
    r=np.select([(bits[ii]&(1<<j))!=0 for j in range(4,9)],np.arange(1,6),6)
    return addr[ii],np.column_stack([r,channels[ii]])

def test(e,z):
    s=e.obj.support[0]
    ids=np.argsort(s,kind='stable')[np.unique(np.r_[np.linspace(0,len(s)-1,12,dtype=int),1,4,13])]
    n=len(ids)
    arg=np.array([0,len(z)//2,0,len(z)-1],int)
    ptr=np.arange(5)*n
    u,v=e.collect(z[arg],ptr,np.tile(ids,4),min(3,c.THREADS))
    a,b=e.collect(z[arg[::-1]],ptr,np.tile(ids[::-1],4),1)
    c.eq(a,u[::-1]);c.eq(b,v[::-1])
    for k in range(4):
        a,b=e.collect(z[arg[k:k+1]],[0,n],ids,1)
        c.eq(a,u[k*n:k*n+n]);c.eq(b,v[k*n:k*n+n])
        for i,t in enumerate(ids):
            h,d=reference(e,z[arg[k]],int(t))
            c.eq(a[i,:len(h)],h);c.eq(b[i,:len(h)],d)
    return dict(width=n,samples=len(arg),comparisons=len(arg)*n,sha=[c.sig(u),c.sig(v)])

def run():
    root=c.STORE/'expert_A'
    h=c.note(root/'support.json',SUPPORT)
    assert h['contracts']==c.PROFILES and not h['labels_opened']
    v=c.read(c.pin(root/'support.npz',h['scores']),'keys','q','eligible','placement','fold')
    for k,x in v.items():assert c.sig(x)==h['fields'][k]
    p=curve.inputs()
    for k in ('q','eligible'):c.eq(v[k],p[k])
    n=len(v['q'])
    keys=v['keys']
    assert len(keys)==1534590 and np.min(np.diff(keys))>0
    ptr=np.r_[0,np.cumsum(np.bincount(keys//c.S,minlength=n))].astype('i4')
    ids=(keys%c.S).astype('i2')
    assert len(ptr)==n+1 and np.min(np.diff(ptr))>=10
    e=Engine()
    a=e.bind(p,curve.bank(p['address']),c.THREADS)
    proof=test(e,p['fp'])
    c.log('CROSS-IMPLEMENTATION PASS',proof)
    u=np.empty((len(keys),12),'i4')
    f=np.empty((len(keys),12,6),'u1')
    for i in range(0,n,768):
        j=min(i+768,n)
        sl=slice(ptr[i],ptr[j])
        u[sl],f[sl]=e.collect(p['fp'][i:j],ptr[i:j+1]-ptr[i],ids[sl],c.THREADS)
        if not i or j==n or j%3072==0:c.log('REGISTRY',j,ptr[j])
    v.update(breadth=np.diff(p['ptr']).astype('i2'),support=a.support)
    mag=c.store(ROOT/'frequency.npz',v)
    files={'frequency.npz':mag}
    for k,x in [('profile.npy',u),('features.npy',f)]:
        files[k]=c.write(ROOT/k,lambda stream:np.save(stream,x,allow_pickle=False))
        assert c.sig(np.load(ROOT/k,mmap_mode='r'))==c.sig(x)
    count=np.bincount(f[:,:,0].ravel(),minlength=7).tolist()
    receipt=c.save(ROOT/'index.json',dict(files=files,roles=count,registration=a.stats,
          profile=c.PROFILES,inputs=SUPPORT,chemistry=curve.SIGNED,labels=False,
          source=c.code(SOURCE),toolchain=e.toolchain,test=proof))
    c.log('INCIDENCE SIGNED',receipt,count)
if __name__=='__main__':
    with c.threadpool_limits(limits=1,user_api='blas'):run()
