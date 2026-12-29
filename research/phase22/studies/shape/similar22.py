"""Score ordered pharmacophore pairs and three-site triangles with two blinded controls."""
from pathlib import Path
import ctypes as ct
import sys,time,json,os,subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.sparse import csr_matrix,vstack
from threadpoolctl import threadpool_limits
import points22 as pt
from points22 import N,O,R,Q,K,KIN,sha
from points22 import PLAN,ROOT,SCR,THREADS,signed,save,log,note
from io22 import load
SOURCE=Path(__file__).with_name('triangles22.cpp')
SLOTS=[('plain',0,2,0),('plain_null',0,2,1),('directed',1,2,0),('directed_null',1,2,1),
       ('triangle',2,2,0),('triangle_null',2,2,1),('single',2,1,0),('single_null',2,1,1)]
DIMS=(15680,15680,686000)
def compile_core():
    f=Path(os.environ['TMPDIR'])/'triplets.so'
    subprocess.run(['g++','-shared','-fPIC','-std=c++17','-O3',str(SOURCE),'-o',str(f)],check=True)
    run=ct.CDLL(str(f)).assemble
    run.restype=ct.c_int64
    u=lambda d:np.ctypeslib.ndpointer(dtype=np.dtype(d),flags=['C_CONTIGUOUS'])
    run.argtypes=[ct.c_int,u('i4'),u('u1'),u('f4'),u('u1'),ct.c_int,ct.c_int,ct.c_int64,u('i4'),u('f4'),u('i4')]
    return run
def assemble(worker,z,mode,cap,moved):
    n=len(z['ids']);offset=np.r_[0,z['rows']].cumsum(dtype='i4')
    typ=z['centres'].copy()
    pos=np.ascontiguousarray(z['space'],'f')
    assert offset[-1]==len(typ)==len(pos) and pos.shape[1:]==(2,6)
    if moved:
        for ix,seed in enumerate(z['ids']):
            sl=slice(offset[ix],offset[ix+1])
            if sl.stop-sl.start>1:np.random.default_rng(155831+int(seed)).shuffle(typ[sl])
    size=np.int64(n)*[224,380,780][mode]
    while True:
        ids=np.empty(size,'i4');values=np.empty(size,'f');out=np.empty(n+1,'i4')
        length=worker(n,offset,typ,pos,z['valid'],mode,cap,int(size),ids,values,out)
        if length!=-1:break
        size*=2;assert size<90000000
    assert 0<=length<=size and length==out[-1]and np.all(out[1:]>=out[:-1])
    assert np.all(ids[:length]<DIMS[mode]) and np.all(ids[:length]>=0)
    x=csr_matrix((values[:length].copy(),ids[:length].copy(),out),shape=(n,DIMS[mode]))
    assert x.has_canonical_format
    return x
def exam(worker):
    rng=np.random.default_rng(574)
    z={'ids':np.array([1,2,5],dtype='i4'),'rows':np.array([1,5,0],dtype='i4'),
       'valid':np.array([1,2,0],dtype='u1'),'space':rng.standard_normal((6,2,6)).astype('f'),
       'centres':np.array([1,2,5,2,4,0],dtype='u1')}
    z['space'][:,:,:3]*=6.
    z['space'][2:,:,-3:]=pt.unit(z['space'][2:,:,-3:])
    order=[0,4,2,3,1,5]
    w=dict(z,space=z['space'][order].copy(),centres=z['centres'][order])
    w['space'][:,:,:3]=w['space'][:,:,[1,2,0]]+3.
    w['space'][:,:,3:]=w['space'][:,:,[4,5,3]]
    w['space'][w['centres']==2,:,3:]*=-1
    for mode in range(3):
        a=assemble(worker,z,mode,2,False)
        b=assemble(worker,w,mode,2,False)
        assert (a!=b).nnz==0 and a[0].nnz==a[2].nnz==0
        assert abs(a.multiply(a).sum()-40)<.001
        assert (a!=assemble(worker,z,mode,2,True)).nnz>0
def schedule(tag):
    data=ROOT/tag;batch={};cfg=None;origin={}
    ids=pt.inputs()
    for slot in range(1,7):
        p=data/f'group{slot}.json';h=sha(p);rec=signed(p,h)
        assert rec['group']==slot
        if cfg is None:
            cfg=rec['config']
            template=pt.config(6,3072,ids)
            assert {k:v for k,v in cfg.items()if k!='rdkit'}=={k:v for k,v in template.items()if k!='rdkit'}
        assert cfg==rec['config']
        origin[str(slot)]=h
        for num,pin in rec['parts'].items():
            i=int(num);assert i not in batch and i%6==slot-1
            p=data/f'points{i}.json';c=signed(p,pin)
            assert c['index']==i and c['config']==cfg
            batch[i]=(p.with_suffix('.npz'),c['points'])
    assert sorted(batch)==list(range((len(ids)+3071)//3072))
    return batch,ids,origin
def gram(x,y,dst):
    m=len(x.indptr)-1
    count=np.bincount(x.indices,minlength=x.shape[1])
    idf=(1.+np.log((m+1.)/(1.+count))).clip(1.,9.).astype('f')
    def normal(u):
        u.data*=idf[u.indices]
        value=np.sqrt(np.asarray(u.multiply(u).sum(axis=1)).ravel()).astype('f').clip(.00001)
        u.data/=np.repeat(value,np.diff(u.indptr))
        assert np.isfinite(u.data).all()
        return value>.0001
    trained=normal(x);query=normal(y)
    yt=y.T.tocsr()
    tmp=dst.with_suffix('.tmp')
    result=np.lib.format.open_memmap(tmp,mode='w+',dtype='f4',shape=(y.shape[0],m))
    def handle(i):
        sl=slice(i,min(m,i+2048))
        a=(x[sl]@yt).toarray()
        assert np.isfinite(a).all()and a.min()>-.0001 and a.max()<1.0001
        result[:,sl]=np.clip(a.T,0.,1.)
    with ThreadPoolExecutor(max_workers=THREADS)as pool:list(pool.map(handle,range(0,m,2048)))
    result.flush()
    assert np.equal(result.max(axis=1)>0,query).mean()>.985
    del result
    tmp.replace(dst)
    return dict(count=int(trained.sum()),received=int(query.sum()),n=int(m),q=len(query),sha=sha(dst),
       scaling=__import__('hashlib').sha256(idf.tobytes()).hexdigest(),columns=int((count>0).sum()))
def job(label,tag,slot):
    start=time.monotonic()
    worker=compile_core();exam(worker);log('PASSED',sha(SOURCE))
    if slot==0:
        rng=np.random.default_rng(501)
        lengths=np.full(1024,11,'i4');sites=int(lengths.sum())
        z=dict(ids=np.arange(len(lengths)),rows=lengths,valid=np.full(len(lengths),2,'u1'),
            centres=rng.integers(7,size=sites,dtype='u1'),space=(rng.normal(size=(sites,2,6))*3.).astype('f'))
        for key,mode,cap,moved in SLOTS:
            x=assemble(worker,z,mode,cap,moved)
            log(key,gram(x,x[:8],Path(os.environ['TMPDIR'])/f'test{key}.npy'))
        return
    key,mode,cap,moved=SLOTS[slot-1]
    root=ROOT/label;temp=SCR/label
    for path in [root,temp]:path.mkdir(exist_ok=True,parents=True)
    batch,ids,origin=schedule(tag)
    meta=dict(origin=origin,worker=sha(__file__),descriptor=sha(SOURCE),plan=sha(PLAN),
              script=sha(pt.__file__),style=list(SLOTS[slot-1]),labels=False)
    def feature(i):
        z=load(*batch[i])
        np.testing.assert_array_equal(z['ids'],ids[i*3072:(i+1)*3072])
        return assemble(worker,z,mode,cap,moved)
    with ThreadPoolExecutor(max_workers=min(8,THREADS))as pool:
        values=list(pool.map(feature,range(len(batch))))
    x=vstack(values,format='csr')
    del values
    log('ENCODED',key,x.shape,x.nnz,round(time.monotonic()-start,2))
    proof={}
    for axis,mask,q,h in [('h6',ids<KIN,Q,306883),('kinase',ids>=KIN,K,60130)]:
        z=x[mask];assert z.shape[0]==q+h
        if axis=='h6':np.testing.assert_array_equal(ids[mask][-q:],N+np.arange(Q))
        else:np.testing.assert_array_equal(ids[mask][-q:],KIN+R+np.arange(K))
        receipt=root/f'{key}_{axis}.json';path=temp/f'{key}_{axis}.npy'
        if receipt.exists():
            r=signed(receipt,sha(receipt));assert r['setup']==meta and sha(path)==r['output']['sha']
        else:
            metrics=gram(z[:h],z[h:],path)
            note(receipt,dict(setup=meta,output=metrics,axis=axis,stored=path.name,
                 seconds=round(time.monotonic()-start,3),job=os.environ['PBS_JOBID']))
        proof[axis]=sha(receipt)
        log('STORED',key,axis,round(time.monotonic()-start,2),proof[axis])
    seal=note(root/(key+'.json'),dict(config=meta,banks=proof,job=os.environ['PBS_JOBID'],release=os.environ['REL']))
    log('DONE',key,seal)
if __name__=='__main__':
    with threadpool_limits(1,user_api='blas'):job(sys.argv[1],sys.argv[2],int(sys.argv[3]))
