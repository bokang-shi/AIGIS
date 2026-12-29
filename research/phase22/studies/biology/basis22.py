"""Seal the common chemistry-only frames and label-free neighbour identities."""
from cohort22 import (np,os,Path,sys,THREADS,BASE,FAST,HOME,N,T,package,precedent,
    CACHE,PLAN,note,log,save,sha,project,inputs,plus,Box)
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
import time

def read_slice(p,local,arms,samples,ids,positions):
    x,chem,prior,old=local
    raw=x[ids]
    y=p.wave.basis(raw)
    a=chem[ids]
    direct=p.design('direct',y,None,a,None)
    assert direct.shape==(len(ids),T,83)and np.isfinite(direct).all()
    e=p.w.select(p.w.witness(raw))
    receptor=a[e.row,e.d,0].astype('d')[:,:,list(p.f.ROLES)]
    e.direct=np.concatenate([e.direct,receptor],axis=-1)
    assert e.direct.shape==(len(ids),25,12)
    if positions:
        for label in ['biology','matched','panel','union']:
            k=arms[label]
            q=p.w.ARMS.index(label);z=p.f.ARMS.index(label)
            b,r=project(p,k,e)
            np.testing.assert_array_equal(prior[ids,:,q],b)
            np.testing.assert_array_equal(old[ids,:,z,0],r)
            ref=dict(biology='protein',matched='scrambled',panel='panel',union='consensus')[label]
            compare=p.design(ref,y,prior[ids],a,old[ids])
            got=np.concatenate([direct,plus(direct,b,r)],axis=-1)
            np.testing.assert_array_equal(compare,got)
            assert compare.shape==(len(ids),T,100)
        log('SCHEMA',ids,len(arms),p.c.sig(direct))
    for name,vals in [('donors',e.d),('priority',e.prior),('noise',e.noise),('raw',e.direct),('drop',e.drop)]:
        samples[name][ids]=vals
    return direct

def stage(label):
    start=time.monotonic();p=package()
    base=BASE/label;disk=FAST/label
    base.mkdir(exist_ok=True,parents=True);disk.mkdir(exist_ok=True,parents=True)
    assert not (base/'verified.json').exists()
    z,x,gp,chem,joined=p.open_cache(CACHE)
    log('LOADED',x.shape,gp.shape,chem.shape,joined.shape)
    for k in range(4):precedent(p,k)
    profile,_=p.f.wb.f.profiles()
    for key in ['eligible','q','fold']:p.c.eq(profile[key],z[key])
    assert len(z['q'])==N and not (z['q']==15874).any()
    with threadpool_limits(min(6,THREADS)):
        matrices,memo=p.w.kernels(profile)
    kernels=dict(zip(p.w.ARMS,matrices))
    data=dict(donors=np.empty((N,25),'i2'),priority=np.empty((N,25),'d'),
              noise=np.empty((N,25),'d'),raw=np.empty((N,25,12),'d'),drop=np.empty((N,T),'i1'))
    old=x,chem,gp,joined
    partial=disk/'base.tmp'
    probes=np.array([1,N//2,N-1,0,1])
    with threadpool_limits(1):
        sample=read_slice(p,old,kernels,data,probes,True)
        np.testing.assert_array_equal(sample[0],sample[-1])
        path=disk/'base.npy'
        assert not path.exists()
        target=np.lib.format.open_memmap(partial,mode='w+',dtype='f4',shape=(N,T,83))
        def portion(first):
            ix=np.arange(first,min(N,first+48))
            target[ix]=read_slice(p,old,kernels,data,ix,False)
            return first
        with ThreadPoolExecutor(max_workers=min(THREADS,12))as pool:
            for s in pool.map(portion,range(0,N,48)):
                if s%2880==0:log('GENERATED',s,time.monotonic()-start)
        target.flush()
        np.testing.assert_array_equal(target[probes],sample)
        del target
        partial.replace(path)
    assert data['drop'].min()>=0 and data['drop'].max()==24
    support=save(base/'indices.npz',**data,**{k:z[k]for k in ('q','fold','rank','eligible','support')})
    full=sha(path)
    verified=p.c.save(base/'verified.json',dict(code=sha(__file__),helper=sha(Path(__file__).with_name('cohort22.py')),
        plan=sha(PLAN),labels=False,shape=[N,T,83],derived=full,controls=memo,prior=CACHE,indices=support,
        sample=p.c.sig(sample),seconds=time.monotonic()-start))
    log('SEALED',label,verified,full,support)
if __name__=='__main__':stage(sys.argv[1])
