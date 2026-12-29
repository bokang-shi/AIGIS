"""Verify a completed, unsealed staging pass after JSON scalar conversion failed."""
from basis22 import *
from cohort22 import load

def check(name):
    p=package()
    start=time.monotonic()
    base=BASE/name
    path=FAST/name/'base.npy'
    assert not (base/'verified.json').exists()
    support=sha(base/'indices.npz')
    data=load(base/'indices.npz',support)
    z,x,gp,chem,joined=p.open_cache(CACHE)
    for k in range(4):precedent(p,k)
    profile,_=p.f.wb.f.profiles()
    for k in ['q','fold','rank','eligible','support']:p.c.eq(data[k],z[k])
    for k in ['q','eligible','fold']:p.c.eq(profile[k],z[k])
    assert not (z['q']==15874).any()
    assert data['drop'].min()>=0 and data['drop'].max()==24
    with threadpool_limits(6):
        matrices,memo=p.w.kernels(profile)
    kernels=dict(zip(p.w.ARMS,matrices))
    direct=np.load(path,mmap_mode='r',allow_pickle=False)
    assert direct.shape==(N,T,83)and direct.dtype==np.float32
    local=x,chem,gp,joined
    with threadpool_limits(1):
        probes=np.array([1,N//2,N-1,0,1])
        reset={k:v.copy()for k,v in data.items()}
        sample=read_slice(p,local,kernels,reset,probes,True)
        np.testing.assert_array_equal(direct[probes],sample)
        r=np.arange(0,N,48)
        for ids in np.array_split(np.minimum(r+np.random.default_rng(71353).integers(0,48,len(r)),N-1),16):
            expected=read_slice(p,local,kernels,reset,ids,False)
            np.testing.assert_array_equal(direct[ids],expected)
    for k in ('donors','priority','noise','raw','drop'):
        np.testing.assert_array_equal(data[k],reset[k])
    full=sha(path)
    h=p.c.save(base/'verified.json',dict(code=sha(Path(__file__).with_name('basis22.py')),
        helper=sha(Path(__file__).with_name('cohort22.py')),recovery=sha(__file__),
        staging='f27ae6a124f5cfa7',plan=sha(PLAN),labels=False,shape=[N,T,83],derived=full,controls=memo,
        prior=CACHE,indices=support,sample=p.c.sig(sample),seconds=time.monotonic()-start))
    log('SEALED',name,h,full,support)
if __name__=='__main__':check(sys.argv[1])
