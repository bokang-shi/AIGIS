"""Build an immutable set of role-excluded Independent Prediction tournaments."""
from pathlib import Path
import os,sys,time,hashlib,json,numpy as np
import multiprocessing as mp
from threadpoolctl import threadpool_limits
FROZEN='5b74746cabb131dc707b063180303d64d7ccc6f13529dbf7a1cdfec20a468a25'
HELIX='88bec963e80f96ff6c40d9c6a39730aae756458034e54ba1d110a5b1e472ddc2'
H=Path(os.environ['XX'])
ROOT=H/'results/ranking/deck_a'
D=Path(os.environ['SCR'])/'ranking/deck_a'
def sha(path):
    with path.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def pin(path,want):
    if sha(path)!=want:raise ValueError(('invalid',path))
    return path
def source():
    p=H/'releases'/FROZEN[:16]
    for line in pin(p/'SHA256SUMS',FROZEN).read_text().splitlines():
        key,nm=line.split('  ',1)
        if Path(nm).is_absolute()or '..'in Path(nm).parts:raise ValueError(nm)
        pin(p/nm,key)
    sys.path.insert(0,str(p/'admission'))
    import interval_issue20 as u
    assert Path(u.__file__)==p/'admission/interval_issue20.py'
    return u
def pack(k,g):
    t=time.time()
    directory=ROOT/f'k{k}';folder=D/f'k{k}'
    path=folder/f'from{g}.npy';receipt=directory/f'from{g}.json'
    if receipt.is_file():
        z=json.loads(receipt.read_text())
        assert z['outer']==k and z['receiver']==g and z['release']==FROZEN and z['data']==HELIX
        pin(path,z['file']);pin(directory/f'order{g}.npz',z['order']);return k,g,sha(receipt)
    a.weights=u.train.PREVIOUS[k]
    r=u.store.heads(a,HELIX,k,g,training=k!=g)
    n=len(r.wanted);assert np.array_equal(np.flatnonzero(a.fold==g),r.wanted)
    temp=path.with_suffix('.partial')
    x=np.lib.format.open_memmap(temp,'w+',shape=(n,u.c.S,u.f.DIM),dtype='f2')
    agg=np.zeros((2,u.f.DIM),dtype='d')
    for l in range(0,n,40):
        sel=slice(l,l+40)
        v=u.covariates(*u.store.inputs(a,r,sel),r.freq)
        assert np.isfinite(v).all()
        x[sel]=v
        if g!=k:
            agg[0]+=v.sum((0,1),dtype='d')
            agg[1]+=np.square(v,dtype='f').sum((0,1),dtype='d')
        if l in (0,2400):u.c.log('ROWS',k,g,l,n)
    x.flush();del x;temp.replace(path)
    rec=dict(q=a.q[r.wanted],ids=a.eligible,agg=agg,train_count=(g!=k)*n*u.c.S)
    if g!=k:
        y=u.store.responses(a,(k,));assert not y[a.fold==k].any()
        assert set(np.unique(y).tolist())<={-1,0,1}
        rec['y']=y[r.wanted].astype('i1')
    path2=directory/f'order{g}.npz';np.savez_compressed(path2,**rec)
    key=u.c.save(receipt,dict(release=FROZEN,data=HELIX,outer=k,receiver=g,rows=n,
                   file=sha(path),order=sha(path2),training=k!=g,
                   prior=r.earlier,posterior=r.kernel,issued_labels=False))
    u.c.log('MATRIX',k,g,n,key,round(time.time()-t,2))
    return k,g,key
def run():
    global u,a
    u=source();a=u.store.frame();u.c.log('READY',a.q.shape,a.eligible.shape)
    assert len(a.eligible)==2117 and len(a.q)==18323
    assert all(not np.intersect1d(a.groups[a.fold==k],a.groups[a.fold!=k]).size for k in range(4))
    D.mkdir(exist_ok=True,parents=True);ROOT.mkdir(exist_ok=True,parents=True)
    for k in range(4):
        (D/f'k{k}').mkdir(exist_ok=True);(ROOT/f'k{k}').mkdir(exist_ok=True)
    beta,bio=u.store.basis.protein(a.eligible)
    path=ROOT/'shared.npz'
    if not path.exists():np.savez(path,q=a.q,ids=a.eligible,fold=a.fold,groups=a.groups,beta=beta)
    else:
        with np.load(path)as z:
            for name,v in dict(q=a.q,ids=a.eligible,fold=a.fold,groups=a.groups,beta=beta).items():u.c.eq(z[name],v)
    u.c.log('FEATURE BANK',beta.shape)
    pieces=[(k,(k+v)%4)for v in range(4)for k in range(4)]
    with threadpool_limits(limits=1):
        with mp.get_context('fork').Pool(min(16,int(os.environ['THREADS'])))as pool:
            cards=pool.starmap(pack,pieces,chunksize=1)
    record=dict(release=FROZEN,data=HELIX,bio=bio,common=sha(path),code=sha(Path(__file__)),
       cards={f'{k}_{g}':h for k,g,h in cards},roles=4,development=True,query_labels=False)
    print('DECK',u.c.save(ROOT/'deck.json',record),flush=True)
if __name__=='__main__':run()
