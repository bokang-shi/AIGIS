"""A common, label-free cache. Each fold can index only its own candidates."""
import admit20 as c
import molecule20 as f
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import sys,gc

HISTORY='3ff4e365a7e4e57d80b7c22eac749eee58390972d6d4277f6ac9a03b00a88063'
NAMES=('admit20.py','molecule20.py','field20.py')
def profiles(sm=False):
    h=c.note(c.root()/'history.json',HISTORY)
    assert not h['labels_opened'] and h['contracts']['roster']==c.MASK
    assert h['scripts']['admit20.py']==c.sha(c.HERE/'admit20.py')
    p=c.read(c.pin(c.root()/'history.npz',h['data']))
    assert {k:c.sig(v)for k,v in p.items()}==h['fields']
    c.eq(p['classes'],c.ARMS)
    return p,h
def raw(p,h):
    files=[c.cache()/(k+'.npy')for k in c.ARMS]
    arrays=[np.load(c.pin(t,h['cached'][k]),mmap_mode='r')for t,k in zip(files,c.ARMS)]
    assert all(z.shape==(c.SIZE,c.S,2)and z.dtype==np.float32 for z in arrays)
    return arrays

def address(x,p):
    # Precompute all addresses ever requested by any role solely as an I/O
    # convenience. Each cell's features are a function of that molecule,
    # its single receptor and the frozen historical models. Never feed the
    # expanded address set, its length or other roles' membership to a learner.
    q=p['q'];j=np.arange(len(q))[:,None]
    mask=np.zeros((len(q),c.S+1),bool)
    mask[j,p['top'].reshape(len(q),-1)]=True
    cut=mask.sum()
    for k in range(4):mask[j,x['slate'+str(k)][q]]=True
    i,t=np.nonzero(mask[:,:-1]);keys=(i*c.S+t).astype('i4')
    assert np.all(np.diff(keys)>0) and cut<=len(keys)
    c.log('POOL',len(keys),int(cut))
    return keys
def routes(g,x,panels,p,k):
    ids=x['slate'+str(k)]
    raw=np.where(ids>=0,x['eligible'][ids],-1)
    dst=np.zeros((c.SIZE,72,204),dtype='f2')
    seen=np.zeros(c.SIZE,bool)
    cols=None
    for group in range(4):
        q,received,values,names=g.routes(x,panels,k,group)
        assert len(set(names))==204
        if cols is None:cols=names
        assert names==cols
        safe=x['safe'][q];sel=q[safe]
        ix=np.searchsorted(p['q'],sel)
        c.eq(p['q'][ix],sel)
        assert not seen[ix].any()
        seen[ix]=True
        inv=np.full((len(q),c.T+1),-1,'i2')
        inv[np.arange(len(q))[:,None],received]=np.arange(72)
        order=inv[safe][np.arange(len(sel))[:,None],raw[sel]]
        assert (order>=0).all()
        c.eq(np.take_along_axis(received[safe],order,axis=1),raw[sel])
        usable=np.flatnonzero(safe)
        for off in range(0,len(sel),128):
            a=slice(off,off+128)
            dst[ix[a]]=values.transpose(1,2,0)[usable[a,None],order[a]]
        del values
    assert seen.all()and np.isfinite(dst).all()
    return cols,dst

def serialize(key,v):
    p=c.cache()/(key+'.npy')
    return dict(shape=list(v.shape),dtype=str(v.dtype),
                checksum=c.write(p,lambda f:np.save(f,v,allow_pickle=False)))
def build(test):
    g=c.archive();p,h=profiles();x,panels,q=c.roster(g)
    c.eq(q,p['q']);c.eq(x['eligible'],p['eligible']);c.eq(x['fold'][q],p['fold'])
    top=p['top'];a=raw(p,h)
    def inputs(i):return np.stack([m[i]for m in a],axis=2)
    widths=f.check(p,inputs(slice(0,4)))
    assert widths=={'direct':115,'reports':60,'biology':40,'shuffled':40}
    c.log('SINGLETON',widths)
    keys=address(x,p)
    n=len(keys);bound=np.searchsorted(keys,np.arange(len(q)+1)*c.S)
    assert bound[-1]==n and np.diff(bound).min()>=128
    def segment(first):
        last=min(first+40,len(q));ip=slice(first,last);desc=inputs(ip)
        c.eq(top[ip],f.supports(p,desc))
        pick=slice(bound[first],bound[last]);item=keys[pick]
        row=item//c.S-first;target=item%c.S
        fields=f.public_features(p,desc,row,target)
        for k,v in fields.items():z[k][pick]=v
        return int(len(item))
    chunks=list(range(0,len(q),40))
    if test:chunks=chunks[:16]
    stop=bound[min(40*len(chunks),len(q))];z={k:np.empty((stop,w),'f2')for k,w in widths.items()}
    with ThreadPoolExecutor(max_workers=c.THREADS)as pool:
        total=0
        for idx,rows in enumerate(pool.map(segment,chunks)):
            total+=rows
            if idx%75==0:c.log('CALCULATED',idx,total)
    assert total==stop
    for arm in z:assert np.isfinite(z[arm]).all()
    c.log('PROFILES READY',total)
    if test:
        names,raw0=routes(g,x,panels,p,0)
        c.log('TRIAL',c.sig(raw0),len(names));return
    assert total==n
    fields={'keys':serialize('keys',keys)}
    for k in widths:fields[k]=serialize(k,z.pop(k))
    del z;gc.collect()
    def native(j):
        names,run=routes(g,x,panels,p,j)
        out=serialize('native'+str(j),run)
        c.log('NATIVE',j,out)
        return names,out
    with ThreadPoolExecutor(max_workers=min(4,c.THREADS))as pool:bundles=list(pool.map(native,range(4)))
    for j,(names,rec)in enumerate(bundles):
        assert names==bundles[0][0]
        fields['native'+str(j)]=rec
    receipt=c.save(c.root()/'features.json',dict(registered=HISTORY,source=c.code(NAMES),
                  labels_opened=False,keys=c.sig(keys),names=bundles[0][0],files=fields))
    c.log('FEATURES SEALED',receipt)
if __name__=='__main__':
    with c.threadpool_limits(1):
        build('--trial'in sys.argv)

