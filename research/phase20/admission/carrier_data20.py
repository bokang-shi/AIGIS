"""Role-excluded training tables for message passing."""
from types import SimpleNamespace as NS
import gc
import numpy as np
import admit20 as c
import incidence_inputs20 as source
import insert_inputs20 as ins
import expert_data20 as d
import carrier_graph20 as net

ROOT=c.STORE/'carrier_A'
MODEL=c.MODEL/'carrier_A'
def data(index):
    m=c.note(source.ROOT/'index.json',index)
    assert m['inputs']==source.SUPPORT and not m['labels']and m['source']==c.code(source.SOURCE)
    a=d.archives(source.SUPPORT)
    files={k:c.pin(source.ROOT/k,v)for k,v in m['files'].items()}
    v=c.read(files['frequency.npz'])
    for name in ('q','eligible','keys','fold','placement'):c.eq(v[name],a.p[name])
    a.profile=np.load(files['profile.npy'],mmap_mode='r')
    a.history=np.load(files['features.npy'],mmap_mode='r')
    assert a.profile.shape==(len(v['keys']),12)and a.history.shape==(*a.profile.shape,6)
    a.breadth=v['breadth']
    a.index=index
    return a
def intersect(eligible,compact,z):
    slots,pri=net.registration(eligible,z['ids'],z['entry'],z['priority'])
    r=np.arange(len(slots))[:,None]
    inv=np.full((len(slots),c.S+1),-1,'i2')
    inv[r,slots]=np.arange(net.WIDTH)
    d=inv[r,compact]
    keep=(compact>=0)&(d>=0)
    c.eq(slots[r,d][keep],compact[keep])
    original=np.where(compact>=0,eligible[compact],-1)
    vis=(z['ten'][:,:,None]==original[:,None,:]).any(2)
    if not (keep.sum(1)>=10).all():raise ValueError('Fewer than ten matched candidates')
    return np.where(keep[:,:,None],pri[r,d],0.).astype('f'),keep,vis
def matrix(a,k):
    # 204 original and 16 direct chemistry features. The prior 20 graph channels,
    # exposure panel and alternative role addresses are not made visible here.
    stack=np.empty((len(a.q),72,220),'f2')
    def accept(j,z):
        stack[j]=z[:,:,:220]
    r=d.role(a,k,accept)
    assert np.isfinite(stack).all()
    prior=np.zeros((*r.compact.shape,2),'f')
    r.compact=r.compact.copy()
    r.archive=c.sig(r.compact)
    r.overlap=[]
    for g in range(4):
        ix=np.flatnonzero(a.p['fold']==g)
        q=ins.read(a.x,a.q,k,g)
        c.eq(q['q'],a.q[ix])
        p,keep,vis=intersect(a.p['eligible'],r.compact[ix],q)
        prior[ix]=p
        r.overlap.append(dict(fold=g,rows=len(ix),historical=int((r.compact[ix]>=0).sum()),
          teacher=int((q['ids']>=0).sum()),shared=int(keep.sum()),minimum=int(keep.sum(1).min()),
          leaders=int(vis[:,0].sum()),ten=int(vis.sum()),omitted_active=int(((r.y[ix]>0)&~keep).sum()),
          omitted_weak=int(((r.y[ix]<0)&~keep).sum()),membership=c.sig(keep)))
        if k==g:assert vis.all() and keep.sum(1).min()>=49
        r.compact[ix]=np.where(keep,r.compact[ix],-1)
    stack[r.compact<0]=0.
    r.y[r.compact<0]=0
    c.log('PAIR OVERLAP',k,[(p['shared'],p['minimum'],p['ten'])for p in r.overlap])
    assert np.isfinite(prior).all()
    r.teacher=prior
    r.raw=stack
    r.k=k
    return r
def application(a,rows,ids):
    z=ins.live_input(a.q,a.p['eligible'])
    x=dict(ids=z['ids'][rows],entry=z['entry'][rows],priority=z['utility'][rows])
    return net.reindex(a.p['eligible'],ids,x)
def edge_rows(a,r,sl):
    ids=r.compact[sl]
    row=np.arange(len(a.q),dtype='i4')[sl]
    wanted=row[:,None]*c.S+ids
    pos=np.searchsorted(a.p['keys'],wanted)
    c.eq(a.p['keys'][pos[ids>=0]],wanted[ids>=0])
    h=a.history[pos]
    p=a.profile[pos]
    h[ids<0]=0
    p[ids<0]=-1
    return ids,p,h
def links(a,r):
    b=net.Builder(d.biological(a.p['eligible']),a.p['placement'],a.breadth,c.THREADS)
    sample=np.array([7,11,len(a.q)//2,len(a.q)-1],int)
    proof=net.fixture(b,*edge_rows(a,r,sample))
    output={}
    for j in range(0,len(a.q),640):
        sl=slice(j,j+640)
        z=net.Builder.map(b,*edge_rows(a,r,sl))
        for name,val in vars(z).items():
            if name not in output:output[name]=np.empty((len(a.q),*val.shape[1:]),val.dtype)
            output[name][sl]=val
    r.graph=NS(**output)
    r.graph_checks=dict(fixture=proof,toolchain=b.toolchain,
           signatures={n:c.sig(v)for n,v in output.items()})
    c.log('LINK TEST',r.k,proof,'TOTALS',output['audit'].sum(0).tolist())
    gc.collect()
def prepare(index,k):
    a=data(index)
    c.log('CARRIER DATA',k,len(a.q))
    r=matrix(a,k)
    c.log('CARRIER PRIOR',k,int(r.train.sum()),int((~r.train).sum()))
    links(a,r)
    return a,r
