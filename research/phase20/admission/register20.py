"""Build a query-independent relation library and reuse the three full historical logits."""
import admit20 as c
from admit20 import S,N,SIZE,NS,ARMS,REMOTE
from scipy.sparse import csr_matrix
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import os
GRAPHS=('sequence','structure','cross','relay')
PROPS=('reports','signed','active','discord','broad','combined')
SEED=873129
def history(t,ptr,a):
    # Source labels have distinct meanings. B is exposure only.
    assert len(t)==len(a)==ptr[-1] and (np.diff(ptr)>0).all() and t.min()>=0 and t.max()<S
    cp=(a&15)!=0;pos=(a&5)!=0;neg=(a&10)!=0
    w=(a&96)!=0;wp=(a&32)!=0;wn=(a&64)!=0;b=(a&16)!=0
    code=np.column_stack([cp,pos&~neg,neg&~pos,w,wp&~wn,wn&~wp,b])
    measured=cp|w
    anyreport=measured|b
    active=(pos&~neg)|(~cp&wp&~wn)
    weak=(neg&~pos)|(~cp&wn&~wp)
    assert anyreport.all()and not (active&weak).any()
    raw=np.column_stack([np.bincount(t[m],minlength=S)for m in code.T]+
                        [np.bincount(t[m],minlength=S)for m in (anyreport,measured,active,weak)])
    assert (raw[:,7]>0).all()
    total=np.diff(ptr)
    # A large panel contributes less to each pair of receptors.
    wt=np.repeat(1./np.sqrt(total),total).astype('f')
    def sparse(mask):
        z=csr_matrix((mask*wt,t,ptr),shape=(len(total),S),copy=True)
        z.sum_duplicates();assert z.nnz==len(t)
        z.eliminate_zeros();return z
    def cosine(a,b=None):
        if b is None:b=a
        da=np.asarray(a.power(2).sum(axis=0)).ravel()
        db=np.asarray(b.power(2).sum(axis=0)).ravel()
        p=(a.T@b).toarray()/np.sqrt((da[:,None]+1.25)*(db[None,:]+1.25))
        np.fill_diagonal(p,0.)
        assert np.isfinite(p).all() and p.min()>=0.
        return p.astype('f')
    sx=sparse(active);sw=sparse(weak)
    matrix=[cosine(sparse(cp)),cosine(sparse(measured)),cosine(sx),cosine(sw,sx),
            cosine(sparse(b|w)),cosine(sparse(anyreport))]
    priors=np.column_stack([np.log1p(raw), (raw[:,1]+2.)/(raw[:,1]+raw[:,2]+4.),
                      (raw[:,4]+2.)/(raw[:,4]+raw[:,5]+4.), (raw[:,9]+2.)/(raw[:,9]+raw[:,10]+4.)])
    return np.stack(matrix,axis=0),priors.astype('f'),raw

def donors(raw,z,seed):
    """Move complete vertices between similar-exposure receptors before reading any query labels."""
    rng=np.random.default_rng(seed)
    x=np.column_stack([np.log1p(raw[:,[0,3,6,7,8]]),np.log1p((z>0).sum(2)).T*.44])
    x[:,3]*=1.8
    alive=np.arange(S)
    groups=np.packbits((z.max(2)>0.).T,axis=1).ravel()
    send=alive.copy()
    for bucket in np.unique(groups):
        slots=alive[groups==bucket]
        if len(slots)<2:continue
        order=rng.permutation(slots)
        queue=np.ones(len(order),bool)
        for i,source in enumerate(order):
            if not queue[i]:continue
            queue[i]=False
            opts=np.flatnonzero(queue)
            labels=order[opts]
            d=np.sum((x[source]-x[labels])**2,1)
            ranked=np.argsort(d*rng.uniform(.75,1.25,len(d)))
            count=2 if len(opts)==2 else 1
            pair=opts[ranked[:count]]
            assert len(pair)>0
            queue[pair]=False
            pool=np.r_[source,order[pair]]
            send[pool]=np.roll(pool,1)
    c.eq(np.sort(send),alive);c.eq(groups[send],groups)
    return send.astype('i2')

def collect(x,q):
    place=c.OLDIN/'profiles/late_inputs.npz' if REMOTE else c.LOCAL/'profiles/late_inputs.npz'
    bank=c.read(c.pin(place,c.PROFILES),'ptr','target','roles','eligible','q','fold')
    c.eq(bank['q'],q);c.eq(bank['eligible'],x['eligible'])
    c.eq(bank['fold'],x['fold'][q])
    hm,priors,width=history(bank['target'],bank['ptr'],bank['roles'])
    c.log('HISTORY',len(bank['ptr'])-1,len(bank['roles']),hm.shape,priors.shape)
    data=c.note(c.FORMER/'summary/relay/paths.json',c.PATHS)
    assert not data['benchmark_labels']
    raw=c.read(c.pin(c.FORMER/'relay/paths.npz',data['archive']),'eligible','seq','cavity','internal','exterior')
    c.eq(x['eligible'],raw.pop('eligible'))
    for key,val in raw.items():
        assert c.sig(val)==data['comparison']['graphs'][key]['digest']
        assert val.shape==(S,S) and np.isfinite(val).all() and (val>=0.).all() and not val.diagonal().any()
    z=np.stack(list(raw.values()),axis=0).astype('f')
    a=donors(width,z,SEED);b=donors(width,z,SEED+13)
    assert np.sum(a==np.arange(S))<10 and np.sum(b==np.arange(S))<10
    c.log('REASSIGNMENT',np.sum(a!=np.arange(S)),np.sum(b!=np.arange(S)),np.sum(a==b),
          np.round(np.quantile(abs(priors[a,7]-priors[:,7]),[.5,.9,.99]),3))
    return dict(assay=hm,static=priors,raw=width,network=z,placement=a,alternative=b)

def main():
    g=c.archive()
    x,m,q=c.roster(g)
    out=c.root();tmp=c.cache()
    qmap=np.full(N,-1,'i4');qmap[q]=np.arange(len(q))
    receipt=dict(approved_queries=c.sig(q),eligible=c.sig(x['eligible']),labels_opened=False,
          contracts=dict(slates=g.SLATES,roles=g.ROLES,prior=c.RELEASE,live=c.LIVE,profiles=c.PROFILES,
                         roster=c.MASK,paths=c.PATHS,seeds=[SEED,SEED+13]),
          scripts=c.code(['register20.py','admit20.py','PROTOCOL.md']))
    data=collect(x,q)
    # Each row's class forecasts depend only on that molecule and frozen history.
    # They have no supervised role cross-connection. Native slates remain role-specific.
    def arm(key):
        z,d,r=c.catalogue(key,q,x['eligible'])
        address=tmp/(key+'.npy')
        h=c.write(address,lambda f:np.save(f,z,allow_pickle=False))
        c.eq(np.load(c.pin(address,h),mmap_mode='r'),z)
        c.log('SCORES',key,z.shape,float(z.min()),float(z.max()))
        return h,r,d
    with ThreadPoolExecutor(max_workers=min(3,c.THREADS))as pool:codes=list(pool.map(arm,ARMS))
    receipt['cached']={key:codes[i][0]for i,key in enumerate(ARMS)}
    roster=np.stack([a[1]for a in codes],axis=2)
    delta=np.stack([a[2]for a in codes],axis=2)
    unions=np.zeros((len(q),S+1),bool)
    rows=np.arange(len(q))[:,None]
    unions[rows,roster.reshape(len(q),-1)]=True
    assert not unions[:,-1].any()
    counts=unions.sum(1)
    receipt['unique']=dict(total=int(counts.sum()),minimum=int(counts.min()),maximum=int(counts.max()))
    c.log('UNION',receipt['unique'])
    baseline=c.anchor();inv=np.full(c.T,-1,'i2')
    inv[x['eligible']]=np.arange(S)
    missing={}
    for key,orig in baseline.items():
        ids=inv[orig[q]]
        assert (ids>=0).all()
        wider=unions.copy()
        for i in range(4):
            ix=np.flatnonzero(x['fold'][q]==i)
            wider[ix[:,None],x['slate'+str(i)][q[ix]]]=True
        missing[key]=int(np.sum(~wider[rows,ids]))
    receipt['external_incumbents']=missing
    # The signed incumbent is deliberately omitted from the training archive.
    data.update(q=q,eligible=x['eligible'],top=roster,delta=delta,classes=np.asarray(ARMS),
                channels=np.asarray(PROPS+GRAPHS),groups=x['groups'][q],fold=x['fold'][q])
    receipt['fields']={k:c.sig(v)for k,v in data.items()}
    receipt['data']=c.store(out/'history.npz',data,False)
    h=c.save(out/'history.json',receipt)
    assert c.note(out/'history.json',h)['data']==receipt['data']
    c.log('FROZEN',h,receipt['data'],missing)

if __name__=='__main__':
    with c.threadpool_limits(1):main()

