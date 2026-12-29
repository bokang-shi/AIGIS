"""Fit anonymous historical pair models on local chemical environments.

Models use no receptor index, paper, development sign or membership to
weight a molecular environment. A sign is available only from a historical
compound active at one nominated target and measured weak at the other.
Both the historical contrast set and the projection requests are sealed.
"""
from isomer_experts22 import inputs
from isomer_panels22 import memory,csr_matrix,LOWER,MINORITY
from local_environments22 import LOCATION,KINDS,ORIGIN,STEP
from vault import *
import argparse
INVENTORY='41aba1158d04fc054e9590749cac6ee2f4e64046af1046e830ec53f3e4ff4c41'
def inventory():
    doc=file(check(LOCATION/'complete.json',INVENTORY))
    check(HERE/'local_environments22.py',doc['source'])
    assert doc['input']==ORIGIN and doc['methods']==list(KINDS)
    ordered=[check(LOCATION/key,h)for key,h in sorted(doc['packets'].items())]
    return ordered
def matrix(items,kind,n):
    channels=[kind+'_'+k for k in ('count','item','weight')]
    def packets():
        for path in items:
            a,b,c=read(path,*channels).values()
            assert len(a)<=STEP and a.sum()==len(b)==len(c)and a.min()>0
            yield a,b,c
    lengths=np.empty(n,'i4')
    ptr=0
    for a,b,c in packets():
        lengths[ptr:ptr+len(a)]=a;ptr+=len(a)
    assert n==ptr
    m=lengths.sum()
    col=np.empty(m,'u8');val=np.empty(m,'u2')
    ptr=0
    for a,b,c in packets():
        col[ptr:ptr+len(b)]=b;val[ptr:ptr+len(b)]=c;ptr+=len(b)
    assert ptr==m and val.min()>0
    keys=np.unique(col)
    index=np.empty(m,'i4')
    for i in range(0,len(col),131072):
        part=slice(i,i+131072)
        index[part]=np.searchsorted(keys,col[part])
    ptr=np.r_[0,lengths.cumsum()].astype('i4')
    m=csr_matrix((val,index,ptr),shape=(n,len(keys)))
    assert m.nnz==len(col)and m.has_canonical_format
    return m
def expand(x):
    # A soft count kernel, plus occurrence above successive abundance
    # thresholds. Each activation can fire at most once per ligand.
    hist=x.indices
    col,back=np.unique(hist,return_inverse=True)
    m=len(col)
    sizes=np.diff(x.indptr)
    row=np.repeat(np.arange(x.shape[0],dtype='i4'),sizes)
    part=back.ravel().astype('i4')
    r=[row];c=[part]
    for j,t in enumerate((2,3,5),1):
        use=x.data>=t
        if not np.any(use):break
        r.append(row[use]);c.append(part[use]+m*j)
    def stack(v):return np.concatenate(v)if len(v)>1 else v[0]
    r=stack(r);c=stack(c)
    A=csr_matrix((np.ones(len(r),'f'),(r,c)),shape=(x.shape[0],4*m))
    weights=np.array([1.,.67,.52,.40],'f').repeat(m)
    B=csr_matrix((np.sqrt(x.data,dtype='f'),part,x.indptr),shape=(x.shape[0],m))
    return A,weights,B
def contrast(A,w,n,y,scaffold):
    # Jeffreys-smoothed likelihood ratios. In the presence-only pool we
    # require at least two historical witnesses for a motif to contribute.
    hist=A[:n];req=A[n:]
    inv,count=np.unique(scaffold,return_inverse=True,return_counts=True)[1:]
    block=1./np.sqrt(count[inv.ravel()])
    trials=np.stack((y>0,y<0),axis=1).astype('f')
    x=hist.T@np.c_[trials,trials*block[:,None]]
    raw=trials.sum(0)
    eff=trials.T@block
    def stats(c,t):
        p,q=((c+.5)/(t+.1e1)).T
        valid=(c.sum(1)>=2)&(c.sum(1)<t.sum()-.5)
        j=(p-q)*valid
        r=np.log(p/q)*valid
        s=np.log((1.-p)/(1.-q))*valid
        return j,r,s
    j,r,s=stats(x[:,:2],raw)
    jb,rb,sb=stats(x[:,2:],eff)
    # Reliability and novelty reduce support from generic fragments.
    val=x[:,:2].sum(1)
    z=np.sqrt((val+.5)*(n-val+.5)/(n+1))
    eta=(val>=2)&(val<n)
    resp=np.maximum(0.,np.sign(j)*jb)
    rare=np.sqrt(np.abs(j)*resp)
    rel=np.minimum(1.,z/1.65)*eta
    importance=w*rel
    def score(mean,inc,q):
        # Normalized vote on local motifs present in the query.
        return (req@(mean*inc))/(q+req@inc)
    f=score(j,importance*rare,.08)
    g=score(np.tanh(r/2.),importance*rare,.08)
    rbscore=score(np.tanh(rb/2.),importance*rare,.08)
    # Positive versus negative evidence, with equal opportunity even if
    # historical differences in class counts are large.
    witness=importance*rare*np.tanh(r/2.)
    def maxima(direction):
        weights=witness[req.indices]*direction
        return np.maximum(0.,np.maximum.reduceat(weights,req.indptr[:-1]))
    high=maxima(1.);low=maxima(-1.)
    u=importance*rare
    total=(req@((r-s)*u)+(s*u).sum())/(.10+u.sum())
    robust=(req@((rb-sb)*u)+(sb*u).sum())/(.10+u.sum())
    explain=(req@(u*np.sign(r)*np.abs(r)**2))/(.12+req@(u*np.abs(r)))
    return dict(delta=f,present=g,block=rbscore,strong=high-low,peak=np.maximum(high,low),
        mass=high+low,absent=np.tanh(total),robust=np.tanh(robust),
        vote=np.tanh(explain/2.),support=req@u),rare*importance
def proximity(B,n,y):
    a=B[n:];b=B[:n]
    xy=(a@b.T).toarray()
    xx=np.asarray(a.multiply(a).sum(1))
    yy=np.asarray(b.multiply(b).sum(1)).T
    overlap=xy/np.maximum(.00001,xx+yy-xy)
    contain=xy/np.sqrt(np.maximum(.00001,xx*yy))
    def edge(x):return x[:,y>0].max(1)-x[:,y<0].max(1)
    def average(x,temp):
        a=np.exp(temp*(x-x.max(1,keepdims=True)))
        return (a@y)/np.maximum(.00001,a.sum(1))
    def centre(x):return x[:,y>0].mean(1)-x[:,y<0].mean(1)
    a=overlap[:,y>0].max(1);b=overlap[:,y<0].max(1)
    return dict(edge=a-b,similarity=np.maximum(a,b),angle=edge(contain),
        centroid=centre(overlap),knn=average(overlap,24.),cosine=average(contain,44.))
def estimates(M,y,scaffold,strict):
    ix=np.r_[strict,np.ones(M.shape[0]-len(y),bool)]
    y=y[strict]
    A,w,B=expand(M[ix])
    n=len(y)
    fields,weights=contrast(A,w,n,y,scaffold[strict])
    fields.update(proximity(B,n,y))
    # Restrict local similarity to motifs that express a directional
    # preference among the historical training molecules.
    A.data=np.sqrt(weights[A.indices]).astype('f')
    fields.update({'weighted_'+k:v for k,v in proximity(A,n,y).items()})
    return fields
def fit(kind,packets,d,subset):
    name='disjoint'if not subset else 'strict'
    folder=LOCATION/name
    path=folder/(kind+'.npz')
    recipe=dict(issuer=sha(Path(__file__)),inventory=INVENTORY,panel=ORIGIN,channel=kind,filter=name)
    if path.with_suffix('.json').exists():
        rec=file(path.with_suffix('.json'))
        assert recipe==rec['recipe']
        check(path,rec['output'])
        return sha(path.with_suffix('.json'))
    start=time.time()
    M=matrix(packets,kind,len(d.address))
    log('channel',name,kind,M.shape,M.nnz)
    memory('matrix')
    result={};valid=np.zeros(len(d.query),bool)
    for i,code in enumerate(d.pair):
        train=slice(*d.ptr[i:i+2]);probe=slice(*d.requests[i:i+2])
        sel=d.strict[train]if subset else np.ones(d.ptr[i+1]-d.ptr[i],bool)
        y=d.polarity[train].astype('f')
        if sel.sum()<LOWER or min((y[sel]>0).sum(),(y[sel]<0).sum())<MINORITY:
            assert subset
            continue
        rows=np.r_[d.training[train],d.probe[probe]]
        pred=estimates(M[rows],y,d.scaffold[train],sel)
        if not result:result={k:np.zeros(len(d.query),'f')for k in pred}
        for k,a in pred.items():result[k][probe]=a
        valid[probe]=True
        if i and i%1300==0:log('fitted',i,len(d.pair),round(time.time()-start,1))
    assert all(np.isfinite(v).all()for v in result.values())
    npz(path,valid=valid,**result)
    report(path.with_suffix('.json'),dict(recipe=recipe,output=sha(path),examples=int(valid.sum()),
        structure=list(M.shape),entries=M.nnz,slots={k:sig(a)for k,a in result.items()}))
    memory(kind);log('complete',kind,int(valid.sum()),round(time.time()-start,2))
    return sha(path.with_suffix('.json'))
def run(args):
    d,h=inputs();assert h==ORIGIN
    files=inventory()
    receipts={}
    for label in args.channels or KINDS:
        receipts[label]=fit(label,files,d,args.strict)
        gc.collect()
    if set(receipts)==set(KINDS):
        p=LOCATION/('strict'if args.strict else'disjoint')/'complete.json'
        report(p,dict(issuer=sha(Path(__file__)),origin=h,inventory=INVENTORY,files=receipts))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('channels',nargs='*')
    parser.add_argument('--strict',action='store_true')
    run(parser.parse_args())
