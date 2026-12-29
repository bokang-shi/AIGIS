"""Ridge conditioning on molecularly relevant human proteins, leaving the recipient out."""
from types import SimpleNamespace as NS
from pathlib import Path
import numpy as np
from scipy.linalg import eigvalsh
import os
import admit20 as c
BIOLOGY='5bad6af12d4965073929c858e9571dfa5f0401496032dd3c948118ae2d5524cf'
STAMP='37adc5530b2df05ef796db6bc855ef8bc448e4cc931914bee7b8711c7076ec0c'
COUNT=24
FIELDS=('all','signed','active','weak','rot_active','rot_weak','credibility','absolute','support','overlap')
ARMS=('biology','matched','reassigned','sequence','annotation','panel','union','null_union')
HOME=c.STORE/'wave_A'
CACHE=c.CACHE/'wave_A'
def kernels(p):
    """Restore unit diagonal even for masked rows. Explicitly check PSD before using."""
    ids=p['eligible']
    if c.REMOTE:path=Path(os.environ['BIO'])/'inputs/biology.npz'
    else:path=c.OLDIN/'biology.npz'
    names=('seq','esm','family','mf','pathway')
    with np.load(c.pin(path,BIOLOGY),allow_pickle=False)as z:
        pieces=[]
        for name in names:
            u=z[name][np.ix_(ids,ids)].astype('f8')
            assert u.shape==(c.S,c.S) and np.isfinite(u).all() and not u.diagonal().any()
            c.eq(u,u.T)
            pieces.append(u)
    seq,esm,fam,mf,pw=pieces
    s=.32*seq+.34*esm
    a=.13*fam+.13*mf+.08*pw
    panel=.6*p['assay'][5].astype('f8')+.4*p['assay'][1].astype('f8')
    bank={};stats={}
    def append(key,k):
        # All are shrunken Gram matrices or linear blends. Allow rounding or a
        # non-PSD stored channel only after an explicit conservative diagonal correction.
        np.fill_diagonal(k,1.)
        c.eq(k,k.T)
        start=eigvalsh(k,subset_by_index=(0,0),driver='evr')[0]
        gap=max(0.,1.e-5-float(start))
        if gap:
            k/=1.+gap
            np.fill_diagonal(k,1.)
        bank[key]=k
        stats[key]=dict(minimum=start,correction=gap,hash=c.sig(k))
    append('biology',s+a)
    append('sequence',s/.66);append('annotation',a/.34);append('panel',panel)
    for name,perm in (('matched',p['placement']),('reassigned',p['alternative'])):
        c.eq(np.sort(perm),np.arange(c.S))
        k=bank[name]=bank['biology'][np.ix_(perm,perm)]
        stats[name]=dict(hash=c.sig(k),moved=np.sum(perm!=np.arange(c.S)),
             count_log_gap=np.quantile(abs(np.log1p(p['raw'][:,7])-np.log1p(p['raw'][perm,7])),[.5,.9,.99]).tolist())
    for name,replace in [('union','biology'),('null_union','matched')]:
        k=bank[name]=.55*bank[replace]+.45*bank['panel']
        stats[name]=dict(hash=c.sig(k))
    assert set(bank)==set(ARMS)
    return tuple(bank[a]for a in ARMS),stats

def witness(x):
    """Rows [batch, proteins, role, chemistry]. No labels, within-query renormalization or roster dependence."""
    assert x.ndim==4 and x.shape[-2:]==(12,11)
    a=x[:,:,(0,1,2,3,9,10),:7].astype('f8')
    # Support-weighted distances. Similarity and rank carry separate information.
    m=a[...,0,None]
    r=a[...,1:4]
    sim=a[...,4:7]
    z=np.maximum(np.log(953394.)-m-r,0.)
    s=sim*sim*(1.+.14*z)/(1.+r/9.)
    y=2.7*s[...,0]+1.3*s[...,1]+.9*s[...,2]
    assert np.isfinite(y).all() and y.min()>=0.
    return y

def select(y,count=COUNT):
    """The support rank never uses the response sign."""
    assert count<y.shape[1]
    priority=y[...,0]+.35*y[...,1]
    d=np.argsort(-priority,axis=1,kind='stable')[:,:count+1]
    n,b=d.shape
    row=np.arange(n)[:,None]
    direct=y[row,d]
    power=priority[row,d]
    dim=y.shape[1]
    drop=np.full((n,dim),count,int)
    drop[row,d]=np.arange(b)
    noise=.12+.45/(.12+power)
    return NS(d=d,row=row,drop=drop,noise=noise,direct=direct,prior=power)

def project(k,e):
    """Exact leave-out using a Schur complement. k is a correlation matrix."""
    d=e.d;count=d.shape[1]
    a=k[d[:,:,None],d[:,None,:]]
    diag=np.arange(count)
    a[:,diag,diag]+=e.noise
    inv=np.linalg.inv(a)
    # All rows use the same 25x25 inverse. Delete recipient's column and
    # substitute the deleted inverse element, keeping precisely 24 others.
    cross=k[d].swapaxes(-2,-1)
    v=cross@inv
    t=np.arange(k.shape[0])[None,:]
    scale=v[e.row,t,e.drop]/inv[e.row,e.drop,e.drop]
    v-=scale[...,None]*inv[e.row,e.drop,:]
    v[e.row,t,e.drop]=0.
    mu=v@e.direct
    value=np.einsum('ntr,ntr->nt',v,cross)
    leverage=np.abs(v).sum(2)
    pos=np.maximum(v,0.)
    overlap=np.max(np.abs(v),axis=2)
    stim=np.max(pos*e.prior[:,None,:],axis=2)
    assert np.isfinite(mu).all() and np.max(value)<1.00001 and np.min(value)>-1.e-6
    return np.concatenate((mu,np.stack((value,leverage,stim,overlap),2)),2)

def evaluate(bank,x):
    context=select(witness(x))
    v=np.empty((*x.shape[:2],len(bank),len(FIELDS)),np.float16)
    for i,k in enumerate(bank):v[:,:,i]=project(k,context)
    assert np.isfinite(v).all()
    return v

def reference(k,y,rows,donors=COUNT):
    test=select(y,donors)
    out=[]
    for i,t in rows:
        d=[x for x in test.d[i]if x!=t][:donors]
        w=y[i,d];priority=w[:,0]+.35*w[:,1]
        a=k[np.ix_(d,d)]+np.diag(.12+.45/(.12+priority))
        beta=np.linalg.solve(a,k[t,d])
        out.append(np.r_[beta@w,beta@k[d,t],np.sum(abs(beta)),
                          np.max(np.maximum(beta,0.)*priority),np.max(np.abs(beta))])
    return np.asarray(out)
def verify(k,y,count=COUNT):
    z=select(y,count)
    rows=[(i,t)for i in range(len(y))for t in [*z.d[i,:3],z.d[i,-1],np.argmax(z.drop[i]==count),0]]
    idx=tuple(np.asarray(rows).T)
    got=project(k,z)
    ref=reference(k,y,rows,count)
    err=float(np.max(abs(ref-got[idx])))
    assert err<2.e-9,err
    # Force each first donor to the bottom and promote a missing receiver.
    dev=0.
    for t,to in [(z.d[:,0],0.),(np.argmax(z.drop==count,axis=1),42.)]:
        ix=(np.arange(len(t)),t)
        w=y.copy();w[ix]=to
        new=project(k,select(w,count))
        dev=max(dev,float(np.max(abs(new[ix]-got[ix]))))
    assert dev<2.e-9,dev
    q=[-1,0,-1]
    np.testing.assert_allclose(got[q],project(k,select(y[q],count)),rtol=1.e-10,atol=1.e-10)
    return dict(err=err,own_signal_change=dev,comparisons=len(rows))
def fixture():
    rng=np.random.default_rng(8804);v=rng.normal(size=(64,13))
    v/=np.linalg.norm(v,axis=1,keepdims=True);v[1]=v[0]
    k=v@v.T
    x=rng.random((7,64,12,11))
    x[:,17:22]=0;x[0]=0
    for count in (2,8,24):test=verify(k,witness(x),count)
    out=evaluate((k,k.copy()),x)
    c.eq(out[:,:,0],out[:,:,1]);c.eq(out[:1],evaluate((k,k),x[:1]))
    c.log('CONDITIONAL REPLAY',test)
    return test
if __name__=='__main__':fixture()
