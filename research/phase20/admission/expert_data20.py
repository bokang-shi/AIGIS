"""Outer-role training matrices and immutable chemistry-conditioned inputs."""
from types import SimpleNamespace as NS
from pathlib import Path
import numpy as np
import admit20 as c
import wave20 as w
import expert_model20 as e
import gc,os

ROOT=c.STORE/'expert_A'
REGISTRY='e5c2d2280e71746da361123bf2923a9fbaf8996ff9ae3c12de9a9ca4a8541ee0'
def archives(token):
    r=c.note(ROOT/'support.json',token)
    assert not r['labels_opened']and r['contracts']==c.PROFILES
    assert r['source']==c.code(r['source'])
    p=c.read(c.pin(ROOT/'support.npz',r['scores']))
    assert {k:c.sig(x)for k,x in p.items()}==r['fields']
    assert len(p['keys'])==len(p['signals'])==1534590
    assert p['signals'].shape[1:]==(46,)and np.diff(p['keys']).min()>0
    cols=c.note(c.root()/'features.json',REGISTRY)
    assert not cols['labels_opened']
    g=c.archive();x,d,q=c.roster(g)
    c.eq(p['eligible'],x['eligible']);c.eq(p['q'],q);c.eq(p['fold'],x['fold'][q])
    c.eq(np.sort(p['placement']),np.arange(c.S))
    return NS(token=token,p=p,g=g,x=x,panels=d,q=q,names=cols['names'])
def biological(eligible):
    """Only sequence, representation, family, function and pathway similarities."""
    path=(Path(os.environ['BIO'])/'inputs' if c.REMOTE else c.OLDIN)/'biology.npz'
    out=np.zeros((c.S,c.S),'f8')
    with np.load(c.pin(path,w.BIOLOGY),allow_pickle=False)as z:
        for k,scale in [('seq',.32),('esm',.34),('family',.13),('mf',.13),('pathway',.08)]:
            out+=scale*z[k][np.ix_(eligible,eligible)].astype('f8')
    # No self edges are consulted by the attention operator.
    assert np.isfinite(out).all()and not out.diagonal().any()
    c.eq(out,out.T)
    return out.astype('f2')

def role(a,k,accept):
    """Stream route blocks to the caller; neither held labels nor other roles are passed."""
    q=a.q;f=a.p['fold']
    compact=a.x[f'slate{k}'][q]
    assert (compact>=-1).all() and (compact>=0).sum(1).min()>=10
    src=np.where(compact<0,-1,a.p['eligible'][compact])
    seen=np.zeros(len(q),bool);proof=[]
    for g in range(4):
        u,t,m,names=a.g.routes(a.x,a.panels,k,g)
        assert names==a.names
        good=np.flatnonzero(a.x['safe'][u])
        ix=np.searchsorted(q,u[good])
        c.eq(q[ix],u[good]);assert (f[ix]==g).all()and not seen[ix].any()
        seen[ix]=True
        inv=np.full((len(u),c.T+1),-1,'i2')
        inv[np.arange(len(u))[:,None],t]=np.arange(72)
        order=inv[good[:,None],src[ix]]
        assert order.min()>=0
        c.eq(t[good[:,None],order],src[ix])
        for start in range(0,len(ix),192):
            sl=slice(start,start+192)
            r=ix[sl]
            ids=compact[r]
            key=(r[:,None]*c.S+ids).astype('i4')
            lookup=np.searchsorted(a.p['keys'],key).clip(0,len(a.p['keys'])-1)
            c.eq(a.p['keys'][lookup][ids>=0],key[ids>=0])
            inputs=np.empty((*ids.shape,e.NATIVE+e.SUPPORT),'f2')
            inputs[:,:,:e.NATIVE]=m.transpose(1,2,0)[good[sl,None],order[sl]]
            inputs[:,:,e.NATIVE:]=a.p['signals'][lookup]
            inputs[ids<0]=0.
            assert np.isfinite(inputs).all()
            proof.append(c.sig(inputs))
            accept(r,inputs)
        del m;gc.collect()
    assert seen.all()
    tr,y,count=c.registered_training(a.g,a.x,k)
    tr=tr[q];y=y[q[:,None],compact.clip(0)]
    y[compact<0]=0
    count=count[q]
    assert (tr==(f!=k)).all() and not np.any(y[~tr]) and not np.any(count[~tr])
    g=a.x['groups'][q]
    wt=(1.+np.bincount(g)[g]/48.)**(-.51)
    assert not np.intersect1d(g[tr],g[~tr]).size
    return NS(compact=compact,train=tr,y=y,count=count,weight=wt.astype('f'),proof=proof)
def proofs(r):
    return dict(ids=c.sig(r.compact),labels=c.sig(r.y),positions=c.sig(r.train),
       count=c.sig(r.count),weight=c.sig(r.weight),label_sum=np.bincount((r.y[r.train]+1).ravel()).tolist(),
       held_rows=int((~r.train).sum()),held_labels=0,blocks=r.proof)

