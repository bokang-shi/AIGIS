"""Learned chemistry and optional recommendation overlap for a supplied 12-neighbour graph."""
import numpy as np

SOURCES=('ppb4_max','ppb3_mean','conplex')
ARMS=('geometry',)+tuple(p+'_'+name for p in ('self','omit')for name in SOURCES)
PLAN='PUBLIC_REPORT.md'
BITS=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(1).astype('u1')
RANK=np.arange(1.,11.)**-1.2
VIEWS=np.array([.42+.58*.36,.58*.18,.58*.18,.58*.14,.58*.14])


def sources(mode):
    if mode=='geometry':
        return (None,)
    if mode not in ARMS:
        raise ValueError('Unregistered model')
    op,key=mode.split('_',1)
    return (key,)if op=='self'else tuple(m for m in SOURCES if m!=key)


def validate(g):
    if g.clear.dtype!=bool or g.clear.ndim!=1:
        raise ValueError('Bad participation mask')
    n=len(g.clear)
    if g.edge.dtype.kind!='i' or g.edge.shape!=(n,12):
        raise ValueError('Expected signed index array with twelve speakers')
    if (g.edge[~g.clear]!=-1).any()or g.bucket.shape!=(n,)or g.owner.shape!=(n,):
        raise ValueError('Outside graph')
    r=np.flatnonzero(g.clear)
    e=g.edge[r]
    if (e<0).any() or (e>=n).any() or not g.clear[e].all():
        raise ValueError('Missing or disallowed voter')
    if (g.bucket[r,None]!=g.bucket[e]).any() or (g.owner[r,None]==g.owner[e]).any():
        raise ValueError('Cross-library or own vote')
    if (np.diff(np.sort(g.owner[e],axis=1),axis=1)==0).any():
        raise ValueError('Duplicate voter')
    return r


def molecular(fp,g):
    n=len(fp)
    if fp.dtype!=np.uint8 or fp.shape!=(n,5,256) or len(g.clear)!=n:
        raise ValueError('Packed molecular fingerprints required')
    r=validate(g)
    e=g.edge[r]
    nrows=len(r)*12
    i=np.repeat(r,12)
    j=e.ravel()
    bits=BITS[fp].sum(2,dtype='i4')
    mutual=np.empty((nrows,5),'i4')
    for start in range(0,nrows,512):
        s=slice(start,start+512)
        mutual[s]=BITS[fp[i[s]]&fp[j[s]]].sum(2,dtype='i4')
    similarity=mutual/(bits[i]+bits[j]-mutual).clip(min=1)
    overlap=mutual/np.minimum(bits[i],bits[j]).clip(min=1)
    closeness=(similarity*VIEWS).sum(1)
    closest=np.zeros((n,12),'f8')
    closest[r]=np.sort(closeness.reshape(-1,12),axis=1)[:,::-1]
    reverse=g.owner[g.edge[j]]==g.owner[i,None]
    common=(g.owner[g.edge[i]][:,:,None]==g.owner[g.edge[j]][:,None,:]).any(2).sum(1)
    # All neighbourhood statistics use the supplied owner identities, never addresses as values.
    fields=[similarity,overlap,bits[i],bits[j],closeness,similarity.min(1),similarity.max(1),
            reverse.any(1),common]
    for pos in (i,j):
        mix=closest[pos]
        fields.extend([mix[:,0],mix[:,3],mix[:,7],mix[:,11],mix.mean(1),mix.std(1),
            (closeness[:,None]>mix).sum(1),closeness-mix[:,0],closeness-mix.mean(1)])
    out=np.column_stack(fields).astype('f2')
    if not np.isfinite(out).all():
        raise ValueError('Nonfinite chemical evidence')
    return i,j,out


def ranks(order,g):
    if order.dtype.kind!='i'or order.shape!=(len(g.clear),10) or np.any(order<0):
        raise ValueError('Ten signed integer nominations per input required')
    if (np.diff(np.sort(order,axis=1),axis=1)==0).any():
        raise ValueError('Repeated nomination')
    r=validate(g)
    i=np.repeat(r,12)
    j=g.edge[r].ravel()
    match=order[i,:,None]==order[j,None,:]
    def describe(shared):
        return (np.where(shared.any(1),shared.argmax(1)+1,0),
                np.sum(shared*RANK[None,:],axis=1))
    a,b=describe(match[:,0])
    c,d=describe(match[:,:,0])
    same=(match*RANK[None,:,None]*RANK[None,None,:]).sum((1,2))
    public=(match.any(2)*RANK).sum(1)
    partner=(match.any(1)*RANK).sum(1)
    cols=[a,b,c,d,same,public,partner,match.sum((1,2)),match[:,:3,:3].sum((1,2))]
    for stat in (same,public,(a>0).astype('f8')):
        summary=np.zeros((len(g.clear),12))
        summary[r]=np.sort(stat.reshape(-1,12),axis=1)
        for v in (i,j):
            cols.extend((summary[v].mean(1),summary[v,-1],summary[v,-2]))
    out=np.column_stack(cols).astype('f2')
    if not np.isfinite(out).all():
        raise ValueError('Nonfinite recommendation evidence')
    return out


def scores(models,fp,g,order,*,threads=1,background=None):
    """Return weights for exactly the same edge slots. An absent graph leaves all votes zero."""
    i,j,x=background if background is not None else molecular(fp,g)
    out={}
    extended=None
    for key,b in models.items():
        if key=='geometry':
            features=x
        else:
            if extended is None:
                extended=np.column_stack((x,ranks(order,g)))
            features=extended
        z=np.zeros(g.edge.shape,dtype='f4')
        if len(i):
            if features.shape!=(len(i),b.num_feature()):
                raise ValueError('Prediction schema mismatch')
            vals=b.predict(features.astype('f'),num_threads=threads)
            if not np.isfinite(vals).all() or np.any((vals<0)|(vals>1)):
                raise ValueError('Invalid sharing strength')
            z[g.clear]=vals.reshape(-1,12)
        out[key]=z
    return out
