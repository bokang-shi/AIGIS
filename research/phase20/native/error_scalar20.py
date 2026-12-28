"""Compressed estimates of the chemical structure of posterior errors.

The only saved fit inputs for serving are coefficients, target moments and a
fixed projection recipe. The code neither indexes records by identity nor
retrieves previous test cases.
"""
from types import SimpleNamespace as Result
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.special import expit,softmax
import tail_score20 as s
from tail_score20 import sig,sha,demand,SIZE

SEED=618931
DIM=1280
OUTPUTS=5
EXTRA=16
BONUS=2*EXTRA
PENALTY=1.75


def project(fp):
    demand(fp.ndim==3 and fp.shape[1:]==(5,256)and len(fp)>0 and fp.dtype==np.uint8,
           'Packed molecular inputs required')
    rng=np.random.default_rng(SEED)
    transform=[rng.permutation(2048)for _ in range(5)]
    signs=rng.integers(0,2,size=(5,2048),dtype='i1')*2-1
    features=np.ones((len(fp),DIM+1),'f')
    for lo in range(0,len(fp),256):
        ix=slice(lo,lo+256)
        for t in range(5):
            bits=np.unpackbits(fp[ix,t],axis=1)
            width=np.sqrt(np.maximum(1,bits.sum(1,dtype='i4'))*5.).astype('f')
            signed=bits[:,transform[t]].astype('i1')*signs[t]
            z=signed.reshape(len(bits),8,256).sum(1,dtype='i2')
            features[ix,t*256:(t+1)*256]=z/width[:,None]
    demand(np.isfinite(features).all(),'Projection failed')
    return features


def responses(basic,y):
    """Five per-protein response variables. The sign error excludes unknowns."""
    labels=np.asarray(y)
    demand(labels.shape==basic.shape[:2] and labels.dtype.kind=='i' and
           labels.min()>=-1 and labels.max()<=1,'Unrecognized labels')
    a=(labels>0).astype('f')
    reported=(labels!=0).astype('f')
    mass=a/np.maximum(1.,a.sum(1,keepdims=True))
    share=reported/np.maximum(1.,reported.sum(1,keepdims=True))
    protein=expit(basic[:,:,9])
    protein/=protein.sum(1,keepdims=True)
    survey=softmax(basic[:,:,3],axis=1)
    res_a=mass-protein*(a.sum(1,keepdims=True)>0)
    res_m=share-survey*(reported.sum(1,keepdims=True)>0)
    res_sign=a-reported*expit(basic[:,:,4])
    demand((res_sign[labels==0]==0.).all(),'Unknown response used as a weak sign')
    return np.stack([mass,share,res_a,res_m,res_sign],axis=-1)


def rotation(labels,seed):
    """Reassign complete pharmacology rows without changing any marginal count."""
    rng=np.random.default_rng(seed)
    counts=np.stack([(labels>0).sum(1),(labels<0).sum(1)],axis=1)
    # Preserve exact multiplicity whenever at least two rows share it.
    _,key=np.unique(counts,axis=0,return_inverse=True)
    single=[]
    parts=[]
    for k in np.unique(key):
        rows=np.flatnonzero(key==k)
        if len(rows)==1:single.extend(rows.tolist())
        else:parts.append(rows)
    if len(single)==1:
        single.extend(min(parts,key=len).tolist())
        parts=[chunk for chunk in parts if chunk[0] not in single]
    if single:parts.append(np.asarray(single,dtype=int))
    order=np.arange(len(labels))
    for rows in parts:
        i=rng.permutation(rows)
        order[i]=np.roll(i,1)
    demand(np.all(order!=np.arange(len(labels)))and np.all(np.sort(order)==np.arange(len(labels))),
           'Improper negative control')
    return order,int(np.any(counts[order]!=counts,axis=1).sum())


def ridge(chemistry,aims,order):
    """Centered primal ridge. Fit aligned and reassigned arms with one solver."""
    n=len(chemistry)
    demand(chemistry.shape==(n,DIM+1) and aims.shape==(n,SIZE,OUTPUTS) and
           n>100 and (chemistry[:,-1]==1).all(),'Unexpected training block')
    x=chemistry[:,:-1].astype('f8')
    center=x.mean(0)
    x-=center
    gram=x.T@x
    gram.flat[::DIM+1]+=PENALTY
    matrix=cho_factor(gram,lower=True)
    scale=cho_solve(matrix,x.T)
    demand(np.max(np.abs(gram@scale[:,:9]-x[:9].T))<1e-10,'Ill-conditioned chemical ridge')
    # Compute each set of classes in a fixed order. The intercept follows by
    # subtracting the projection of the training mean from the response mean.
    means=aims.mean(0,dtype='f8')
    second=np.square(aims).mean(0,dtype='f8')
    summary=np.stack([means,second],axis=-1).astype('f')
    models=np.empty((DIM+1,SIZE,OUTPUTS,2),'f')
    for arm,src in enumerate((np.arange(n),order)):
        t=aims[src].reshape(n,-1).astype('f8')
        t-=means.ravel()
        result=scale@t
        probe=gram@result[:,:13]-x.T@t[:,:13]
        demand(np.max(np.abs(probe))<1.e-8,'Inexact response fit')
        models[-1,:,:,arm]=means-(center@result).reshape(SIZE,OUTPUTS)
        models[:-1,:,:,arm]=result.reshape(DIM,SIZE,OUTPUTS)
    demand(np.isfinite(models).all(),'Nonfinite coefficient')
    return models,summary


def predicted(x,model):
    """Accumulate every molecule's score in the same coefficient order.

    A padded matrix product on the same 64 queries can still switch
    accumulation order for different vector lanes. Use an unoptimized tensor
    contraction of one contiguous query at a time with independent outputs.
    """
    demand(model.shape==(DIM+1,SIZE,OUTPUTS,2)and x.shape[1]==DIM+1 and
           len(x)<=s.BATCH and len(x)>0,'Invalid block')
    authority=np.ascontiguousarray(model.reshape(DIM+1,-1))
    answer=np.empty((len(x),authority.shape[1]),np.float32)
    for slot,row in enumerate(x):
        np.einsum('d,df->f',np.ascontiguousarray(row),authority,out=answer[slot],optimize=False)
    return answer.reshape(len(x),SIZE,OUTPUTS,2)


def rank(values):
    order=np.argsort(-values,axis=1,kind='stable')
    result=np.empty_like(order,dtype='i4')
    index=np.arange(values.shape[1],dtype='i4').reshape((1,-1)+(1,)*(order.ndim-2))
    np.put_along_axis(result,order,np.broadcast_to(index,order.shape),axis=1)
    return result


def expansion(initial,v,means):
    """Two matched proposal expansions. Positions are zero-based target-axis columns."""
    n=len(initial)
    demand(initial.shape==(n,s.WIDTH) and v.shape==(n,SIZE,OUTPUTS,2),'Wrong proposal shape')
    row=np.arange(n)[:,None]
    offered=[initial]
    signal=[]
    spread=np.sqrt(np.maximum(0.,means[:,:,1]-means[:,:,0]**2)+.005**2)
    for arm in (0,1):
        raw=v[:,:,:,arm]
        residual=raw-means[None,:,:,0]
        z=residual/spread[None]
        pos=rank(raw)
        scale=rank(z)
        priority=(1./(1.+pos[:,:,0]) + .40/(1.+pos[:,:,1]) +
                 .75/(1.+scale[:,:,2])+.30/(1.+scale[:,:,3]))
        priority[row,initial]=-1.
        take=np.argsort(-priority,axis=1,kind='stable')[:,:EXTRA]
        offered.append(take)
        scores=np.concatenate((raw,residual,z,np.log1p(pos),np.log1p(scale)),axis=2,dtype='f')
        signal.append(scores)
    full=np.concatenate(offered,axis=1,dtype='i2')
    local=np.stack([z[row,full]for z in signal],axis=2).astype('f2')
    static=means.reshape(SIZE,-1)[full].astype('f2')
    demand(np.isfinite(local).all() and np.isfinite(static).all(),'Invalid chemical estimate')
    for take in offered[1:]:
        demand((np.diff(np.sort(np.column_stack((initial,take))),axis=1)>0).all(),'Duplicate addition')
    return Result(ids=full,static=static,activity=local)


def coordinates(arm):
    demand(arm in ('rate','assigned','rotated','count'),'Unexpected mode')
    if arm=='rate':return np.arange(s.WIDTH)
    start=s.WIDTH+(EXTRA if arm=='rotated'else 0)
    return np.r_[np.arange(s.WIDTH),np.arange(start,start+EXTRA)]


def design(basic,static,supervised,arm):
    if arm=='rate':return np.concatenate((basic,static),axis=-1)
    if arm=='count':
        # Two reported-credit regressions and their transformed ranks. No signed error.
        part=supervised[...,0,:].reshape(*supervised.shape[:2],5,5)[...,:2].reshape(*supervised.shape[:2],10)
        return np.concatenate((basic,static[...,:4],part),axis=-1)
    j=1 if arm=='rotated'else 0
    return np.concatenate((basic,static,supervised[...,j,:]),axis=-1)

