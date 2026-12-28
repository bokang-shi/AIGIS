"""Coupled training and donor-preserving transfer under the registered historical omission."""
from types import SimpleNamespace as NS
from pathlib import Path
import sys,os,gc,time
import numpy as np
import tensor_solver20 as solver
from tensor_solver20 import source,c
from tensor_source20 import HOME,CACHE,WEIGHTS,REGIMES
PILOT='30eb509d2ffa860c3832123b4ac904bc9186fb9ea1661de2dda26d0e776a333d'
FILES=solver.FILES+('TENSOR_COMPARISON.md','tensor_estimate20.py')
ARMS=('biological','private','reassigned','sequence','cavity','random_region','rotated','report','prior')
RELATIONS=('biological','sequence','cavity','random_region','reassigned')
DRAWS=24
def registered():
    h=c.note(HOME/'trial.json',PILOT)
    if h['assessment']or h['protocol']!=c.code(solver.FILES):raise ValueError('protocol')
    if h['test']['signed']>1.e-6 or h['test']['exposure']>1.e-12:raise ValueError('small reference')
    return h

def archive(s,coeff,scale,alpha,base=None):
    # Store the actual linear predictor and scale. Freeze donor predictions where required.
    sign,occurrence=coeff
    beta=np.stack([sign,occurrence],1)
    if base is not None:
        beta[s.panel.donors]=base.beta[s.panel.donors]
        scale[s.panel.donors]=base.scale[s.panel.donors]
        alpha[s.panel.donors]=base.alpha[s.panel.donors]
    if not np.isfinite(beta).all()or scale.min()<=0 or not np.isfinite(alpha).all():
        raise ArithmeticError('molecular model')
    return NS(beta=beta,scale=scale,alpha=alpha)
def project(s,graph,k,sign,report,base=None):
    donors=s.panel.donors
    missing=np.setdiff1d(np.arange(c.S),donors)
    weights=np.empty((c.S,len(donors)),'d')
    weights[donors]=np.eye(len(donors))
    weights[missing]=graph[np.ix_(missing,donors)]@k.Kinv
    offset=weights@(s.mean-s.bias)+s.bias
    coefs=weights@sign,weights@report
    scale=np.sqrt(np.maximum(0.,np.sum((coefs[1]@s.G)*coefs[1],1)/s.panel.w.sum()))
    floor=.25*np.median(scale[donors])
    if floor<=1.e-12:raise ArithmeticError('uninformative report model')
    return archive(s,coefs,np.maximum(floor,scale),offset,base)

def shuffled(s,covered,rng):
    def bins(x):
        return np.where(x<1.e-7,0,np.floor(np.log2(np.maximum(1.,x)))+1).astype('i4')
    kind=covered[s.panel.donors]
    labels=4*(64*bins(s.positive)+bins(s.count-s.positive))+kind[:,0]+2*kind[:,1]
    assignment=np.arange(c.S)
    for key in np.unique(labels):
        idx=s.panel.donors[labels==key]
        if len(idx)>1:
            order=rng.permutation(idx)
            assignment[order]=np.roll(order,rng.integers(1,len(order)))
    c.eq(np.sort(assignment),np.arange(c.S))
    c.eq(assignment[s.panel.mask],np.flatnonzero(s.panel.mask))
    c.eq(covered[assignment],covered)
    c.eq(labels[np.searchsorted(s.panel.donors,assignment[s.panel.donors])],labels)
    if (assignment!=np.arange(c.S)).sum()<=.5*len(labels):raise ValueError('weak reassignment')
    return assignment

def recipient(ids,scope,flags,seed):
    if len(ids)==0:return np.empty((DRAWS,0),'i2')
    rng=np.random.default_rng(seed)
    key=flags[ids,0].astype('i4')+2*flags[ids,1]
    length=scope['length'][ids]
    size=scope['width'][ids]
    ix=np.arange(len(ids))
    result=[]
    for _ in range(DRAWS):
        alt=ix.copy()
        for flag in np.unique(key):
            pos=np.flatnonzero(key==flag)
            if len(pos)<2:continue
            scale=np.log(length[pos])+.15*np.log1p(size[pos])
            order=np.lexsort((rng.random(len(pos)),scale))
            for chunk in np.array_split(pos[order],max(1,len(pos)//12)):
                seq=rng.permutation(chunk)
                alt[seq]=np.roll(seq,rng.integers(1,len(seq)))
        c.eq(np.sort(alt),ix);c.eq(key,key[alt])
        result.append(alt)
    return np.array(result,'i2')
def rotate(s,rng):
    b=s.panel
    ids=b.q;name=b.t
    w=b.w[ids]
    _,group=np.unique(w,return_inverse=True);group=group.ravel()
    key=name.astype('i8')*(group.max()+1)+group
    order=np.lexsort((rng.random(len(ids)),key))
    ix=np.r_[0,np.flatnonzero(np.diff(key[order])!=0)+1,len(ids)]
    perm=np.arange(len(ids))
    for lo,hi in zip(ix[:-1],ix[1:]):
        if hi-lo>1:
            cols=order[lo:hi]
            perm[cols]=np.roll(cols,rng.integers(1,len(cols)))
    c.eq(key[perm],key)
    y=b.active[perm];count=int(np.count_nonzero(b.active!=y))
    if count==0:raise ValueError('no response change')
    np.testing.assert_allclose(np.bincount(name,weights=w*y),s.positive,rtol=1.e-11,atol=1.e-10)
    out=np.empty_like(s.response)
    with c.threadpool_limits(1,user_api='blas'):
        row=np.argsort(name,kind='stable')
        loc=np.r_[0,np.bincount(name).cumsum()]
        for j in range(len(out)):
            selected=row[loc[j]:loc[j+1]]
            out[j]=s.X[ids[selected]].T@(w[selected]*(y[selected].astype('d')-s.mean[j]))
    updated=NS(**vars(s));updated.response=out
    return updated,count

def estimate(e,a,b,x,seed):
    s=solver.condition(b,x.x,e.threads)
    c.log('JOINT EQUATIONS',b.tag,s.J.shape)
    rng=np.random.default_rng(seed)
    flags=a.images['covered']
    perm=shuffled(s,flags,rng)
    draws=recipient(np.flatnonzero(b.mask),a.s,flags,seed+71)
    baseline=solver.coupling(s,None)
    direct,proof=solver.sign(e,s,baseline)
    exposure,ref=solver.report(s,baseline)
    stats={'private':(proof,ref)}
    panels={}
    for arm in RELATIONS:
        start=time.perf_counter()
        graph=solver.graph(a,'biological'if arm=='reassigned'else arm)
        if arm=='reassigned':graph=graph[np.ix_(perm,perm)]
        k=solver.coupling(s,graph)
        sign,z=solver.sign(e,s,k)
        report,error=solver.report(s,k)
        stats[arm]=(z,error)
        if arm=='biological':
            panels['private']=project(s,graph,k,direct,exposure)
            d=panels['private']if b.tag!='all'else None
            changed,count=rotate(s,rng)
            alt,rc=solver.sign(e,changed,k)
            stats['rotated']=(rc,error)
            panels['rotated']=project(s,graph,k,alt,report,base=d)
            panels['biological']=project(s,graph,k,sign,report,base=d)
            fields=panels['biological']
            for method in ('report','prior'):
                empty=fields.beta[:,0]*0
                mu=fields.alpha.copy()if method=='prior'else np.full(c.S,s.bias)
                panels[method]=archive(s,(empty,fields.beta[:,1].copy()),fields.scale.copy(),mu,d)
            for method in ('report','rotated','prior'):
                c.eq(panels[method].beta[:,1],fields.beta[:,1])
                c.eq(panels[method].scale,fields.scale)
        else:
            panels[arm]=project(s,graph,k,sign,report,base=d)
        del k
        c.log('JOINT SOLVE',b.tag,arm,z['steps'],z['relative'],error,round(time.perf_counter()-start,1))
    assert set(panels)==set(ARMS)
    if b.tag!='all':
        for key,m in panels.items():
            c.eq(m.beta[b.donors],d.beta[b.donors]);c.eq(m.alpha[b.donors],d.alpha[b.donors])
            c.eq(m.scale[b.donors],d.scale[b.donors])
    record=dict(equations=stats,permuted=int(np.count_nonzero(perm!=np.arange(c.S))),signs=count,
                recipient=int(np.count_nonzero(draws!=np.arange(draws.shape[1])[None,:])),seed=seed)
    return panels,perm,draws,record

def decision(model,z):
    estimate=z@np.ascontiguousarray(model.beta.reshape(c.S*2,-1)).T
    estimate=estimate.reshape(len(z),c.S,2)
    cond=np.clip(estimate[:,:,0]+model.alpha,.02,.98)
    exposure=np.arcsinh(estimate[:,:,1]/model.scale)
    joint=exposure+np.log(cond)
    return np.stack([joint,cond,exposure],2)
def top(score,n=10):
    # Global compact addresses are increasing. Equal scores use the lower address.
    if not np.isfinite(score).all():raise ArithmeticError('nonfinite candidates')
    candidates=np.argpartition(-score,n-1,axis=1)[:,:n]
    best=np.take_along_axis(score,candidates,axis=1)
    minimum=best.min(1,keepdims=True)
    tied=(score==minimum).sum(1)>(best==minimum).sum(1)
    idx=np.lexsort((candidates,-best),axis=1)
    out=np.take_along_axis(candidates,idx,axis=1)
    if np.any(tied):out[tied]=np.argsort(-score[tied],axis=1,kind='stable')[:,:n]
    return out

