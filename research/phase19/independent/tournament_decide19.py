"""No history or evaluation data needed beyond the supplied fitted calibrations.

A probability indicates relative support for keeping the current order.
Every edge with an unsupported endpoint is locked. This also prevents a
distant movement across an unsupported position.
"""
import numpy as np
from scipy.special import expit, log_expit
from tournament19 import solve,indices
def components(y):
    rank,a,m,c,b,cp,w=np.moveaxis(y.astype('f'),-1,0)
    return np.stack((rank,a,m,c,b,cp,w,log_expit(c),log_expit(-c),m+log_expit(c),m+log_expit(-c),
                     cp-a,w-a,b-m),axis=-1)
def positions(native,utility,order,clear):
    n=len(order)
    if native.shape!=utility.shape or len(native)!=n or native.ndim!=2:raise ValueError('candidate shape')
    if order.shape!=(n,10)or not np.issubdtype(order.dtype,np.integer):raise ValueError('ten integer addresses required')
    if np.any((order<0)|(order>=2637))or np.any(np.diff(np.sort(order,1),axis=1)==0):raise ValueError('invalid address')
    if clear.shape!=(n,)or clear.dtype!=bool:raise ValueError('eligibility required')
    eq=order[:,:,None]==native[:,None,:]
    if np.any(eq.sum(2)>1):raise ValueError('ambiguous address')
    valid=eq.any(2)&clear[:,None]
    slots=eq.argmax(2)
    prior=np.take_along_axis(utility,slots,1).astype('f8')
    if not np.isfinite(prior[valid]).all():raise ValueError('invalid prior')
    return valid,slots,np.where(valid,prior,0.)
def decide(order,valid,prior,raw,heads,fold=None):
    n=len(order)
    if not n or raw.shape!=(n,10,7)or prior.shape!=valid.shape or valid.shape!=(n,10):raise ValueError('pair inputs')
    if fold is not None and (fold.shape!=(n,)or not np.isin(fold,[0,1,2,3]).all()):raise ValueError('fold input')
    if not np.isfinite(raw[valid]).all():raise ValueError('nonfinite chemistry')
    x=components(np.where(valid[:,:,None],raw,0.))
    i,j=indices(10)
    available=valid[:,i]&valid[:,j]
    p=prior[:,i]-prior[:,j]
    base=expit(np.maximum(p,0.))
    g=np.zeros((n,len(i)),'f8');s=np.zeros_like(g);prob=np.zeros_like(g)
    assert len(heads)==4
    for k,(gate,coef)in enumerate(heads):
        positions=np.arange(n)if fold is None else np.flatnonzero(fold==k)
        for b in range(0,len(positions),384):
            rows=positions[b:b+384]
            a=x[rows[:,None],i].reshape(-1,x.shape[-1])
            c=x[rows[:,None],j].reshape(-1,x.shape[-1])
            z=np.column_stack((np.minimum(a,c),np.maximum(a,c),np.abs(a-c)))
            w=gate.predict(z,num_threads=1).reshape(len(rows),-1)
            v=((a-c).astype('f8')@coef).reshape(len(rows),-1)
            g[rows]+=w;s[rows]+=v;prob[rows]+=w*expit(v)+(1.-w)*base[rows]
    if fold is None:g/=4;s/=4;prob/=4
    # Locked positions are omitted from preference, review and ranking.
    prob=np.where(available,prob,.5)
    ix=solve(prob,valid)
    rank=np.take_along_axis(order,ix,1)
    back=np.argsort(ix,1)
    inversions=back[:,i]>back[:,j]
    if np.any(inversions&~available):raise AssertionError('unsupported edge')
    return rank,dict(preference=prob,ready=available,valid=valid,placement=ix,
               reversed=inversions,gate=np.where(available,g,0.),measured=np.where(available,s,0.),
               gap=np.where(available,p,0.),left=i,right=j)
