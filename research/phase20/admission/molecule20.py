"""Single-query features from frozen molecular predictions and leave-self-out context.

The same functions score the archived slate and a new query. No frequency
or normalization statistic is estimated from the supplied batch.
"""
import numpy as np
from scipy.special import expit,log_expit,logsumexp

NEIGHBOURS=16
PARTS=('direct','reports','biology','shuffled')
def rank(x):
    ind=np.argsort(-x,axis=1,kind='stable')
    ans=np.empty_like(ind,dtype='i2')
    np.put_along_axis(ans,ind,np.arange(1,1+x.shape[1],dtype='i2')[None],axis=1)
    return ans

def supports(profile,query):
    assert query.shape[1:]==(len(profile['static']),3,2)
    assert query.dtype==np.float32 and np.isfinite(query).all()
    original=query[:,:,:,0]+log_expit(query[:,:,:,1])
    choices=np.argsort(-original,axis=1,kind='stable')[:,:128,:].astype('i2')
    return choices
def context(query):
    m=query[:,:,:,0];s=query[:,:,:,1]
    means=m.mean(axis=2)
    active=m+log_expit(s)
    # Mixing only within a query. Penalise unsupported peaks in one
    # representation while keeping an unpenalised control separately.
    reported=means-logsumexp(means,axis=1,keepdims=True)
    center=active.mean(axis=2)
    spread=active.std(axis=2)
    robust=center-.25*spread
    eligible=np.argsort(-robust,axis=1,kind='stable')[:,:NEIGHBOURS+1]
    return reported,center,spread,robust,eligible

def public_features(profile,query,row,target):
    """Feature groups, indexed by the caller's row and compact receptor arrays."""
    row=np.asarray(row);target=np.asarray(target)
    assert row.shape==target.shape and row.ndim==1
    if len(row)==0:raise ValueError('no proposed receptors')
    if row.min()<0 or row.max()>=len(query) or target.min()<0 or target.max()>=query.shape[1]:
        raise ValueError('address outside the exposed catalogue')
    q,a,u,z,picks=context(query)
    direct=[]
    def observe(y):return y[row,target]
    for j in range(3):
        base=query[:,:,j,:]
        for src in range(3):
            x=base if src==0 else base+profile['delta'][src,None,:,j,:]
            m,s=x[:,:,0],x[:,:,1]
            h=m+log_expit(s)
            r1,r2=rank(m),rank(h)
            direct.extend([observe(m),observe(s),observe(h),np.log(observe(r1).astype('f')),
                 np.log(observe(r2).astype('f')),observe(m)-m.max(1)[row],observe(h)-h.max(1)[row],
                 observe(h)-logsumexp(h,axis=1)[row]])
            if src==0:
                # Evidence concentrated on a single answer will give a
                # different opportunity for co-reported siblings.
                order=np.sort(h,axis=1)
                direct.extend([(order[:,-1]-order[:,-d])[row]for d in (2,5,10,32)])
    own=observe(z);top=z[np.arange(len(z))[:,None],picks]
    direct.extend([observe(q),observe(a),observe(u),own,own-top[:,0][row],
                   np.log(observe(rank(z)).astype('f')),own-top[:,9][row],own-top[:,-1][row]])
    xraw=np.column_stack(direct+[profile['static'][target]])
    order=picks[row]
    # Remove the focal target, even if it is top-ranked. Always use the
    # same number of partners with or without an available self score.
    skip=np.cumsum(order[:,:NEIGHBOURS]==target[:,None],axis=1,dtype='i2')
    partners=np.take_along_axis(order,np.arange(NEIGHBOURS)[None]+skip,axis=1)
    assert not np.any(partners==target[:,None])
    conf=z[row[:,None],partners]
    other=q[row[:,None],partners]
    raw=conf-conf[:,:1]
    pw=np.exp(.7*raw)
    pw/=pw.sum(1,keepdims=True)
    report=np.exp(.75*(other-other.max(1,keepdims=True)))
    report/=report.sum(1,keepdims=True)
    ap=expit(query[:,:,:,1].mean(2))[row[:,None],partners]
    # No diagonal or true measurement of the query enters these summaries.
    common=np.column_stack((conf[:,0]-own,conf[:,1]-own,conf[:,-1]-own,conf[:,0]-conf[:,1],
                             conf[:,0]-conf[:,-1],other[:,0],ap[:,0],pw[:,0],pw[:,:3].sum(1)))
    def branch(banks,assignment=None):
        mine=target;peers=partners
        if assignment is not None:
            mine=assignment[mine];peers=assignment[peers]
        out=[]
        for matrix in banks:
            v=matrix[mine[:,None],peers]
            vtop=np.maximum(v,1.e-7)
            pos=(np.log(vtop)+.5*raw).argmax(1)
            val=np.arange(len(v))
            out.extend([v[:,0],v[:,1:4].max(1),v.max(1),
                        (v*pw).sum(1),(v*report).sum(1),
                        (v*pw*(2.*ap-1.)).sum(1),np.sqrt((v*v*pw).sum(1)),
                        v[val,pos],ap[val,pos],raw[val,pos]])
        return np.column_stack(out)
    data=dict(direct=np.column_stack((xraw,common)),reports=branch(profile['assay']),
              biology=branch(profile['network']),shuffled=branch(profile['network'],profile['placement']))
    assert tuple(data)==PARTS and all(np.isfinite(col).all()and np.abs(col).max()<65504. for col in data.values())
    return {k:v.astype('f2') for k,v in data.items()}

def check(profile,query):
    n,s=query.shape[:2];assert n>=4 and s>=128
    key=supports(profile,query)
    ids=np.column_stack((key[:,0:7,0],key[:,1:4,1],key[:,0:7,2],np.tile(np.arange(8),(n,1))))
    width=ids.shape[1]
    def one(q,t):return public_features(profile,q,np.repeat(np.arange(len(q)),width),t.ravel())
    u=one(query,ids)
    for subset in ([3],[2,1,0,1,2],[3,2,1,0]):
        new=one(query[subset],ids[subset])
        for k in u:np.testing.assert_array_equal(u[k].reshape(n,width,-1)[subset].reshape(new[k].shape),new[k])
    return {k:v.shape[1]for k,v in u.items()}

