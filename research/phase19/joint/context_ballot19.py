"""Ballot policy for one supplied library. No assay outcomes or cohorts."""
import numpy as np
from pair_consensus19 import _register, Evidence, evidence, select
from pair_credible19 import guard

def split(order,alias,eligible,speakers,fp):
    """Each eligible alias gets one vote. A near voter has Morgan Tanimoto >= .40."""
    first,group,orient,vote,good,rep,availability=_register(order,alias,speakers,eligible)
    # Canonical radius is defined by byte ordering, independently of title and local row index.
    # It cannot depend on the number or permutation of duplicate inputs.
    r=fp[:,0].copy().view('V256').ravel()
    loc=np.lexsort((r,~availability,group));g=group[loc]
    pos=loc[np.r_[True,g[1:]!=g[:-1]]]
    assert np.array_equal(group[pos],np.arange(len(pos)))
    radius=np.unpackbits(fp[pos,0],axis=1).astype('f')
    mass=radius.sum(1)
    index=first.argsort(kind='stable')
    chunks=np.r_[0,1+np.flatnonzero(np.diff(first[index])),len(order)]
    n=np.zeros(len(order),'i4');m=n.copy()
    for a,b in zip(chunks[:-1],chunks[1:]):
        if b-a<2:continue
        i=index[a:b]
        j=rep[first[rep]==first[i[0]]]
        if len(j)==0:continue
        q=group[i];v=group[j]
        overlap=radius[q]@radius[v].T
        union=mass[q,None]+mass[v][None,:]-overlap
        ok=(5*overlap>=2*union)&(union>0)&(q[:,None]!=v[None,:])
        n[i]=ok.sum(1)
        m[i]=np.sum(ok&(orient[i,None]!=vote[j][None,:]),axis=1)
    total=evidence(order,alias,speakers,eligible)
    near=Evidence(m,n,availability)
    far=Evidence(total.other-m,total.voters-n,availability)
    for v in (near,far):
        if not np.all((v.other>=0)&(v.other<=v.voters)):raise AssertionError('unstable aliases')
    return total,near,far

def responses(native,order,active,conditional):
    if active.shape!=native.shape or conditional.shape!=native.shape or len(order)!=len(native):
        raise ValueError('native shape')
    pos=order[:,:2,None]==native[:,None,:]
    if np.any(pos.sum(2)>1):raise ValueError('non-unique candidates')
    seen=pos.any(2).all(1)
    at=pos.argmax(2)
    def gap(x):
        v=np.take_along_axis(x,at,axis=1).astype('f')
        g=v[:,0]-v[:,1]
        if not np.isfinite(g[seen]).all():raise ValueError('nonfinite raw response')
        return np.where(seen,g,0.)
    return seen,gap(active),gap(conditional)

def comparison(order,alias,enabled,speakers,independent,fp,native,active,conditional):
    if fp.dtype!=np.uint8 or fp.shape!=(len(order),5,256):raise ValueError('five views')
    seen,raw,cal=responses(native,order,active,conditional)
    use=seen&enabled
    gap=.5*(raw+cal)
    total,near,far=split(order,alias,use,speakers,fp)
    current=evidence(order,alias,None,use)
    direct=evidence(order,alias,independent,use)
    invert=Evidence(total.voters-total.other,total.voters,total.available)
    def confident(v):return (v.voters>=3)&(2*v.other>v.voters)
    both=confident(near)&confident(far)
    twin=confident(current)&confident(direct)
    def response(v,test=None):return guard(v,order,gap,replicated=test)
    x=dict(hist=response(total),current=response(current),direct=response(direct),
        wilson=select(order,total),inverse=response(invert),near=response(near),far=response(far),
        separated=response(total,both),repeated=response(total,twin),
        discount=guard(total,order,gap,'slow'),signed=guard(total,order,cal,'veto'))
    for value in x.values():
        np.testing.assert_array_equal(value[~use],order[~use])
        np.testing.assert_array_equal(value[:,2:],order[:,2:])
        np.testing.assert_array_equal(np.sort(value[:,:2],axis=1),np.sort(order[:,:2],axis=1))
    return x,dict(seen=seen,eligible=use,total=total.voters,near=near.voters,far=far.voters,both=both)
