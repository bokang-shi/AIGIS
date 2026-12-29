"""Exact weighted pair disagreement resolution on a fixed original slate.

For a pair of positions i and j use the mean AP rank weight over that gap,
(1/i - 1/j)/(j-i) = 1/(i*j). This reduces to the earlier adjacent rule.
The objective is a pairwise surrogate. There is no oracle AP optimization.
"""
import itertools
import numpy as np
from functools import lru_cache
@lru_cache(maxsize=10)
def indices(m):
    return np.triu_indices(m,1)
@lru_cache(maxsize=10)
def plan(m):
    sets=np.arange(1<<m,dtype=np.int32)
    bit=(1<<np.arange(m,dtype=np.int32))
    member=(sets[:,None]&bit[None,:])>0
    count=member.sum(1)
    # Larger indices are tried first, preserving the supplied order on ties.
    choice=[]
    for size in range(1,m+1):
        row=np.flatnonzero(count==size)
        j=np.nonzero(member[row])[1].reshape(len(row),size)[:,::-1].copy()
        prev=row[:,None]^bit[j]
        choice.append((row,j,prev))
    return member.astype('f8'),choice
def joint(delta):
    n,m,_=delta.shape
    assert np.tril(delta).max()==np.tril(delta).min()==0
    if m==2:
        chosen=(delta[:,0,1]>0).astype('i1')
        return np.column_stack((chosen,1-chosen))
    member,choice=plan(m)
    # If j is the last member of a subset, all larger indices already in
    # that subset constitute newly incurred inversions.
    gain=member@delta.transpose(0,2,1)
    best=np.zeros((n,1<<m),'f8')
    place=np.zeros((n,1<<m),'i1')
    for row,j,prev in choice:
        v=best[:,prev]+gain[:,row[:,None],j]
        take=v.argmax(2)
        best[:,row]=np.take_along_axis(v,take[:,:,None],2)[:,:,0]
        place[:,row]=j[np.arange(len(row))[None,:],take]
    out=np.zeros((n,m),'i1')
    mask=np.full(n,(1<<m)-1,'i4')
    for j in range(m-1,-1,-1):
        item=place[np.arange(n),mask]
        out[:,j]=item
        mask^=1<<item.astype('i4')
    assert not mask.any()
    return out
def partition(d):
    n,m,_=d.shape
    i,j=indices(m)
    change=d[:,i,j]>0
    cut=np.arange(1,m)
    cross=(i[:,None]<cut[None,:])&(j[:,None]>=cut[None,:])
    attached=change.astype('i2')@cross.astype('i2')>0
    # A boundary with no positive crossing reward can always be restored
    # by stable partition without reducing total reward on either side.
    return np.column_stack((np.zeros(n,bool),attached,np.zeros(n,bool)))
def solve(score,valid,clip=None,weight=True,block=192):
    """score is P(i beats j) for each original i<j. Missing pairs are locked."""
    n,m=valid.shape
    i,j=indices(m)
    assert score.shape==(n,len(i))and np.all((score>=0)&(score<=1))
    ok=valid[:,i]&valid[:,j]
    if clip is not None:ok=ok&clip
    v=1.-2.*score
    if weight:v/=((i+1)*(j+1))[None,:]
    d=np.zeros((n,m,m),'f8')
    d[:,i,j]=np.where(ok,v,-m*m)
    point=partition(d)
    out=np.broadcast_to(np.arange(m,dtype='i2'),(n,m)).copy()
    # Solve connected components separately. Even if clipped pairs are not
    # adjacent, forbidden inversions incur more than all possible reward.
    for a in range(m-1):
        activated=~point[:,a]&point[:,a+1]
        for b in range(a+2,m+1):
            rows=np.flatnonzero(activated&~point[:,b])
            activated&=point[:,b]
            if not len(rows):continue
            for k in range(0,len(rows),block):
                ix=rows[k:k+block]
                out[ix,a:b]=joint(d[ix,a:b,a:b])+a
    pos=np.argsort(out,1)
    moved=pos[:,i]>pos[:,j]
    assert not (moved&~ok).any()
    assert (np.sum(d[:,i,j]*moved,1)>=-1.e-9).all()
    np.testing.assert_array_equal(np.sort(out,1),np.broadcast_to(np.arange(m),out.shape))
    return out
def test():
    rng=np.random.default_rng(11971)
    for m in (2,3,4,5,6,7):
        i,j=indices(m);n=31
        good=rng.random((n,m))>.15
        allow=rng.random((n,len(i)))>.17
        p=rng.random((n,len(i)))
        p[0]=.5
        order=solve(p,good,allow)
        np.testing.assert_array_equal(order[0],np.arange(m))
        valid=good[:,i]&good[:,j]&allow
        delta=np.where(valid,(1.-2.*p)/((i+1)*(j+1)),-m*m)
        pos=np.argsort(order,1)
        score=(delta*(pos[:,i]>pos[:,j])).sum(1)
        check=np.argsort(np.asarray(list(itertools.permutations(range(m)))),1)
        full=delta@(check[:,i]>check[:,j]).T
        np.testing.assert_allclose(full.max(1),score,atol=1.e-13,rtol=0.)
    m=10;i,j=indices(m)
    d=rng.random((87,len(i)))
    z=np.ones((len(d),m),bool)
    left=solve(d,z)
    a=np.zeros((len(d),m,m),'f8');a[:,i,j]=(1.-2.*d)/((i+1)*(j+1))
    np.testing.assert_array_equal(left,joint(a))
    np.testing.assert_array_equal(left[:3],solve(d[:3],z[:3]))
    print('Exact against exhaustive permutations through seven, partition and singleton checks at ten.')
if __name__=='__main__':test()
