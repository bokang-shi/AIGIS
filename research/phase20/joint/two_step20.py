"""Propagate votes on a supplied library without making a query its own witness."""
from types import SimpleNamespace as Box
import numpy as np
from scipy.sparse import csr_matrix


def lookup(op,left,right):
    if not len(left):
        return np.empty(0,'f8')
    return np.asarray(op[left,right]).ravel()


def transition(owner,reference,links,score):
    """Weights for direct neighbours, after one representative per identity."""
    n=len(owner)
    if (links.ndim!=2 or links.shape!=score.shape or len(links)!=n or
        np.any(links < -1) or np.any(links>=n) or np.any(owner<0) or
        np.any(reference<0) or np.any(reference>=n)):
        raise ValueError('Invalid representative or neighbour address')
    if not (np.isfinite(score).all() and np.all((score>=0)&(score<=1))):
        raise ValueError('Invalid report likelihood')
    rep=np.full(int(owner.max())+1,-1,'i4')
    rep[owner[reference]]=reference
    rep=rep[owner]
    if np.any(rep<0)or len(np.unique(owner))!=len(reference):
        raise ValueError('Every identity requires exactly one representative')
    i,j=np.nonzero(links>=0)
    a=links[i,j]
    if np.any(rep[a]!=a) or np.any(owner[i]==owner[a]):
        raise ValueError('Self or nonrepresentative speaker')
    candidates=np.sort(links,axis=1)
    if np.any((np.diff(candidates,axis=1)==0)&(candidates[:,1:]>=0)):
        raise ValueError('Repeated speaker')
    raw=np.where(links>=0,score,0.).astype('f8')
    trust=np.minimum(.85,raw.max(1))
    raw=raw**2
    total=raw.sum(1)
    weight=raw/np.maximum(total,1.e-20)[:,None]
    ptr=np.r_[0,np.cumsum((links>=0).sum(1))].astype('i4')
    op=csr_matrix((weight[i,j],a,ptr),shape=(n,n),copy=True)
    op.eliminate_zeros()
    trust=np.where(total>0,trust,0.)
    np.testing.assert_allclose(np.asarray(op.sum(1)).ravel(),(trust>0).astype(float),rtol=0,atol=1.e-10)
    return Box(op=op,trust=trust,representative=rep,owner=owner)


def route(front,back,*,new_only=False):
    """Return to the original speaker on any attempted self-loop.

    The sparse matrix of paths remains available for the distinct-sender
    diagnostic. Products with broad target fields can use the factored path.
    """
    a,b=front.op,back.op
    rep=front.representative
    if a.shape!=b.shape or not np.array_equal(rep,back.representative):
        raise ValueError('Both stages require the same approved population')
    n=len(front.trust)
    weight=back.trust
    step=b.multiply(weight[:,None]).tocsr()
    paths=a@step
    q,j=a.nonzero()
    reverse=lookup(step,j,rep[q])
    returned=np.bincount(q,weights=reverse*lookup(a,q,j),minlength=n)
    np.testing.assert_allclose(lookup(paths,np.arange(n),rep),returned,rtol=0.,atol=1.e-12)
    i=np.repeat(np.arange(n),np.diff(paths.indptr))
    self_target=(rep[i]==paths.indices)
    paths.data[self_target]=0.
    paths.eliminate_zeros()
    support=lookup(paths,q,j)
    direct=a.copy()
    direct.data.fill(1.)
    same=paths.multiply(direct).tocsr()
    existing=np.asarray(same.sum(1)).ravel()
    novel=paths-same
    novel.eliminate_zeros()
    entering=np.asarray(novel.sum(1)).ravel()
    if new_only:
        # In this sensitivity the non-new portion stays on the original
        # set of speakers in proportion to their original weight.
        keep=a.multiply((1.-entering)[:,None]).tocsr()
        paths=novel
    else:
        hold=1.-weight[j]+reverse
        keep=csr_matrix((lookup(a,q,j)*hold,(q,j)),shape=a.shape)
    combined=(keep+paths).tocsr()
    np.testing.assert_allclose(np.asarray(combined.sum(1)).ravel(),
        np.asarray(a.sum(1)).ravel(),rtol=0,atol=1.e-12)
    if np.any(lookup(combined,np.arange(n),rep)!=0.) or np.any(combined.data<0):
        raise AssertionError('Self or negative weight')
    # A second, deliberately conservative estimator reallocates only among
    # the original speakers. No new target can be introduced by a third party.
    rows=np.bincount(q,minlength=n)
    factor=np.sqrt(1.+rows[q]*support)
    reweighted=csr_matrix((factor*lookup(a,q,j),(q,j)),shape=a.shape)
    reweighted=reweighted.multiply((1./np.maximum(1.e-20,np.asarray(
        reweighted.sum(1)).ravel()))[:,None]).tocsr()
    return Box(op=combined,keep=keep,returned=returned,existing=existing,new=entering,
               novel=novel,supported=reweighted,step=step)


def advance(p,front,jump):
    """Factored exact multiplication on the full target catalogue."""
    moved=front.op@(jump.step@p)
    moved-=jump.returned[:,None]*p[front.representative]
    return moved+jump.keep@p


def mix(p,trust,message):
    value=(1.-trust[:,None])*p+trust[:,None]*message
    if not np.isfinite(value).all() or value.min() < -1.e-10:
        raise ValueError('Invalid target evidence')
    np.testing.assert_allclose(value.sum(1),1.,rtol=0.,atol=1.e-6)
    return np.maximum(value,0.).astype('f')


def infer(p,g,contacts,report,rotated,rank):
    """No identities, dates or reported outcomes outside this library are read."""
    front=transition(g.omit,g.reference,contacts,report)
    random=transition(g.omit,g.reference,rotated,report)
    usual=route(front,front)
    placebo=route(front,random)
    forced=Box(op=front.op,trust=(front.trust>0).astype('f8'),representative=front.representative)
    full=route(front,forced)
    trust=front.trust
    direct=front.op@p
    updated=advance(p,front,usual)
    def orders(x):
        return rank(mix(p,trust,x))
    result=dict(reports=orders(direct),relay=orders(updated),half=orders(.5*(updated+direct)),
        rotated=orders(advance(p,front,placebo)),full=orders(advance(p,front,full)),
        supported=orders(usual.supported@p))
    # Only paths reaching previously unheard owners are permitted through.
    result['novel']=orders((1.-usual.new[:,None])*direct+usual.novel@p)
    trace=dict(trust=trust,returned=usual.returned,introduced=usual.new,
        corroborated=usual.existing,degree=np.diff(usual.novel.indptr))
    return Box(orders=result,trace=trace)


def exercise():
    from numpy.testing import assert_allclose
    # Last row aliases the first one. Every return would be an alias of the
    # original receiver even when the numeric address differs.
    g=np.array([2,0,1,2])
    ref=np.array([1,2,0])
    ranks=np.array([[1,2],[0,2],[0,1],[1,2]])
    w=np.array([[.5,.28],[.8,.4],[.93,.8],[.5,.28]])
    p=np.array([[.6,.3,.1],[.3,.4,.3],[.05,.8,.15],[.6,.3,.1]],float)
    prime=transition(g,ref,ranks,w)
    a=prime.op.toarray()
    for kind in (False,True):
        r=route(prime,prime,new_only=kind)
        expected=np.zeros((4,4))
        for i in range(4):
            for j in range(4):
                if kind:
                    expected[i,j]=a[i,j]
                    continue
                expected[i,j]+=a[i,j]*(1-prime.trust[j])
                for k in range(4):
                    expected[i,j if g[k]==g[i]else k]+=a[i,j]*prime.trust[j]*a[j,k]
        assert_allclose(r.op.toarray(),expected,atol=1.e-13)
        if not kind:
            assert_allclose(advance(p,prime,r),expected@p,atol=1.e-13)
        assert_allclose(r.new,0.)
    simple=transition(np.arange(2),np.arange(2),np.array([[1],[0]]),np.ones((2,1)))
    assert_allclose(route(simple,simple).op.toarray(),[[0.,1.],[1.,0.]])
    single=transition(np.array([0]),np.array([0]),np.array([[-1]]),np.zeros((1,1)))
    assert route(single,single).op.nnz==0
    for change in ((0,0,3),(1,1,0),(2,0,2)):
        i,j,k=change
        damaged=ranks.copy()
        damaged[i,j]=k
        try:
            transition(g,ref,damaged,w)
        except ValueError:
            continue
        raise AssertionError('Bad speaker was accepted')
    return 8
