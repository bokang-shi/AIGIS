"""Untrained, single-molecule consistency and historical support checks."""
from types import SimpleNamespace as NS
import numpy as np
import wave_order20 as placement

def prepare(historical,biology,assignment):
    if historical.shape!=(12,2117)or biology.shape!=(2117,2117):raise ValueError('receptor axes')
    np.testing.assert_array_equal(np.sort(assignment),np.arange(2117))
    assert np.isfinite(biology).all() and np.isfinite(historical).all()
    total,signed,active,weak,cp_active,cp_weak=historical[:6].astype('f8')
    np.testing.assert_array_equal(signed,active+weak)
    def trust(n):
        positive=n[n>0]
        if not len(positive):raise ValueError('empty historical evidence')
        med=np.median(positive)
        return (n/(n+med)).astype('f')
    sign=trust(signed)
    tiers={'signed':sign,'all':trust(total),'documented':trust(cp_active+cp_weak),
           'two_class':trust(4.*active*weak/np.maximum(1.,signed)),
           'inverse':1.-sign,'reassigned':sign[assignment]}
    v=biology.copy()
    np.fill_diagonal(v,-np.inf)
    top=np.argsort(-v,axis=1,kind='stable')[:,:21]
    a=np.arange(len(v))[:,None]
    graph=np.zeros_like(v,dtype=bool)
    graph[a,top]=v[a,top]>0.
    close=graph|graph.T
    return NS(tiers=tiers,edges=close,mutual=graph&graph.T,placebo=close[np.ix_(assignment,assignment)])

def order(d,score):
    alive=d.visible
    ids=np.argsort(-np.where(alive,score,-np.inf),axis=1,kind='stable')
    item=ids[d.r,np.maximum(alive.cumsum(1)-1,0)]
    return d.current[d.r,np.where(alive,item,np.arange(10)[None,:])]
def adjacent(d,score,permit):
    """Ten alternating passes. Each allowed inversion has positive score change."""
    r=d.r
    x=np.broadcast_to(np.arange(10),score.shape).copy()
    for p in range(10):
        a=slice(p%2,9,2);b=slice(1+p%2,10,2)
        i=x[:,a];j=x[:,b]
        swap=(score[r,j]>score[r,i])&permit[r,j,i]&d.visible[r,i]&d.visible[r,j]
        left=np.where(swap,j,i)
        right=np.where(swap,i,j)
        x[:,a]=left;x[:,b]=right
    return d.current[r,x]
def methods(ids,raw,native,utility,current,eligible,compiled):
    """Use compact receptor addresses for ids. Native and current use the original axis."""
    d=placement.from_arrays(ids,raw,native,utility,current,eligible)
    score={k:z[:,:10]for k,z in d.curve.items()}
    direct=score['direct'];biology=score['biology']
    delta=np.clip(biology-direct,-3.,3.)
    main=d.prior+.2*delta
    base=ids[:,:10]
    outputs={'base_open':order(d,main)}
    for name,w in compiled.tiers.items():
        outputs['shrink_'+name]=order(d,d.prior+.2*w[base]*delta)
    def positive(z):return z[:,:,None]>z[:,None,:]
    same=compiled.edges[base[:,:,None],base[:,None,:]]
    mutual=compiled.mutual[base[:,:,None],base[:,None,:]]
    null=compiled.placebo[base[:,:,None],base[:,None,:]]
    seq=positive(score['sequence']-direct)
    term=positive(score['annotation']-direct)
    verified=positive(biology-score['matched'])&positive(biology-score['reassigned'])
    agreement=term&seq
    record=positive(score['report'])
    falsified=positive(score['matched']-direct)&positive(score['reassigned']-direct)
    signal=positive(biology-score['rotation'])
    movement=positive(biology-score['coverage'])
    trust=d.prior+.2*compiled.tiers['signed'][base]*delta
    for name,accept in {
        'neighbours':same,'reciprocal':mutual,'distant':~same,'displaced':null,
        'consensus':agreement,'function':term,'sequence':seq,'matched':verified,
        'both':agreement&verified,'agreement_false':falsified,'report':record,'conditional':signal,
        'signed':movement,'neighbour_consensus':same&agreement,'aligned_near':same&verified,
        'aligned_signed':signal&verified,'aligned_condition':signal&agreement,
    }.items():
        outputs['direct_'+name]=adjacent(d,main,accept)
        outputs['support_'+name]=adjacent(d,trust,accept)
    for values in outputs.values():
        np.testing.assert_array_equal(np.sort(values,axis=1),np.sort(current,axis=1))
        np.testing.assert_array_equal(values[~d.visible],current[~d.visible])
    return outputs
