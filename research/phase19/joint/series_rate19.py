"""Pairwise support from distinct eligible identities in a supplied library."""
import numpy as np
from series_depth19 import state,terms,apply
from series_depth_control19 import tally

def sources(batch,pairs):
    total,other=tally(batch,pairs)
    distant=total-pairs.count
    opposed=other-pairs.win
    assert np.all((0<=opposed)&(opposed<=distant))
    def margin(n,y):
        return (2.*y-n)/n.clip(1)
    local=margin(pairs.count,pairs.win)
    remote=margin(distant,opposed)
    global_rate=margin(total,other)
    def conditioned(reliability):
        return pairs.count,.5*pairs.count*(np.clip(reliability,-1.,1.)+1.)
    # Distant identities provide at most twelve equivalent local votes.
    reserve=np.minimum(12.,distant)
    estimate=(local*pairs.count+remote*reserve)/(pairs.count+reserve).clip(1.)
    minimum=np.minimum(local,remote)
    cap=np.minimum(total,24)
    # Challenge only if both pools individually favor the outsider.
    majority=(local>0)&(remote>0)&(pairs.count>=3)&(distant>=3)
    return dict(local=(pairs.count,pairs.win),matched=conditioned(global_rate),
                whole=(total,other),distant=(distant,opposed),
                combination=conditioned(estimate),agree=(total,np.where(majority,other,0)),
                restrained=conditioned(minimum),cap=(cap,.5*cap*(global_rate+1.).clip(0.,2.)))
def rerank(batch,pairs,policy='matched',*,signed=False,cached=None):
    v=sources(batch,pairs)if cached is None else cached
    if policy not in v:raise ValueError('unrecognized speaker pool')
    count,win=v[policy]
    if np.issubdtype(win.dtype,np.floating):win=np.minimum(count,np.maximum(0.,win))
    return apply(batch,pairs,'signed_contest'if signed else 'contest',count=count,win=win)
def predict(known,veto,fp,raw,neutral,order,nominees,probability,*,policy='matched',signed=False,depth=10):
    x=state(known,veto,fp,raw,neutral,order,nominees,probability)
    output=rerank(x,terms(x,depth),policy,signed=signed)
    np.testing.assert_array_equal(known[output],known[order])
    np.testing.assert_array_equal(output[veto],order[veto])
    return output
