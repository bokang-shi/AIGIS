"""Optional Joint Prediction after the signed panel and ActiveMode.propose.

No benchmark, assay, study, fold assignment or particular protein is looked up.
Every call to vote() must contain exactly one supplied library. Only place()
may be batched to control the memory cost of the calibrated pair solver.
"""
import numpy as np
from context_ballot19 import split
from pair_credible19 import guard

def _require(flag,message):
    if not flag:raise ValueError(message)
def _take(x,index):
    return np.take_along_axis(x,index,axis=1)
def _ten(a,n):
    _require(a.shape==(n,10) and a.dtype.kind in 'iu' and len(a)>0,'ten raw identifiers required')
    _require(a.min()>=0 and a.max()<2637 and np.all(np.diff(np.sort(a.astype('i4'),axis=1),axis=1)>0),
             'invalid or duplicate protein')
def _input(fp,clear,n):
    _require(fp.dtype==np.uint8 and fp.shape==(n,5,256),'five ordered molecular fingerprint views')
    _require(clear.dtype==bool and clear.shape==(n,),'chemical eligibility mask')

def place(app,fp,admitted,position,sign,native,utility,delta,clear,*,held_fold=None):
    """Apply the 72-way molecular ordering offset to the signed panel's ten.

    admitted is in admission order with ties settled upstream. position and
    sign follow that ten. native, utility (unaltered pre-review scalar),
    and delta (ActiveMode.propose diagnostics) use native candidate order.
    A vetoed row must arrive in its exact fallback order and is passed through.
    """
    from tournament19 import solve
    n=len(admitted)
    _input(fp,clear,n);_ten(admitted,n)
    _require(position.shape==sign.shape==(n,10),'misaligned placement or sign')
    _require(native.shape==utility.shape==delta.shape==(n,72),'72-column native alignment')
    _require(np.isfinite(position[clear]).all()and np.isfinite(sign[clear]).all(),'invalid score')
    _require(np.isfinite(delta).all()and not delta[~clear].any()and not delta[native<0].any(),'invalid residual')
    app.model.check(native,clear)
    app.model.check(admitted,clear)
    eq=admitted[:,:,None]==native[:,None,:]
    match=eq.any(2)
    shift=np.where(match,_take(delta,eq.argmax(2)),0.)
    # Unavailable candidates keep their original evidence. Their placement can
    # still change indirectly when neighbours with an estimate move.
    score=np.where(clear[:,None],position+shift,0.)
    raw=np.argsort(-score,axis=1,kind='stable')
    before=_take(admitted,raw)
    _,state=app.finish(fp,native,utility,before,clear,held_fold=held_fold)
    # If the original native order conflicts with the current Joint order, do
    # not permit a molecular reversal. Unsupported edges cannot be crossed.
    order=solve(state['preference'],state['valid'],state['gap']>=0.)
    placed=_take(raw,order);after=_take(admitted,placed)
    _require(np.array_equal(after[~state['valid']],before[~state['valid']]),'unsupported review')
    def margin(x):
        top=_take(x,placed[:,:2])
        return np.where(clear,top[:,0]-top[:,1],0.)
    _require(np.array_equal(after[~clear],admitted[~clear]),'alias override')
    return after,margin(score),margin(np.where(clear[:,None],sign,0.))

def vote(fp,aliases,order,gap,sign,clear,*,speaker=None):
    """Respond to supplied-library recurrence after per-query placement.

    speaker defaults to the same forecast. Optional alternate forecasts are
    used as a diagnostic while preserving each query's eligible target pair.
    """
    n=len(order);_input(fp,clear,n);_ten(order,n)
    _require(gap.shape==sign.shape==(n,),'first-minus-second margins required')
    if speaker is not None:_ten(speaker,n)
    cost=.5*(gap+sign)
    total,near,far=split(order,aliases,clear,speaker,fp)
    def majority(v):
        return (v.voters>=3)&(v.other*2>v.voters)
    both=majority(near)&majority(far)
    options=dict(own=guard(total,order,cost),separated=guard(total,order,cost,replicated=both),
        near=guard(near,order,cost),far=guard(far,order,cost),
        discount=guard(total,order,cost,'slow'),signed=guard(total,order,sign,'veto'))
    for x in options.values():
        _require(np.array_equal(x[:,2:],order[:,2:]) and
                 np.array_equal(np.sort(x[:,:2],1),np.sort(order[:,:2],1)) and
                 np.array_equal(x[~clear],order[~clear]),'forbidden change')
    return options,dict(votes=total.voters,other=total.other,near=near.voters,near_other=near.other,
         far=far.voters,far_other=far.other,replicated=both,margin=cost)
