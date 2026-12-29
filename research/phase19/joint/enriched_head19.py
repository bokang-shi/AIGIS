"""One-move nomination enrichment on a supplied list. No learned models required here."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import numpy as np
import component_tail19 as tail
import enrichment_core19 as fixed

def check():
    for module,h in ((fixed,'1e2595877cf14310063b4d4775716be82f7c4d4d02096983ae5916a68d6f0046'),
                     (tail,'b9b12e525cc618399d96346b646d8106dbd9796ad87074ff90e93591d757b772')):
        if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()!=h:
            raise ValueError('Mismatched service code')
    return tail.check()

def propose(base,independent,rep,owner,corrected,distant):
    api=tail.api
    n=len(base)
    api.outside.assert_order(independent,n)
    if len(rep)!=corrected.speakers or not np.all(corrected.eligible[rep]):
        raise ValueError('Invalid representative selection')
    if np.any(~np.isin(owner[corrected.eligible],rep))or not np.array_equal(owner[rep],rep):
        raise ValueError('Alias map differs from prior correction')
    mask=corrected.eligible&distant
    rank=tail.apply(base,corrected,distant=distant)
    result={**corrected.orders,'rank_one':rank}
    if not len(rep):
        result.update({k:base.copy()for k in ('first_only','head_rate','small','positive')})
        return result
    a=corrected.evidence
    nearest=a.support[:,None]
    exterior=np.where(corrected.eligible[:,None],len(rep)-nearest-1,0)
    def outside(size,local):
        names=independent[rep,:size]
        total=np.bincount(names.ravel(),minlength=api.outside.WIDTH)[base]
        own=(independent[owner,None,:size]==base[:,:,None]).any(2)
        count=np.where(corrected.eligible[:,None],total-own-local,0)
        if np.any(count<0)or np.any(count>exterior):raise ValueError('Component or studies changed')
        return count
    listed=outside(10,a.listed)
    leader=outside(1,a.first)
    allowed=mask[:,None]&a.active
    bonus=np.where(mask[:,None],a.bonus,0.)
    move=fixed.rate(a.listed,nearest,listed,exterior,allowed)
    for name,y in [('first_only',move),('positive',np.maximum(0,move)),
          ('head_rate',fixed.rate(a.first,nearest,leader,exterior,allowed)),
          ('small',fixed.rate(a.listed,nearest,listed,exterior,allowed,6))]:
        result[name]=fixed.qualified(base,rank,bonus,y)
        np.testing.assert_array_equal(result[name][~mask],base[~mask])
    return result

def apply(base,independent,packed,raw,neutral,clear,*,distant,corrected=None):
    """An optional correction on Joint or Independent predictions.

    If supplied, corrected must be component_lead19.apply on the same arrays.
    Reuse an earlier component result to avoid rebuilding its pairwise graph.
    """
    api=tail.api
    if corrected is None:
        corrected=api.apply(base,independent,packed,raw,neutral,clear,distant=distant)
    alias,valid,rep=api.chemistry.canonical(raw.astype('S14'),neutral.astype('S14'),packed,clear)
    if not np.array_equal(valid,corrected.eligible):raise ValueError('Changed clearance')
    lookup=np.zeros(len(clear),'i4')
    lookup[alias[rep]]=rep
    owner=lookup[alias]
    scores=propose(base,independent,rep,owner,corrected,distant)
    return SimpleNamespace(orders=scores,eligible=valid,speakers=len(rep),evidence=corrected.evidence)

def light(independent,packed,raw,neutral,clear,*,distant):
    """Start directly from the study prediction without a learned Joint layer."""
    return apply(independent,independent,packed,raw,neutral,clear,distant=distant)
