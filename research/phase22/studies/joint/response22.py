"""A pharmacological measurement model for both the recipient and its voters.

This file deliberately has no project paths, target labels or lookup tables.
Every operation depends only on one molecule or the currently supplied graph.
"""
from __future__ import annotations
import numpy as np
from scipy.special import expit

def logits(p):
    q=np.clip(p,1.e-8,.9999999)
    return np.log(q)-np.log1p(-q)

def individual(z,predictions,suffix='.165'):
    """Factor the chance of an active report into testing and conditional sign."""
    p={k:expit(predictions[k+suffix])for k in ['seen','fraction','active','weak','conditional']}
    seen=p['seen']*p['conditional']
    fractional=p['fraction']*p['conditional']
    overall=logits((seen+fractional+p['active'])/3.)
    conditional=np.log(p['conditional'].clip(1.e-5))
    # When tested-conditional evidence is poor, downgrade the reported margin.
    # Keep the coefficient of the base margin positive.
    direction=.65*z+.35*logits(fractional)-1.3*p['weak']
    return dict(origin=z,ensemble=.45*z+.55*overall,conditional=direction,selective=z+.45*conditional,
        fusion=.5*direction+.5*overall+.21*conditional,
        portable=.60*z+.40*logits(fractional)+.25*conditional,
        selective_fusion=.6*direction+.4*overall+.51*conditional,signal=conditional)

def matrix(ids,x,n):
    ans=np.zeros((len(x),n),'f')
    ans[np.arange(len(x))[:,None],ids]=x
    return ans

def distribution(ids,margin,n):
    raw=expit(margin.astype('d'))
    return matrix(ids,raw/raw.sum(1,keepdims=True),n)

def target_penalty(ranking,ids,conditional,strength):
    """Local conflict among nominated targets only. Missing votes are neutral."""
    result=ranking.copy()
    idx=(np.arange(len(conditional))[:,None],ids)
    # Relative to .75 conditional probability, do not promote a target by a
    # large factor just because the prior for an absent feature is undefined.
    result[idx]*=np.exp((conditional-np.log(.75)).clip(-2.,.20)*strength)
    result/=result.sum(1,keepdims=True)
    return result

def conservative(trust,own,other):
    """Shrink trust when distributed support has small overlap with self.

    Jensen or entropy alone would reject diverse panels even on new targets.
    Hellinger affinity models evidence alignment without requiring top-1 agreement.
    """
    affinity=np.sqrt(np.maximum(own*other,0.)).sum(1,dtype='d').clip(0.,1.)
    return trust*(.63+.37*affinity)
