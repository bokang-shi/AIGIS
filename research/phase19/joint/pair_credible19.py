"""Confidence-preserving consensus. One supplied library per invocation."""
import numpy as np
from scipy.special import expit,ndtri
from pair_consensus19 import _register,evidence

def prior(margin):
    if not np.isfinite(margin).all():raise ValueError('nonfinite margin')
    return -ndtri(expit(-np.clip(margin,0.,36.)))

def guard(x,old,margin,rule='probit',replicated=None):
    other,n,use=x
    if np.shape(margin)!=np.shape(n)or len(old)!=len(n):raise ValueError('length')
    score=(2.*other-n)/np.sqrt(n.clip(1))
    if rule=='probit':bar=prior(margin)
    elif rule=='slow':
        score=score/(n.clip(1)**.25)
        bar=prior(margin)
    elif rule=='unit':bar=np.maximum(margin,0.)
    elif rule=='veto':bar=np.where(margin>0,np.inf,0.)
    else:raise ValueError('unknown choice')
    move=(score>1.645+bar)&(n>=3)&use
    if replicated is not None:
        if replicated.dtype!=bool or replicated.shape!=n.shape:raise ValueError('wrong repeated evidence')
        move&=replicated
    result=np.array(old,copy=True)
    result[move,:2]=old[move,:2][:,::-1]
    return result

def rerank(order,aliases,margin,signed,availability=None):
    """Pass real, recipient-aligned pre-agreement margins (slot 1 minus 2)."""
    v=evidence(order,aliases,availability=availability)
    return guard(v,order,.5*(margin+signed)),v

def replicated(order,aliases,split):
    # Two disjoint subsets of supplying identities. Exclude the entire
    # recipient alias from each. Demand a simple majority in both parts.
    if split.shape!=(len(order),)or not np.all(np.isin(split,[0,1])):raise ValueError('invalid partition')
    pair,group,orientation,choice,good,rep,valid=_register(order,aliases)
    if len(np.unique(group*2+split))!=len(np.unique(group)):raise ValueError('alias split')
    accept=np.ones(len(pair),bool)
    for side in (0,1):
        sel=rep[split[rep]==side]
        live=(split==side)&good
        n=np.bincount(pair[sel],minlength=len(pair))[pair]-live
        ix=sel[choice[sel]==1]
        votes=np.bincount(pair[ix],minlength=len(pair))[pair]-(live&(choice==1))
        opposition=np.where(orientation==1,n-votes,votes)
        accept&=(2*opposition>n)&(n>=3)
    return accept
