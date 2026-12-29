"""Membership-preserving Joint Prediction for one 20,429-protein library.

Scalar cutoffs are operational, not calibrated P-values. The chemistry and
upstream 18-candidate nominations must be supplied by the caller. No query,
receptor, publication or split identities are parameters of this module.
"""
from types import SimpleNamespace as NS
import numpy as np
import series_near19 as base

def state(known,veto,fp,raw,neutral,order,nominees,probability):
    alias,use,active,signed=base.local(known,veto,fp,raw,neutral,order,nominees,probability)
    first=base.head(fp,alias,use,order,active,signed)[0]
    valid,activity,margin=base.side(order,first,use,active,signed)
    return NS(fp=fp,alias=alias,use=use,original=order,start=first,valid=valid,
              active=activity,sign=margin)

def terms(batch,depth):
    if depth not in (3,5,10):raise ValueError('pair depth')
    count,win=base.support(batch.fp,batch.alias,batch.use,batch.original,batch.start,depth)
    a,b=np.triu_indices(depth,1)
    eligible=batch.valid[:,a]&batch.valid[:,b]
    return NS(depth=depth,count=count,win=win,a=a,b=b,eligible=eligible,
              diff=batch.sign[:,a]-batch.sign[:,b],gap=batch.active[:,a]-batch.active[:,b])

def apply(batch,t,rule,*,count=None,win=None):
    """Move a challenger only past incumbents it defeats directly."""
    n=len(batch.start)
    if count is None:count,win=t.count,t.win
    if count.shape!=t.count.shape or win.shape!=count.shape or np.any((win<0)|(win>count)):
        raise ValueError('malformed counts')
    weight=(2.*win-count)/np.sqrt(count.clip(1))
    a,b=t.a,t.b
    barrier=1.645
    enabled=t.eligible&(count>=3)
    if rule not in ('contest','signed_contest'):
        enabled&=b>=2
    if rule=='protected':enabled&=a>0
    elif rule=='recipient5':enabled&=b<5
    elif rule=='both':barrier=barrier+base.prior(.5*(t.diff+t.gap))
    elif rule in ('signed_head','signed_contest'):
        barrier=barrier+np.where(a==0,base.prior(t.diff),0.)
    elif rule=='preserve_sign':
        enabled&=(a>0)|(t.diff<=0.)
    elif rule=='weak_risk':
        # Reject a new leader when its own measured sign head is negative
        # and also below the previous leader's conditional preference.
        enabled&=(a>0)|(t.diff<=0.)|(batch.sign[:,b]>=0.)
    elif rule not in ('contest','votes'):raise ValueError(rule)
    first=1 if rule in ('contest','signed_contest') else 2
    result=batch.start.copy()
    if first==2:
        permit=np.zeros((n,t.depth,t.depth),bool)
        permit[:,a,b]=enabled&(weight>barrier)
        result=base.insert(batch.start,permit,t.depth)
    else:
        # Directly compare the head to the wider speakers exactly once.
        permit=np.zeros((n,t.depth,t.depth),bool)
        permit[:,a,b]=enabled&(weight>barrier)
        ix=np.broadcast_to(np.arange(t.depth),(n,t.depth)).copy();r=np.arange(n)
        for i in range(first,t.depth):
            for j in range(i,0,-1):
                prev=ix[:,j-1].copy()
                ok=(ix[:,j]==i)&permit[r,prev,i]
                ix[ok,j]=prev[ok];ix[ok,j-1]=i
        result[:,:t.depth]=base.take(batch.start,ix)
    np.testing.assert_array_equal(np.sort(result,1),np.sort(batch.original,1))
    np.testing.assert_array_equal(result[~batch.valid],batch.start[~batch.valid])
    if rule=='protected':np.testing.assert_array_equal(result[:,0],batch.start[:,0])
    return result

def predict(known,veto,fp,raw,neutral,order,nominees,probability,*,depth=5,rule='votes'):
    """Run after covered narrow replacement on a single supplied library.

    Input order uses the uncorrected pre-consensus head. Returned IDs have
    the same shape, role positions and membership as order. A singleton, a
    duplicate-only supplied library and a wholly vetoed group are unchanged.
    """
    x=state(known,veto,fp,raw,neutral,order,nominees,probability)
    y=apply(x,terms(x,depth),rule)
    np.testing.assert_array_equal(known[y],known[order])
    np.testing.assert_array_equal(y[veto],order[veto])
    return y
