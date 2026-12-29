"""Optional pair consensus on a single supplied library. No fitted state."""
from typing import NamedTuple
import numpy as np

class Evidence(NamedTuple):
    other: np.ndarray
    voters: np.ndarray
    available: np.ndarray

def _check(order):
    order=np.asarray(order)
    if order.ndim!=2 or order.shape[1]<2 or order.dtype.kind not in 'iu':
        raise ValueError('need at least two integer identities per row')
    if (order<0).any()or (np.diff(np.sort(order.astype('i8'),axis=1),axis=1)==0).any():
        raise ValueError('duplicated or missing identity')
    return order

def _register(order,aliases,support=None,availability=None):
    a=_check(order)
    n=len(a);keys=np.asarray(aliases)
    if keys.ndim!=1 or len(keys)!=n or keys.dtype.kind not in 'iuSUV':
        raise ValueError('provide exact identity keys for all rows')
    if keys.dtype.kind in 'SU'and np.any(np.char.str_len(keys)==0):raise ValueError('empty identity')
    if keys.dtype.kind=='i'and (keys<0).any():raise ValueError('missing identity')
    _,group=np.unique(keys,return_inverse=True)
    group=group.ravel()
    if availability is None:use=np.ones(n,bool)
    else:
        use=np.asarray(availability)
        if use.dtype!=bool or use.shape!=(n,):raise ValueError('availability mask')
    first=a[:,:2].astype('i8')
    orient=(first[:,1]>first[:,0]).astype('i4')
    if support is None:preferred=orient.copy()
    else:
        support=_check(support)
        if len(support)!=n:raise ValueError('support alignment')
        loc=support[:,None,:]==first[:,:,None]
        pos=np.where(loc.any(2),loc.argmax(2),support.shape[1])
        preferred=np.where(pos[:,0]==pos[:,1],-1,np.where(pos[:,0]<pos[:,1],orient,1-orient))
    _,pair=np.unique(np.sort(first,axis=1),axis=0,return_inverse=True)
    pair=pair.ravel()
    # A duplicated alias contributes only one vote in total. Contradictions
    # across any available copies, including abstentions, remove this vote.
    marker=3*pair+preferred+1
    low=np.full(n,3*n+3,'i8');high=np.full(n,-1,'i8')
    np.minimum.at(low,group[use],marker[use])
    np.maximum.at(high,group[use],marker[use])
    good=use&(low[group]==high[group])&(preferred>=0)
    rep=np.full(n,n,'i8');rows=np.arange(n)
    np.minimum.at(rep,group[good],rows[good])
    return pair,group,orient,preferred,good,rows[rep[group]==rows],use

def evidence(order,aliases,support=None,availability=None):
    pair,group,orient,speaks,good,pick,use=_register(order,aliases,support,availability)
    count=np.bincount(pair[pick],minlength=len(pair))
    votes=np.bincount(pair[pick[speaks[pick]==1]],minlength=len(pair))
    n=count[pair]-good
    win=votes[pair]-(good&(speaks==1))
    other=np.where(orient==1,n-win,win)
    if np.any((other<0)|(other>n)|(n<0)):raise ValueError('inconsistent voter counts')
    return Evidence(other,n,use)

def select(order,vote,rule='wilson'):
    a=_check(order)
    other,n,use=vote
    if any(v.shape!=(len(a),)for v in vote):raise ValueError('alignment')
    if np.any((other<0)|(other>n)|(n<0)):raise ValueError('number of voters')
    if rule=='wilson':swap=2*other-n>1.645*np.sqrt(n)
    elif rule=='majority':swap=2*other>n
    elif rule=='qualified':swap=3*other>2*n
    else:raise ValueError('unknown choice')
    switch=swap&(n>=3)&use
    out=a.copy()
    out[switch,:2]=a[switch,:2][:,::-1]
    return out

def rerank(order,aliases,support=None,availability=None):
    x=evidence(order,aliases,support,availability)
    return select(order,x),x
