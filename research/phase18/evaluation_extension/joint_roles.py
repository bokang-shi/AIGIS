"""Deterministic support-only routing, applicable to caller-supplied chemistry."""
import numpy as np
def check(known,*matrices):
    if known.ndim!=1 or known.dtype!=bool or not matrices:raise ValueError('Expected historical support mask')
    for x in matrices:
        if x.ndim!=2 or x.shape[1]!=10 or x.shape!=matrices[0].shape or x.dtype.kind not in 'iu':
            raise ValueError('Expected aligned top ten matrices')
        if (x<0).any() or (x>=len(known)).any() or (np.diff(np.sort(x,axis=1).astype(np.int64),axis=1)<=0).any():
            raise ValueError('Invalid slate')
def preserve(primary,secondary,known,freeze=0,order_only=False):
    """Keep originally unsupported targets at every exact position."""
    check(known,primary,secondary)
    if freeze not in (0,5):raise ValueError('Supported prefixes are 0 and 5')
    mandatory=~known[primary]|(np.arange(10)<freeze)
    inside=(secondary[:,:,None]==primary[:,None,:])
    admissible=known[secondary]&~(inside&mandatory[:,None,:]).any(2)
    if order_only:admissible&=inside.any(2)
    fallback=~mandatory&~(inside&admissible[:,:,None]).any(1)
    allowed=np.column_stack((admissible,fallback))
    available=np.column_stack((secondary,primary))
    take=allowed&(allowed.cumsum(1)<=(~mandatory).sum(1)[:,None])
    out=primary.copy();out[~mandatory]=available[take]
    check(known,out)
    if not np.array_equal(out[mandatory],primary[mandatory]) or not np.array_equal(known[out],known[primary]):
        raise ValueError('Support positions changed')
    if order_only and not np.array_equal(np.sort(out,axis=1),np.sort(primary,axis=1)):
        raise ValueError('Membership changed')
    return out
def guard(primary,secondary,known,gate):
    """Select the complete secondary list when a fixed evidence condition holds."""
    check(known,primary,secondary)
    gate=np.asarray(gate)
    if gate.shape!=(len(primary),) or gate.dtype!=bool:raise ValueError('One binary choice per supplied query')
    return np.where(gate[:,None],secondary,primary)
def locked_head(primary,secondary,known):
    check(known,primary,secondary)
    protect=~known[primary[:,0]]
    possible=np.column_stack((primary[:,0],secondary))
    alive=np.column_stack((protect,~((primary[:,:1]==secondary)&protect[:,None])))
    out=possible[alive&(alive.cumsum(1)<=10)].reshape(-1,10)
    check(known,out)
    return out
def combine(orders,known):
    """Equal-weight, rank-only fusion in the fixed order of salts."""
    check(known,*orders)
    z=np.column_stack(orders)
    out=np.empty_like(orders[0])
    for start in range(0,len(z),512):
        sl=slice(start,start+512);x=z[sl]
        eq=x[:,:,None]==x[:,None,:]
        score=(eq*np.tile(2520//np.arange(1,11),len(orders))).sum(2)
        # Stable ties by higher rank first, then the predeclared source order.
        raw=x.reshape(len(x),len(orders),10).transpose(0,2,1).reshape(x.shape)
        strength=score.reshape(len(x),len(orders),10).transpose(0,2,1).reshape(x.shape)
        repeated=np.tril(raw[:,:,None]==raw[:,None,:],-1).any(2)
        ix=np.argsort(-np.where(repeated,0,strength),axis=1,kind='stable')[:,:10]
        out[sl]=np.take_along_axis(raw,ix,axis=1)
    check(known,out)
    return out
