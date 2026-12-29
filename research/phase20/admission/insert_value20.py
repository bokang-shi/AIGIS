"""Exact utility of inserting a single candidate before a suffix of a displayed ten.

Only training calls receive signs. Unknown targets are treated as unreported, never weak.
"""
from types import SimpleNamespace as NS
import numpy as np

D=10
WEIGHT=np.r_[1./(np.arange(1,D)*(np.arange(1,D)+1)),1./D]
assert abs(WEIGHT.sum()-1.)<1e-12
def check_membership(ids):
    if ids.ndim!=2 or ids.shape[1]!=D or ids.dtype.kind not in 'iu':
        raise ValueError('Expected ten integer positions per row')
    if (ids<0).any() or not np.all(np.diff(np.sort(ids,axis=1),axis=1)>0):
        raise ValueError('Positions must be distinct nonnegative indices')

def opportunities(display,total):
    """Price of displacing suffix members, all 55 admissible [r,p) intervals.
    For a reported candidate with value y in {0,1}, delta AP = y*capacity - cost.
    """
    if display.ndim!=2 or display.shape[1]!=D or total.shape!=(len(display),):
        raise ValueError('Display mismatch')
    active=display>0
    if (active.sum(1)>total).any():raise ValueError('Undercounted query')
    unit=WEIGHT[None,:]*(1+np.cumsum(active,axis=1)-active)/np.clip(total[:,None],1,D)
    # Negative-only queries are not in the MAP denominator.
    unit[total==0]=0.
    def cumul(x):
        s=np.zeros((len(display),D+1),'d')
        s[:,1:]=np.cumsum(x,axis=1)
        return s[:,None,:]-s[:,:,None]
    return NS(capacity=cumul(unit),cost=cumul(unit*active))
def actions(current,promote,slot):
    """Apply at most one selected move per row. A slot of -1 abstains."""
    check_membership(current)
    if promote.shape!=(len(current),)or slot.shape!=(len(current),):
        raise ValueError('Actions must align to rows')
    old=np.where(current==promote[:,None],np.arange(D),D).min(axis=1)
    if (slot < -1).any()or(slot>=old).any()or np.any((slot>=0)&(promote<0)):
        raise ValueError('A move must precede the original position')
    order=current.copy()
    r=np.arange(D)[None,:]
    move=(slot[:,None]>=0)&(r>=slot[:,None])&(r<=old[:,None])
    order[move]=np.where(slot[:,None]==r,promote[:,None],np.roll(current,1,axis=1))[move]
    check_membership(order)
    return order
def _verify():
    rng=np.random.default_rng(704021)
    n=912
    displayed=np.broadcast_to(np.arange(10,dtype='i2'),(n,D)).copy()
    y=rng.choice(np.array([-1,0,1],dtype='i1'),(n,21),p=[.21,.61,.18])
    y[:3]=0;y[3:7]=1;y[7:11]=-1
    total=(y>0).sum(1)
    table=opportunities(y[:,:10],total)
    errors=[]
    def ap(x):
        z=np.take_along_axis(y,x,axis=1)>0
        return ((z.cumsum(1)/np.arange(1,11))*z).sum(1)/np.clip(total,1,10)
    baseline=ap(displayed)
    for r in range(D):
        for p in range(r+1,D+1):
            who=np.full(n,p,dtype='i2')
            result=actions(displayed,who,np.full(n,r,dtype='i2'))
            formula=table.capacity[:,r,p]*(y[:,p]>0)-table.cost[:,r,p]
            err=np.max(np.abs(formula-(ap(result)-baseline)))
            assert err<1.e-12,(p,r,err)
            errors.append(float(err))
    np.testing.assert_array_equal(displayed,actions(displayed,np.full(n,-1),np.full(n,-1)))
    print('UTILITY PARITY',n*len(errors),max(errors),flush=True)
if __name__=='__main__':_verify()
