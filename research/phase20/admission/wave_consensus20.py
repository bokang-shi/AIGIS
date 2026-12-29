"""Response-consensus correction for the supplied, approved original top ten."""
import numpy as np
import corroboration20 as guards
from types import SimpleNamespace as NS

def amend(current,native,utility,logits,names,support):
    """Inputs are aligned by original top ten position. No target-specific exceptions."""
    if current.ndim!=2 or current.shape[1]!=10 or native.shape!=utility.shape or native.shape!=(len(current),72):
        raise ValueError('incompatible slate')
    if not np.isfinite(logits).all() or logits.shape!=(*current.shape,len(names)) or support.shape!=current.shape:
        raise ValueError('incompatible biological estimate')
    if np.min(current)<0 or not (np.diff(np.sort(current,axis=1),axis=1)>0).all():raise ValueError('invalid nominations')
    g=current[:,:,None]==native[:,None,:]
    assert not (g.sum(2)>1).any()
    seen=g.any(2);r=np.arange(len(g))[:,None]
    u=utility[r,g.argmax(2)].astype('f')
    assert np.isfinite(u[seen]).all()
    gaps=np.where(seen[:,:-1]&seen[:,1:],np.maximum(.04,u[:,:-1]-u[:,1:]),.25)
    base=-np.cumsum(np.column_stack((np.zeros(len(g),'f'),gaps)),axis=1)
    s={n:v for n,v in zip(names,logits.astype('f').transpose(2,0,1))}
    a=s['biology']-s['direct']
    value=base+.2*support.astype('f')*a.clip(-3.,3.)
    def favor(v):return v[:,:,None]>v[:,None,:]
    permit=favor(s['sequence']-s['direct'])&favor(s['annotation']-s['direct'])
    permit&=favor(s['biology']-s['rotation'])
    x=NS(r=r,current=current,visible=seen)
    out=guards.adjacent(x,value,permit)
    np.testing.assert_array_equal(out[~seen],current[~seen])
    np.testing.assert_array_equal(np.sort(out,1),np.sort(current,1))
    return out
def weights(eligible,hist):
    mass=hist[1].astype('f8')
    if len(mass)!=2117 or np.any(mass<0.) or not mass.max():raise ValueError('wrong historical support')
    support=np.full(2637,np.nan,dtype='f')
    support[eligible]=mass/(mass+np.median(mass[mass>0]))
    return support
def apply(gallery,packet,native,utility,current):
    """Take a Gallery instance and the packet it returned from offer()."""
    out=current.copy()
    if len(packet.use)!=len(current) or packet.raw is None:raise ValueError('missing estimates')
    r=packet.positions
    if not len(r):return out
    np.testing.assert_array_equal(packet.eligible,gallery.eligible)
    row=current[r]
    support=weights(gallery.eligible,gallery.sc.obj.support)[row]
    if not np.isfinite(support).all():raise ValueError('unknown receptor axis')
    at=np.searchsorted(gallery.eligible,row)
    raw=packet.raw[np.arange(len(r))[:,None],at]
    out[r]=amend(row,native[r],utility[r],raw,packet.names,support)
    return out
