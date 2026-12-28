"""Pure per-query placement compatible with archived and recomputed front-end orders."""
from dataclasses import dataclass,asdict
from types import SimpleNamespace as NS
import numpy as np

@dataclass(frozen=True)
class Rule:
    scorer:str='fused'
    mass:float=.34
    preserve:int=1
    admit:int=5
    cost:float=.2
    require:str='probability'
    exchange_only:bool=False

def plans():
    out={'registered':Rule()}
    for name in ('fused','decoy','source','plain','ungated','point','list'):
        if name!='fused':out[name+'_test']=Rule(name)
        out[name+'_order']=Rule(name,preserve=0,admit=10)
        out[name+'_top']=Rule(name,preserve=1,admit=10)
        out[name+'_entry']=Rule(name,preserve=10,exchange_only=True)
    for name in ('fused','decoy','source','positive','gate','probability','ensemble','evidence','confidence','residual'):
        out[name+'_wide']=Rule(name,.5,0,3,0.,'none')
        out[name+'_strict']=Rule(name,.26,3,7,.32,'sign')
        out[name+'_chase']=Rule(name,.17,0,10)
    return out
def base(native,utility,entry,current):
    if native.ndim!=2 or native.shape[1]!=72 or utility.shape!=native.shape or entry.shape!=native.shape:
        raise ValueError('Require aligned 72-way inputs.')
    if current.shape!=(len(native),10):raise ValueError('Require an aligned current ten.')
    assert (np.diff(np.sort(current,axis=1),axis=1)>0).all()and np.min(current)>=0
    mask=native>=0
    assert mask.sum(1).min()>=10 and np.isfinite(utility[mask]).all()and np.isfinite(entry[mask]).all()
    s=np.sort(native,axis=1)
    assert not np.any((s[:,:-1]>=0)&(np.diff(s,axis=1)==0))
    exists=current[:,:,None]==native[:,None,:]
    active=exists.any(2);seen=exists.any(1)
    r=np.arange(len(native))[:,None]
    source=exists.argmax(2)
    valid=mask&~seen
    u=np.where(active,utility[r,source].astype('f'),0.)
    support=np.where(active,entry[r,source].astype('f'),0.)
    both=active[:,1:]&active[:,:-1]
    gap=np.where(both,np.maximum(.055,u[:,:-1]-u[:,1:]),.33)
    level=-np.cumsum(np.column_stack([np.zeros(len(native),'f'),gap]),axis=1)
    at=np.where(active,np.arange(10),-1).max(1).clip(0)
    q=r.ravel()
    # Reference the weakest available incumbent. An unselected nominee cannot
    # acquire an initial lead simply because the upstream guard excluded it.
    x=np.where(valid,utility,0.).astype('f')-u[q,at,None]
    y=np.where(valid,entry,0.).astype('f')-support[q,at,None]
    margin=np.minimum(-.05,.7*x+.3*y)
    shifted=level[q,at,None]+margin.clip(-16.,-.05)
    return NS(native=native,mask=mask,offer=valid,visible=active,current=current,r=r,
              slot=source,prior=level,offset=shifted,position=np.arange(10)[None,:])

def gate(pred):
    z=pred.astype('f')
    assert np.isfinite(z).all()and z.shape[-1]==5
    utility,report,sign,mixture,spread=z.transpose(2,0,1)
    positive=-np.logaddexp(0.,-report)-np.logaddexp(0.,-sign)
    return NS(raw=utility,mark=report,sign=sign,gate=mixture,sd=spread,positive=positive)
def compare(d,values):
    z={k:gate(v)for k,v in values.items()}
    a=z['fused'];direct=z['source'];control=z['decoy']
    candidates={k:v.raw for k,v in z.items()}
    candidates.update(positive=a.positive,gate=a.gate,probability=a.mark,
       ensemble=.5*a.raw+.3*a.positive+.2*a.gate,
       confidence=a.raw-.85*a.sd,evidence=a.raw-direct.raw,
       residual=a.raw-.5*(direct.raw+control.raw))
    return z,candidates

def generate(d,z,values,rule):
    s=values[rule.scorer]
    prior=z.get(rule.scorer,z['fused'])
    idx=d.slot;r=d.r
    # One global scale per query, no cross-query standardisation.
    guide=s[r,idx]
    floor=np.where(d.visible,guide,np.inf).min(1,keepdims=True)
    peak=np.where(d.visible,guide,-np.inf).max(1,keepdims=True)
    own=np.where(d.visible,-d.prior,0.).max(1,keepdims=True)
    own=np.clip(own,2.,12.)
    amplitude=np.maximum(peak-floor,1.5)
    rate=np.clip(own/amplitude,.5,2.)
    val=d.prior*(1.-rule.mass)+rule.mass*rate*guide
    if rule.exchange_only:order=np.broadcast_to(d.position,guide.shape)
    else:
        alive=d.visible&(d.position>=rule.preserve)
        sort=np.argsort(-np.where(alive,val,-np.inf),axis=1,kind='stable')
        order=np.where(alive,sort[r,(alive.cumsum(1)-1).clip(0)],d.position)
    out=d.current[r,order].copy()
    if rule.admit<10:
        cost=d.offset*(1.-rule.mass)+rule.mass*rate*s
        chosen=np.where(d.offer,cost,-np.inf).argmax(1)[:,None]
        init=idx[r,order]
        adv=cost[r,chosen]-val[r,order]
        ok=d.visible&(d.position>=rule.admit)&(adv>rule.cost)&d.offer.any(1)[:,None]
        if rule.require in ('probability','sign'):
            ok&=prior.positive[r,chosen]>=prior.positive[r,init]
        if rule.require=='sign':
            ok&=prior.sign[r,chosen]>=prior.sign[r,init]
        update=np.where(ok,adv,-np.inf).argmax(1)
        q=np.flatnonzero(ok.any(1))
        out[q,update[q]]=d.native[q,chosen[q,0]]
    assert (np.diff(np.sort(out,axis=1),axis=1)>0).all()
    np.testing.assert_array_equal(out[~d.visible],d.current[~d.visible])
    keep=min(rule.preserve,rule.admit)
    np.testing.assert_array_equal(out[:,:keep],d.current[:,:keep])
    return out
def apply(native,utility,entry,current,predictions,rules=None):
    d=base(native,utility,entry,current)
    if any(v.shape!=(*native.shape,5)for v in predictions.values()):raise ValueError('Invalid estimate shape')
    a,s=compare(d,predictions)
    out={k:generate(d,a,s,t)for k,t in (plans()if rules is None else rules).items()}
    for k,v in s.items():
        chosen=np.argsort(-np.where(d.mask,v,-np.inf),axis=1,kind='stable')[:,:10]
        out['raw_'+k]=d.native[d.r,chosen]
    return out
def active(native,utility,entry,current,prediction,rule=Rule()):
    """One deployable arm, with no outcome, identity lookup or alternative query."""
    d=base(native,utility,entry,current)
    if prediction.shape!=(*native.shape,5):raise ValueError('Invalid estimate shape')
    v=gate(prediction)
    return generate(d,{'fused':v},{'fused':v.raw},rule)

