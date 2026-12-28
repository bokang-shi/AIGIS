"""Pure supplied-set collector. Preserve ineligible positions exactly."""
import numpy as np
from dataclasses import dataclass,asdict
from types import SimpleNamespace as NS
from scipy.special import log_expit

@dataclass(frozen=True)
class Exchange:
    odds:float=2.4
    confidence:float=.25
    protection:int=4
    condition:float=-.35
    size:int=1
    source:str='wide'
    direct:float=.22
    weak:float=.30
    allow_reorder:bool=False
    changes:int=1
def plans():
    return {
        'registered':Exchange(),
        'full':Exchange(protection=0),
        'second':Exchange(protection=1),
        'tail':Exchange(protection=8),
        'strict':Exchange(odds=5.,confidence=.8,condition=.0),
        'two':Exchange(size=2),
        'native':Exchange(source='native'),
        'vote':Exchange(source='all'),
        'affirm':Exchange(odds=1.2,confidence=0.,condition=-1.5),
        'weak':Exchange(weak=1.,condition=.0),
        'head':Exchange(odds=3.,protection=0,confidence=.35,condition=.0,changes=0,allow_reorder=True),
        'rank':Exchange(odds=2.,protection=0,condition=-.8,changes=0,allow_reorder=True),
        'coupled':Exchange(source='all',odds=2.4,protection=2,allow_reorder=True),
        'admit':Exchange(odds=1.,source='all',confidence=-15.,condition=-15.,protection=0,direct=-15.,weak=0.),
        'probability':Exchange(odds=1.,source='wide',confidence=-15.,condition=-15.,protection=0,direct=-15.,weak=0.)
    }
def locations(ids,current):
    if ids.ndim!=2 or current.shape!=(len(ids),10):raise ValueError('Mismatched anchors')
    t=np.sort(ids,axis=1)
    assert np.min(ids)>=-1 and not np.any((t[:,1:]>=0)&(np.diff(t,axis=1)==0))
    assert np.min(current)>=0 and not np.any(np.diff(np.sort(current,axis=1),axis=1)==0)
    active=np.arange(len(ids))[:,None]
    exists=current[:,:,None]==ids[:,None,:]
    frozen=~exists.any(2)
    slot=exists.argmax(2)
    # A missing upstream nominee remains untouched. Fill the network input
    # deterministically with its strongest available alternatives by native
    # order, without duplicating a visible member.
    if frozen.any():
        r=np.flatnonzero(frozen.any(1))
        available=(ids[r]>=0)&~exists[r].any(1)
        candidates=np.argsort(~available,axis=1,kind='stable')[:,:10]
        loc=(frozen[r].cumsum(1)-1).clip(0)
        slot[r]=np.where(frozen[r],np.take_along_axis(candidates,loc,axis=1),slot[r])
    assert np.min(ids[active,slot])>=0 and not np.any(np.diff(np.sort(slot,axis=1),axis=1)==0)
    return NS(ids=ids,current=current,visible=~frozen,slot=slot,seen=exists.any(1),r=active)
def capture(d,result):
    # NB logits may be averaged across identically trained seeds.
    s,report,sign,gain,loss,tie=(np.asarray(v,dtype='f')for v in result)
    assert s.shape==d.ids.shape and gain.shape==(*s.shape,10)
    assert all(np.isfinite(v).all()for v in (s,report,sign,gain,loss,tie))
    def diff(v):return v[:,:,None]-v[d.r,d.slot][:,None,:]
    p=log_expit(report)+log_expit(sign)
    weak=np.exp(log_expit(report)+log_expit(-sign))
    score=gain-loss
    norm=np.logaddexp(np.logaddexp(gain,loss),tie)
    net=np.exp(gain-norm)-np.exp(loss-norm)
    assert abs(score[d.r,d.slot,np.arange(10)]).max()<5.e-4
    orient=score[d.r,d.slot]
    assert abs(orient+orient.transpose(0,2,1)).max()<.001
    return NS(score=score,net=net,weak=diff(weak),confidence=diff(p),condition=diff(sign),
              direct=diff(s),positive=p,all=s)
def decide(d,t,policy):
    source=policy.source
    extra=np.arange(d.ids.shape[1])[None,:]>=72
    slots=(d.ids>=0)&~d.seen
    if source=='wide':slots&=extra
    elif source=='native':slots&=~extra
    elif source!='all':raise ValueError(source)
    protected=d.visible&(np.arange(10)[None,:]>=policy.protection)
    out=d.current.copy()
    allowed=(t.score>np.log(policy.odds))&(t.confidence>=policy.confidence)&(t.condition>=policy.condition)&(t.direct>=policy.direct)
    net=t.net-policy.weak*np.maximum(t.weak,0.)
    if policy.allow_reorder:
        # At most one internal promotion. The original occupants and the
        # separate entrant are addressed by their original positions.
        i,j=np.tril_indices(10,-1)
        ok=allowed[d.r,d.slot[:,i],j]&protected[:,i]&protected[:,j]
        value=net[d.r,d.slot[:,i],j]*(1./(1.+j)-1./(1.+i))
        value=np.where(ok,value,-np.inf)
        row=np.flatnonzero(value.max(1)>0)
        choice=value.argmax(1)[row]
        lo=j[choice];hi=i[choice]
        out[row,lo],out[row,hi]=out[row,hi],out[row,lo]
        protected[row,lo]=False;protected[row,hi]=False
    if policy.changes:
        offers=np.where(allowed&slots[:,:,None]&protected[:,None,:],net,-np.inf)
        for _ in range(policy.size):
            x=offers.reshape(len(out),-1).argmax(1)
            i,j=np.divmod(x,10)
            row=np.flatnonzero(offers[np.arange(len(out)),i,j]>0.)
            out[row,j[row]]=d.ids[row,i[row]]
            offers[row,i[row],:]=-np.inf
            offers[row,:,j[row]]=-np.inf
    assert np.min(out)>=0 and (np.diff(np.sort(out,axis=1),axis=1)>0).all()
    np.testing.assert_array_equal(out[~d.visible],d.current[~d.visible])
    np.testing.assert_array_equal(out[:,:policy.protection],d.current[:,:policy.protection])
    return out
def apply(ids,current,result,plan=None):
    d=locations(ids,current)
    t=capture(d,result)
    m=plans()if plan is None else plan
    out={k:decide(d,t,v)for k,v in m.items()}
    for name,raw in [('utility',t.all),('positive',t.positive)]:
        idx=np.argsort(-np.where(ids>=0,raw,-np.inf),axis=1,kind='stable')[:,:10]
        out['direct_'+name]=ids[d.r,idx]
    return out

