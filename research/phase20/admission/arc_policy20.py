"""Pure per-query placement for out-of-sample historical evidence.

No lookup by identity or access to evaluation labels. A supplied candidate
may be exchanged only once and incumbents absent from the native catalogue
scores stay in place.
"""
from dataclasses import dataclass
from types import SimpleNamespace as NS
import numpy as np

@dataclass(frozen=True)
class Menu:
    order:str=''
    scale:float=.2
    admit:str=''
    protect:int=0
    first:int=7
    odds:float=4.
    condition:bool=False
    risk:float=0.
def policies():
    options={'registered':Menu('source',.2,'separate')}
    for name in ('source','signed','true','null','exposed','recorded','distinct','measured','opposition'):
        options[name+'_order']=Menu(name)
        options[name+'_tail']=Menu(name,protect=3)
    for name in ('separate','coverage','mixed','fixed','moved','report','joint','exposed','shifted'):
        options[name+'_entry']=Menu(admit=name)
    options.update(dict(broad=Menu('source',.2,'separate',0,5,2.),
        cautious=Menu('source',.2,'separate',0,7,4.,True,.35),
        combination=Menu('signed',.2,'joint',0,7,4.,True,.1),
        observe=Menu('exposed',.2,'exposed'),phenotype=Menu('measured',.2,'report'),
        recovery=Menu(admit='separate',first=5,odds=1.25),full_width=Menu(admit='joint',first=5,odds=1.25),
        last=Menu(admit='joint',first=9,odds=2.,condition=True),
        guarded=Menu(admit='separate',first=7,odds=4.,condition=True,risk=.35),
        matched=Menu('true',.2,'mixed'),reassigned=Menu('null',.2,'moved')))
    return options
def evidence(ids,raw,native,entry,utility,current,eligible):
    assert ids.ndim==2 and ids.shape[1]==302 and raw.shape==(*ids.shape,10)
    assert native.shape==(len(ids),72) and entry.shape==utility.shape==native.shape
    assert np.min(ids)>=-1 and np.max(ids)<len(eligible)
    assert np.all(ids[:,:10]>=0) and np.isfinite(raw).all()
    assert np.isfinite(entry[native>=0]).all()and np.isfinite(utility[native>=0]).all()
    assert (np.diff(np.sort(current,axis=1),axis=1)>0).all()
    order=eligible[ids]
    np.testing.assert_array_equal(order[:,:10],current)
    np.testing.assert_array_equal(np.where(ids[:,10:82]<0,-1,order[:,10:82]),native)
    occupied=current[:,:,None]==native[:,None,:]
    assert occupied.sum(2).max()<=1
    slot=occupied.argmax(2)
    visible=occupied.any(2)
    r=np.arange(len(ids))[:,None]
    val=utility[r,slot].astype('f')
    u=np.where(visible,val,0.)
    pair=visible[:,:-1]&visible[:,1:]
    gap=np.where(pair,np.maximum(.04,u[:,:-1]-u[:,1:]),.25)
    bound=-np.cumsum(np.column_stack((np.zeros(len(ids),'f'),gap)),axis=1)
    candidate=(ids[:,10:,None]!=ids[:,None,:10]).all(2)&(ids[:,10:]>=0)
    assert candidate.any(1).all()
    names=('exposed','shifted','witness','coverage','mixed','moved','fixed','separate','report','condition')
    channels={k:v for k,v in zip(names,raw.astype('f').transpose(2,0,1))}
    e,s=channels['report'],channels['condition']
    mix=-np.logaddexp(0.,-e)-np.logaddexp(0.,-s)
    channels['joint']=mix-np.log(-np.expm1(np.minimum(-1.e-7,mix)))
    v=channels
    # Estimate contrast on the identical competing support. Keep full
    # concentration changes separate from the sign contrasts.
    contrast={
        'source':v['separate']-v['moved'],
        'true':v['mixed']-v['coverage'],
        'null':v['moved']-v['coverage'],
        'signed':v['mixed']-v['moved'],
        'recorded':v['report']-v['coverage'],
        'measured':v['joint']-v['report'],
        'exposed':v['exposed']-v['shifted'],
        'opposition':v['joint']-v['moved'],
        'distinct':v['separate']-v['fixed']}
    return NS(id=ids,current=current,r=r,prior=bound,eligible=eligible,visible=visible,
              offer=candidate,curve=channels,supply=contrast)
def assign(d,rule):
    n=len(d.current)
    pos=np.broadcast_to(np.arange(10),(n,10))
    valid=d.visible.copy()
    if rule.order:
        change=np.clip(d.supply[rule.order][:,:10],-3.,3.)
        val=d.prior+rule.scale*change
        alive=valid&(pos>=rule.protect)
        # Stable ordering of the available identities. Protected seats
        # never leave their positions, even if no utility is supplied.
        choices=np.argsort(-np.where(alive,val,-np.inf),axis=1,kind='stable')
        select=choices[d.r,np.maximum(alive.cumsum(1)-1,0)]
        index=np.where(alive,select,pos)
    else:index=pos.copy()
    out=d.current[d.r,index].copy()
    if rule.admit:
        score=d.curve[rule.admit]
        mark=d.curve['report']
        direct=d.curve['condition']
        price=score-rule.risk*np.maximum(-direct,0.)
        choice=np.where(d.offer,price[:,10:],-np.inf).argmax(1)+10
        q=np.arange(n)
        current_support=mark[d.r,index]
        target=price[q,choice]
        advantage=target[:,None]-price[d.r,index]
        possible=valid&(pos>=rule.first)&(advantage>np.log(rule.odds))
        # Require additional evidence the receptor would have been assayed.
        possible&=mark[q,choice,None]>=current_support
        if rule.condition:possible&=direct[q,choice,None]>=direct[d.r,index]
        chosen=np.where(possible,advantage,-np.inf).argmax(1)
        take=possible.any(1)
        out[q[take],chosen[take]]=d.eligible[d.id[q[take],choice[take]]]
    assert np.all(out[~valid]==d.current[~valid]) and np.all(np.diff(np.sort(out,axis=1),axis=1)>0)
    return out
def rerank(ids,raw,native,entry,utility,current,eligible,menu=None):
    """Input ids are compact, native and returned IDs are original integers."""
    x=evidence(ids,raw,native,entry,utility,current,eligible)
    return {k:assign(x,v)for k,v in (policies() if menu is None else menu).items()}
