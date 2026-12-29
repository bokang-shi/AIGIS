"""Single-molecule shifted leaders and local votes on a caller-supplied library."""
from types import SimpleNamespace as NS
import numpy as np
import component_lead19 as candidate
import enriched_head19 as rate
import enrichment_core19 as scoring

def history(space,labels,lead,menu,distant):
    for v in (lead,menu):candidate.outside.assert_order(v,len(lead))
    data=candidate.outside.campaign(space,menu,labels)
    stats=candidate.votes(data,lead,menu)
    initial=candidate.menu(lead,stats,space.valid,distant)
    current=NS(orders=initial,evidence=stats,eligible=space.valid,speakers=len(space.rep))
    lookup=np.zeros(len(lead),'i4');lookup[space.alias[space.rep]]=space.rep
    active=rate.propose(lead,menu,space.rep,lookup[space.alias],current,distant)
    return active['first_only'],stats

def place(lead,packed,raw,neutral,clear,distant,menus):
    n=len(lead)
    if not n or packed.shape!=(n,5,256)or packed.dtype!=np.uint8:raise ValueError('chemistry')
    if clear.shape!=(n,)or clear.dtype!=bool or distant.shape!=(n,)or distant.dtype!=bool:raise ValueError('masks')
    for key in (raw,neutral):
        if key.shape!=(n,)or key.dtype.kind not in 'US'or not (np.char.str_len(key)==14).all():
            raise ValueError('identity')
    space=candidate.outside.neighbours(packed,raw,neutral,clear,minimum=.40)
    groups=candidate.outside.regions(space)
    active=space.valid&distant
    result={};strength={}
    for k,v in menus.items():
        result[k],strength[k]=history(space,groups,lead,v,distant)
        np.testing.assert_array_equal(result[k][~active],lead[~active])
    after=result['both'];stats=strength['both']
    old=menus['old'][:,0];new=menus['both'][:,0]
    permission=(old!=new)&(old==after[:,0])&active
    agree=new==menus['order'][:,0]
    force=permission&agree&(new[:,None]==after[:,:3]).any(1)
    def evidence(name):
        match=lead==name[:,None]
        return (match*stats.first).sum(1),(match*stats.active).any(1)
    left,l=evidence(old);right,r=evidence(new)
    overtakes=force&(right>=left)&r&(stats.support>=16)
    for k,ok in [('consistent',overtakes),('alone',force),('prior_first',permission&(new[:,None]==after).any(1))]:
        result[k]=scoring.displace(after,np.where(ok,new,after[:,0]))
    # Compare only identities present in both calls. Omission is not a weak vote.
    def rank(x):
        m=after[:,:,None]==x[:,None,:]
        return m.any(2),m.argmax(2)+1
    l,p=rank(menus['old']);r,q=rank(menus['both'])
    move=np.where(l&r&active[:,None],.5*np.log(p/q),0.)
    u=move-np.log(np.arange(1,11))
    rerank=np.take_along_axis(after,np.argsort(-u,axis=1,kind='stable'),axis=1)
    result['relative_head']=rerank
    result['relative_tail']=scoring.displace(rerank,after[:,0])
    for k,v in result.items():
        np.testing.assert_array_equal(np.sort(v,1),np.sort(lead,1))
        np.testing.assert_array_equal(v[~active],lead[~active])
    return result
