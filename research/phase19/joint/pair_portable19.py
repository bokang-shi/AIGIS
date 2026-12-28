"""Optional leader selection after a supplied-library prediction on the original axis."""
import numpy as np
from library_policies19 import logits,choose
from pair_consensus19 import evidence,select
from pair_credible19 import guard

def markers(fields,order,name):
    loc=(fields['candidates'][:,None,:]==order[:,:2,None])
    if not np.all(loc.sum(2)==1):raise ValueError('prior leaders absent')
    pos=loc.argmax(2)
    def gap(v):
        pair=np.take_along_axis(v,pos,axis=1)
        return pair[:,0]-pair[:,1]
    return gap(logits(fields)[name][1]),gap(fields['measured'])

def head(fields,order,name,aliases,enabled):
    order_margin,measured=markers(fields,order,name)
    risk=.5*(order_margin+measured)
    linked=enabled&fields['eligible']
    v=evidence(order,aliases,availability=linked)
    direct=evidence(order,aliases,support=fields['primary'],availability=linked)
    return dict(standard=order,wilson=select(order,v),probit=guard(v,order,risk),
        slow=guard(v,order,risk,'slow'),signed_veto=guard(v,order,measured,'veto'),
        independent=guard(direct,order,risk),unit=guard(v,order,risk,'unit'))

def supplied(forest,strings,packet,policies=('trade','paired'),identity=None):
    """Consume a real upstream observation call, keeping all protected aliases fixed."""
    from library_graph19 import keys,canonical,search
    from library_profile19 import build,KEYS
    from signed_service19 import ids
    import hashlib
    n=len(packet.fp)
    if n==0 or packet.fp.shape!=(n,5,256)or packet.fp.dtype!=np.uint8:raise ValueError('five packed views')
    if packet.blocked.shape!=(n,)or packet.blocked.dtype!=bool:raise ValueError('training veto')
    if packet.primary.shape!=(n,10)or packet.primary.min()<0 or packet.native.shape!=(n,72):raise ValueError('starting decisions')
    ids(packet.primary,forest.app.ok);ids(packet.native,forest.app.ok)
    for key in KEYS:
        if packet.raw[key].shape!=packet.native.shape or not np.isfinite(packet.raw[key]).all():
            raise ValueError(key)
    a,b=keys(strings,packet.fp)if identity is None else identity
    digest=np.asarray([hashlib.sha256(x).hexdigest().encode()for x in packet.fp],'S64')
    order=np.lexsort((b,a,digest));inv=np.argsort(order)
    fp=packet.fp[order]
    group,eligible,_=canonical(a[order],b[order],fp,~packet.blocked[order])
    community=search(fp,a[order],b[order],~packet.blocked[order])
    effective=forest.forecast(build(forest.app,community,packet.primary[order],packet.native[order],
                                   {k:packet.raw[k][order]for k in KEYS}))
    initial=choose(effective,forest.app.ok,policies)
    result={}
    for name,prior in initial.items():
        for rule,y in head(effective,prior,name,group,eligible).items():
            ids(y,forest.app.ok)
            np.testing.assert_array_equal(y[~eligible],packet.primary[order][~eligible])
            np.testing.assert_array_equal(np.sort(y,axis=1),np.sort(prior,axis=1))
            result[name+'__'+rule]=y[inv]
    return result
