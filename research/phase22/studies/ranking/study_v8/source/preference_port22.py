"""Private comparison of portable assay scoring with sealed study forecasts."""
from preference_read22 import input_check
from preference_scale22 import *
from portable.history_scope22 import History
def equality(a,b):
    eq(a,b)
    assert sig(a)==sig(b)
    return sig(a)
def build():
    tab=ledger();a=tab.cp.address;counts=tab.cp.table[:,1:3]
    live=counts.sum(1)>0
    p=DEST/'portable/context.npz'
    npz(p,address=a[live],counts=counts[live],size=np.asarray(P))
    c=read(p)
    model=History(c['address'],c['counts'],c['size'])
    t=input_check('blend1')
    d,original,_=inputs(['common']);eq(d.keys,t.d.keys)
    first,second,u,v=pair_index(d)
    graph=original['common'];reply=original['response_strict']
    contrast=model.contrast(u,v,np.column_stack([graph[first],graph[second]]),
                      np.column_stack([reply[first],reply[second]]))
    test_pair=equality(t.pair['repeated'],contrast)
    info=file(DEST/'panel_abs1.json')
    check(HERE/'preference_scale22.py',info['implementation'])
    packet=read(check(DEST/'panel_abs1.npz',info['outputs']))
    eq(packet['keys'],d.keys)
    assert sig(packet['terms'])==info['forecasts']
    old={k:a for k,a in zip(packet['rule'],packet['terms'].T)}
    proposal=packets(d.q)
    target=d.keys%P
    rng=np.random.default_rng(441488)
    permutation=rng.permutation(len(target))
    notes={}
    for mode,items in proposal.items():
        assert sig(items)==info['inputs'][mode]['parent']
        slates=items[d.keys//P]
        def issue(order):
            return model.score(target[order],slates[order],graph[order],reply[order])
        x=issue(np.arange(len(target)))
        y=issue(permutation)
        for k in x:
            equality(x[k][permutation],y[k])
            for segment in (slice(0,7),slice(1955,1985),slice(-171,None)):
                equality(x[k][segment],issue(segment)[k])
        z={}
        for name,source in [('primary','large__primary'),('extension','contest__extend')]:
            z[name]=equality(x[name],old[mode+'__'+source])
        z['tested']=int(x['tested'].sum());z['contested']=int(x['contested'].sum())
        notes[mode]=z
        print(mode,z)
    result=dict(port=sha(HERE/'portable/history_scope22.py'),test=sha(Path(__file__)),
        ledger=tab.digest,source=t.receipt,forecasts=sha(DEST/'panel_abs1.json'),
        pair=test_pair,request_hash=sig(d.keys),exact=True,permutation=True,chunking=True,
        pair_count=len(contrast),address_count=len(target),scores=notes,context=sha(p),table=int(live.sum()))
    report(p.with_suffix('.json'),result)
if __name__=='__main__':build()
