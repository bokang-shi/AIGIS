"""Seal actual placements against the registered support. Not imported by training."""
from pathlib import Path
from dataclasses import asdict
import sys
import numpy as np
import admit20 as c
import expert_orders20 as policy
U=c.STORE/'merit_A'
MERIT='a2ca50b115be2ae85f9f1192a1c6c6dcadf73931cb03bb77c5b412db37b5bb51'
BASE=c.STORE/'expert_A/trained'
RANK=BASE/'rank'
def issue(stamp):
    g=c.note(BASE/'ensemble.json',stamp);info=g['setup']
    assert not (g['outcomes_opened']or info['probe']or info['assessed_labels'])
    assert info['source']==c.code(info['source'])
    u=c.note(U/'registered.json',MERIT)
    p=c.read(c.pin(U/'registered.npz',u['scores']))
    c.eq(c.anchor()[c.SCORE_KEYS[0]][p['q']],p['incumbent'])
    eligible=p['eligible'];assert c.sig(eligible)==info['eligible']
    seen=np.zeros(len(p['q']),bool)
    orders={};proof={};modes=info['arms']
    for k,h in enumerate(g['folds']):
        loc=BASE/f'outer{k}'
        z=c.note(loc/'issue.json',h)
        assert z['setup']==info and z['k']==k and z['held'] and not z['samples']['held_labels']
        for key,value in z['models'].items():c.pin(loc/value['adapter'],value['model'])
        d=c.read(c.pin(loc/'issue.npz',z['issued']))
        assert {key:c.sig(v)for key,v in d.items()}==z['fields']
        ix=np.searchsorted(p['q'],d['q'])
        c.eq(p['q'][ix],d['q'])
        assert not seen[ix].any() and len(ix)==len(np.unique(ix))
        seen[ix]=True
        native=np.where(d['ids']>=0,eligible[d['ids']],-1)
        old=p['ids'][ix]
        c.eq(np.sort(old,axis=1),np.sort(native,axis=1))
        inv=np.full((len(ix),c.T+1),-1,'i2')
        row=np.arange(len(ix))[:,None]
        inv[row,old]=np.arange(72)
        address=inv[row,native]
        c.eq(old[row,address],native)
        utility=p['utility'][ix][row,address];entry=p['entry'][ix][row,address]
        def use(t):
            pred={key:d[key][t]for key in modes}
            basis=p['incumbent'][ix[t]]
            result=policy.apply(native[t],utility[t],entry[t],basis,pred)
            c.eq(result['registered'],policy.active(native[t],utility[t],entry[t],basis,pred['fused']))
            return result
        for i in range(0,len(ix),224):
            sl=slice(i,i+224)
            test=use(sl)
            if not orders:orders={key:np.full((len(p['q']),10),-1,'i2')for key in test}
            if not i:
                for idx in ([11,4,11,3,12],[1]):
                    single=use(idx)
                    for key,v in test.items():c.eq(single[key],v[idx])
            for key,v in test.items():orders[key][ix[sl]]=v
        evidence={key:dict(zip(info['experts'],d['gates_'+key].astype('f').mean(0).tolist()))for key in modes}
        proof[str(k)]=dict(role=c.sig(d['q']),reordered=(native!=old).sum(),gates=evidence,
             probe_rows=6,decisions=len(orders))
    assert seen.all()
    for key,z in orders.items():assert z.min()>=0 and (np.diff(np.sort(z,axis=1),axis=1)>0).all()
    digest=c.store(RANK/'orders.npz',dict(q=p['q'],**orders))
    sig=c.save(RANK/'orders.json',dict(scores=digest,ensemble=stamp,code=c.sha(__file__),
        labels_opened=False,registered=MERIT,by_role=proof,menus={k:asdict(v)for k,v in policy.plans().items()},
        signed={name:c.sig(value)for name,value in orders.items()}))
    c.log('SET ISSUED',sig,digest,len(orders))
def assess(stamp):
    from influence20 import assess as read
    contrasts=[('registered',a+'_test')for a in ('decoy','source','plain','ungated','point','list')]
    for suffix in ('_order','_entry','_wide'):
        for v in ('decoy','source'):contrasts.append(('fused'+suffix,v+suffix))
    for v in ('decoy','source','plain','ungated','point','list','gate','positive'):
        contrasts.append(('raw_fused','raw_'+v))
    read(RANK,stamp,contrasts)
if __name__=='__main__':
    assert not c.REMOTE
    {'issue':issue,'read':assess}[sys.argv[1]](sys.argv[2])
