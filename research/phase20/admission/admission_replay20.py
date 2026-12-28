"""Fixed engineering test of the native-packet adapter. No outcome reader."""
from types import SimpleNamespace as NS
import numpy as np
import torch,os
import admit20 as c
import admission20 as api
import fresh_policy20 as release
PIN='1bd21a6c39d4667cf7a497432b9aab97c9f98a293bedb4cd4e4e63d5be3d8891'
CHECKS=(('initial','initial'),('reporting','initial_fused'),('consensus','agreement'),('combined','agreement_fused'))
def suite():
    home=c.STORE/'fresh_comparison_A'
    old=c.note(home/'orders.json',PIN)
    if old['labels']:raise ValueError('labeled file')
    reference=c.read(c.pin(home/'orders.npz',old['orders']))
    assert old['fields']=={n:c.sig(x)for n,x in reference.items()}
    features,bases=release.fresh()
    c.eq(features['q'],reference['q'])
    assert len(reference['q'])==4581
    session=api.Session(threads=c.THREADS)
    reports=[]
    for provider,data in bases.items():
        def baseline(name):return reference[provider+'__'+name]
        def draws(name):
            moved=np.flatnonzero(np.any(baseline(name)!=baseline('initial'),axis=1))
            return moved[np.linspace(0,len(moved)-1,12,dtype=int)] if len(moved) else []
        loc=np.unique(np.r_[np.linspace(0,len(features['q'])-1,19,dtype=int),draws('initial_fused'),draws('agreement'),draws('agreement_fused')]).astype(int)
        def replay(indices,role,batch,veto=None):
            packet=NS(fp=data['fp'][indices],blocked=data['blocked'][indices].copy(),
                    native=data['native'][indices],x=features['x'][indices],names=features['names'],
                    components={'registered':(data['registered__entry'][indices],data['registered__utility'][indices])})
            if veto is not None:packet.blocked[veto]=True
            base=data['order__registered_dominance'][indices]
            orders=dict(registered_dominance=base.copy())
            a=session.predict(packet,orders,role=role,batch=batch)
            c.eq(orders['registered_dominance'],base)
            c.eq(a.initial,base)
            return a
        result=replay(loc,0,19)
        c.eq(result.use,reference['selected'][loc])
        for name,legacy in CHECKS:c.eq(getattr(result,name),baseline(legacy)[loc])
        for role in (0,'mean'):
            trial=replay(loc,role,17)
            rows=np.r_[np.arange(len(loc))[::-1],1,0,1]
            other=replay(loc[rows],role,5)
            one=replay(loc[:1],role,1)
            alert=replay(loc[:5],role,3,[0,2,3]);closed=replay(loc[:3],role,2,[0,1,2])
            assert not alert.use[[0,2,3]].any() and not closed.use.any()
            c.eq(alert.use[[1,4]],trial.use[[1,4]])
            stamps={};changed={}
            for name,_ in CHECKS:
                source=getattr(trial,name)
                c.eq(source[rows],getattr(other,name));c.eq(source[:1],getattr(one,name))
                c.eq(getattr(alert,name)[[0,2,3]],trial.initial[[0,2,3]])
                c.eq(getattr(alert,name)[[1,4]],source[[1,4]])
                c.eq(getattr(closed,name),closed.initial)
                stamps[name]=c.sig(source)
                changed[name]=int(np.sum(np.any(source!=trial.initial,axis=1)))
            reports.append(dict(provider=provider,role=role,checked=len(loc),repeated=len(rows),aliases=3,
                       all_veto=3,addresses=c.sig(loc),selected=int(trial.use.sum()),changes=changed,hashes=stamps))
            c.log('PACKET VERIFIED',provider,role,len(loc),changed)
    body=c.code(['admission20.py','admission_replay20.py','fresh_policy20.py','combine_live20.py'])
    token=c.save(c.STORE/'api_A'/os.environ['PBS_JOBID']/'receipt.json',dict(source=body,
         chemistry=api.CHEMISTRY,ranking=api.REPORTS,reference=PIN,panels=reports,labels=False))
    c.log('ADMISSION VERIFIED',token)
if __name__=='__main__':
    torch.set_num_threads(c.THREADS);torch.set_num_interop_threads(1)
    with c.threadpool_limits(limits=1,user_api='blas'):suite()
