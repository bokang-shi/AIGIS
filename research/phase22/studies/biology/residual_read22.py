"""Score frozen v12 permutations only. Report the full historical denominator."""
import os,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import residual_issue22 as s
from residual22 import (BASE,MODELS,THREADS,ORDERS,PLAN,TASK,SEEDS,TAKE,
                        sha,signed,note,log,load,save,seal,roster,LATER)
from assessment22 import observations,write
from signal_read22 import METRICS,ANCHORS

def run(unit,source):
    dest=BASE/unit;dest.mkdir(parents=True,exist_ok=True)
    assert not (dest/'verified.json').exists()
    z,old=roster()
    q=z['q'];axis=z['axis'];fold=z['fold'];n=len(q)
    cards={};sets={}
    for mode in ['ind','joint']:
        path=BASE/source/(mode+'.json')
        rec=signed(path,sha(path));cards[mode]=sha(path)
        assert rec['positions']==ORDERS and rec['code']==sha(s.__file__)and rec['mode']==mode
        assert rec['plan']==sha(PLAN) and not rec['labels']
        deck=load(path.with_suffix('.npz'),rec['issued'])
        np.testing.assert_array_equal(deck.pop('q'),q)
        assert len(deck)==rec['proposals']==485
        for name,v in deck.items():
            assert np.array_equal(np.sort(v,axis=1),np.broadcast_to(np.arange(10),(n,10)))
        sets[mode]=deck
    seal0=note(dest/'issued.json',dict(plan=sha(PLAN),inputs=cards,labels=False,v12=ORDERS))
    obs,v,_,_=observations(q,axis)
    from carrier_eval20 import interval
    p=v.population(obs,np.arange(n),axis)
    np.testing.assert_array_equal(p.fold,fold)
    more=load(Path(os.environ['BEN'])/'inputs/bank_later.npz',LATER,['groups','distant'])
    np.testing.assert_array_equal(p.g,more['groups'][q])
    distant=more['distant'][q].astype(bool)
    good=p.n>0;both=good&(p.w>0);every=np.ones(n,bool)
    assert (int(good.sum()),int(both.sum()))==(14631,6119)
    masks=dict(ap=good,pref=both,recall=good)
    denom=dict(ap=18164,recall=18164,pref=6481)
    tables={k:[]for k in ['scores','effects','roles','subsets','controls']}
    subsets={'multiple':p.n>1,'single':p.n==1,'mixed':both,'distant':distant,'weak_only':~good&(p.w>0)}
    for i,mode in enumerate(['ind','joint']):
        base=z['target'][:,i]
        def evaluate(order):
            meas=v.measures(p,order)
            y=p.y[np.arange(n)[:,None],order[:,:3]]
            meas['a3']=(y>0).sum(1)
            meas['w3']=(y<0).sum(1)
            return meas
        initial=evaluate(old[mode+'__original'])
        before=evaluate(base)
        def full(key,values):
            mask=masks.get(key,every)
            if key not in METRICS:return int(values[key].sum())
            delta=(values[key][mask].astype('d')-initial[key][mask]).sum()
            return float(ANCHORS[mode][METRICS.index(key)]+delta/denom.get(key,1.))
        assert abs(full('ap',before)-[.7795250941,.8245255680][i])<1.e-7
        def grade(item):
            name,idx=item
            view,policy=name.split('__')
            actual=np.take_along_axis(base,idx,1)
            z1=evaluate(actual)
            for key in ['a10','w10','recall']:np.testing.assert_array_equal(z1[key],before[key])
            tags=dict(mode=mode,view=view,policy=policy)
            row=dict(**tags,changed=int((actual!=base).any(1).sum()),leaders=int((actual[:,0]!=base[:,0]).sum()))
            effect=[];roles=[];strata=[]
            for key in (*METRICS,'a3','w3'):
                mask=masks.get(key,every)
                delta=z1[key].astype('d')-before[key]
                amount=delta[mask];adj=len(amount)/denom.get(key,1)
                row[key]=full(key,z1)
                if key in ['a10','w10','recall']:continue
                d=interval(amount,p.g[mask])
                effect.append(dict(**tags,metric=key,n=len(amount),change=amount.sum()/denom.get(key,1),
                       low=d['low']*adj,high=d['high']*adj,groups=d['groups'],up=int((amount>1.e-8).sum()),
                       down=int((amount< -1.e-8).sum()),unscaled_min=d['minimum_omission'],unscaled_max=d['maximum_omission']))
                if key in ('ap','pref','a3','w3'):
                    for k in range(4):
                        m=mask&(fold==k)
                        roles.append(dict(**tags,role=k,metric=key,n=m.sum(),net=delta[m].sum(),mean=delta[m].mean()))
                if policy in ('primary','pass24','preference_1_40','order_1_40','sign_1_40'):
                    for tag,t in subsets.items():
                        m=mask&t
                        if m.any():strata.append(dict(**tags,subset=tag,metric=key,n=m.sum(),net=delta[m].sum(),
                                                      **interval(delta[m],p.g[m])))
            return [row],effect,roles,strata
        data={'reference__v12':np.broadcast_to(np.arange(10),(n,10)),**sets[mode]}
        with ThreadPoolExecutor(max_workers=min(THREADS,9))as pool:
            for result in pool.map(grade,data.items()):
                for key,rows in zip(tables,result):tables[key].extend(rows)
        for name,idx in data.items():
            if not name.startswith('aligned__'):continue
            tag=name.split('__')[1]
            a=evaluate(np.take_along_axis(base,idx,1))
            for ref in ['direct','separate','displaced']:
                b=evaluate(np.take_along_axis(base,data[ref+'__'+tag],1))
                for k in ('ap','pref','a3','w3','a1','w1'):
                    mask=masks.get(k,every)
                    t=a[k][mask].astype('d')-b[k][mask]
                    tables['controls'].append(dict(mode=mode,policy=tag,reference=ref,metric=k,n=len(t),
                            change=t.sum()/denom.get(k,1),**interval(t,p.g[mask])))
        log('TOP',mode,max((x for x in tables['scores']if x['mode']==mode and x['view']!='displaced'),key=lambda a:a['ap']))
    hashes={k:write(dest,k,vals)for k,vals in tables.items()}
    marker=note(dest/'verified.json',dict(tables=hashes,code=sha(__file__),issued=seal0,plan=sha(PLAN),selection='development',
                 membership='fixed',earlier_unchanged=3533,a3_w3='eligible later counts only',uses_independent_holdouts=False))
    log('DONE',marker)
if __name__=='__main__':run(*sys.argv[1:])
