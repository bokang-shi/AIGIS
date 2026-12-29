"""Aggregate blocked assignment controls without fitting to any receiving outcome."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,sys
import numpy as np
import place22 as v
from place22 import BASE,MODELS,PLAN,THREADS,KEYS,DRAWS,GRAPHS,BLOCKS,sha,load,signed,note,log
from assessment22 import write,observations
from join_read22 import read
from slices22 import PEER
METRICS=('ap','a1','a10','w1','w10','pref','recall','reach')
def check(series,item):
    g,b,i=item;key=v.label(series,*item)
    root=BASE/key
    h=sha(root/'verified.json')
    m=signed(root/'verified.json',h);a=m['setup']
    assert not m['labels']and a['worker']==sha(v.__file__)and a['plan']==sha(PLAN)and a['method']==sha(v.f.__file__)
    assert a['bank']==v.BANK and a['contacts']==v.CONTACT
    assert (a['receptor'],a['block'],a['draw'])==(KEYS[g],b,i)
    assert a['forecast']==v.source(g)['receipt']
    stored=[]
    for k in range(4):
        role=m['folds'][str(k)];assert role['role']==k and not role['held_labels']
        file=MODELS/key/f'role{k}.txt'
        assert sha(file)==role['model']
        stored.append(role['model'])
    data=load(root/'orders.npz',m['orders'])
    perm=v.assignment(data['axis'],b,i)
    np.testing.assert_array_equal(perm,data['permutation'])
    assert len(data['q'])==v.N and len(data['axis'])==v.T
    assert np.isfinite(data['values']).all()and np.all(np.diff(data['values'],axis=1)<=0)
    assert data['order'].shape==(v.N,112)and (np.diff(np.sort(data['order'],axis=1),axis=1)>0).all()
    receipt=dict(receipt=h,models=stored,orders=m['orders'],assignment=a['permutation'],fixed=a['kept'],dense=m['dense'])
    return receipt,data['q'],data['axis'],data['fold'],data['axis'][data['order']],data['joint']
def run(unit,series):
    root=BASE/unit;root.mkdir(exist_ok=True,parents=True)
    assert not (root/'verified.json').exists()
    seq=[job for slot in range(17)for job in v.jobs(slot)]
    assert len(set(seq))==len(seq)==130
    archive={};records={}
    with ThreadPoolExecutor(max_workers=min(6,THREADS))as pool:
        for item,(trace,q,a,k,order,joint)in zip(seq,pool.map(lambda z:check(series,z),seq)):
            if archive:
                for x,y in zip([q,a,k],reference):np.testing.assert_array_equal(x,y)
            else:reference=q,a,k
            archive[item]=order,joint
            records[v.label(series,*item)]=trace
    record=signed(BASE/'bJReadB/verified.json',PEER)
    registry=signed(BASE/'bJReadB/issued.json',record['issued'])['receipts']
    x,q0,a0,k0,_=read('bJoinB',registry,'official')
    for u,w in zip([q0,a0,k0],reference):np.testing.assert_array_equal(u,w)
    np.testing.assert_array_equal(x['full__chem__full'],archive[7,'original',0][1])
    np.testing.assert_array_equal(x['full'],archive[7,'original',0][0][:,:10])
    for b in BLOCKS:
        for i in range(DRAWS):
            docs=[records[v.label(series,g,b,i)]for g in GRAPHS]
            assert docs[0]['assignment']==docs[1]['assignment']
    assert len(set(z['assignment']for z in records.values()))==2*DRAWS+1
    seal=note(root/'issued.json',dict(orders=records,prior=PEER,plan=sha(PLAN),grader=sha(__file__),labels=False))
    log('REGISTERED',seal)
    obs,method,_,_=observations(q,a)
    from carrier_eval20 import interval
    p=method.population(obs,np.arange(len(q)),a)
    np.testing.assert_array_equal(p.fold,k)
    pos=p.n>0;both=pos&(p.w>0)
    assert (pos.sum(),both.sum())==(14631,6119)
    masks={'ap':pos,'pref':both,'recall':pos}
    allmask=np.ones(len(q),bool)
    def measure(item):
        index,b,i=item
        g=KEYS[index]
        fix=records[v.label(series,*item)]['fixed']
        rows=[];raw={}
        for name,x in zip(('ind','joint'),archive[item]):
            m=method.measures(p,x[:,:10])
            if name=='ind':m['reach']=(p.y[np.arange(len(q))[:,None],x[:,:96]]>0).sum(1)
            for h in ['all',0,1,2,3]:
                sel=allmask if h=='all'else k==h
                r=dict(graph=g,block=b,draw=i,strategy=name,role=h,unchanged=fix,n=int(sel.sum()),positive=int((sel&pos).sum()))
                for metric in METRICS:
                    mask=masks.get(metric,allmask)
                    if metric not in m:r[metric]='NA';continue
                    val=m[metric][mask&sel]
                    r[metric]=float(val.mean())if metric in masks else int(val.sum())
                    if h=='all':raw[name,metric]=val.astype('d')
                rows.append(r)
        return rows,raw
    outcomes=[]
    raw={}
    with ThreadPoolExecutor(max_workers=min(6,THREADS))as pool:
        for item,(rows,u)in zip(seq,pool.map(measure,seq)):
            outcomes.extend(rows);raw[item]=u
    effects=[]
    for g in GRAPHS:
        for b in BLOCKS:
            for pair,aligned in raw[g,'original',0].items():
                name,metric=pair
                vals=np.stack([raw[g,b,i][pair]for i in range(DRAWS)])
                sign=-1 if metric in ('w1','w10')else 1
                center=vals.mean(0)
                d=sign*(aligned-center)
                scale=1. if metric in masks else len(aligned)
                estimates=vals.mean(1)*scale;primary=aligned.mean()*scale
                wins=int((sign*(estimates-primary)>=-1.e-11).sum())
                effects.append(dict(graph=KEYS[g],block=b,strategy=name,metric=metric,positive_favours='aligned',
                    n=len(d),aligned=float(primary),control=float(estimates.mean()),minimum=float(estimates.min()),
                    maximum=float(estimates.max()),sd=float(estimates.std(ddof=1)),as_good=wins,draws=DRAWS,
                    tail=(1+wins)/(1+DRAWS),net=float(d.sum()/len(d)*scale),**interval(d,p.g[masks.get(metric,allmask)])))
    tables={k:write(root,k,w)for k,w in dict(scores=outcomes,effects=effects).items()}
    final=note(root/'verified.json',dict(tables=tables,issued=seal,code=sha(__file__),plan=sha(PLAN),models=4*len(seq),
                        mixtures=2,assignments=2*DRAWS,job=os.environ['PBS_JOBID']))
    log('SEALED',final)
if __name__=='__main__':run(*sys.argv[1:])
