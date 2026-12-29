"""Paired selectivity across all measured later interactions, including unretrieved.

Forecasts are read only after checkpoint replay and address sealing. Every
mixed molecule has unit weight regardless of its panel size. Half credit
applies to tied signs. Molecule and target grouped summaries are distinct.
"""
import argparse
from extended_response22 import released
from extended_window22 import *
from molecular_attribution22 import Audit,paired,conditions
from scipy.special import expit
def scored(names,d):
    tables={};receipts={}
    for name in names:
        p=TESTS/(name+'.json');m=file(p)
        check(HERE/'extended_replay22.py',m['source']);assert m['input']==d.doc
        x=read(check(p.with_suffix('.npz'),m['files']))['values'];assert sig(x)==m['rows']
        assert x.shape==(len(d.keys),8)and np.isfinite(x).all()
        tables[name]=x[:,2].astype('f8')
        tables[name+'_direct']=x[:,1].astype('f8')
        tables[name+'_exposure']=x[:,0].astype('f8')
        tables[name+'_px']=x[:,6].astype('f8')
        tables[name+'_joint']=x[:,2].astype('f8')+.5*x[:,6].astype('f8')
        if name!='core':tables[name+'_wide']=x[:,5].astype('f8')
        receipts[name]=sha(p)
    block=released()
    receipts['pair']=block.receipt
    ix=np.searchsorted(block.keys,d.keys)
    eq(block.keys[ix],d.keys)
    trained={}
    for k,values in block.values.items():
        raw=values[ix].astype('f8')
        tables['pair_'+k]=raw[:,0]
        tables['pair_'+k+'_px']=raw[:,1]
        trained[k]=raw[:,0]
    tables['pair_mean']=sum(trained.values())/len(trained)
    # Equal-weight logit combinations, applied unchanged to every assay.
    tables['average']=.5*(tables[names[0]]+tables['pair_mean'])
    tables['dual']=.5*(tables[names[0]]+tables['pair_strict'])
    if 'chemical'in tables:tables['average_chemical']=.5*(tables['chemical']+tables['pair_mean'])
    return tables,receipts
def comparisons(h,d,v):
    ok=np.isin(d.keys,h.acc[0]);bad=np.isin(d.keys,h.acc[1]);assert np.all(ok^bad)
    assert ok.sum()==18125 and bad.sum()==13099
    q=d.keys//P;t=d.keys%P
    # Every pair of opposed measurements on the same molecule.
    up=np.flatnonzero(ok);down=np.flatnonzero(bad)
    start=np.searchsorted(q[down],q[up])
    size=np.searchsorted(q[down],q[up],side='right')-start
    first=np.repeat(up,size)
    second=down[np.arange(len(first))+np.repeat(start-size.cumsum()+size,size)]
    eq(q[first],q[second]);assert len(first)==10753
    assert len(np.unique(q[first]))==6119
    pair=NS(query=q[first],active=t[first],negative=t[second],row=d.row[first],left=first,right=second)
    masks=conditions(h,d.q,pair)
    source=read(check(ARCHIVE/'orders.npz',INDEP),'q','related__late','incoming','earlier__raw_utility','earlier__raw_rank','earlier__raw_sign')
    eq(source.pop('q'),d.q)
    offered=np.column_stack(list(source.values()))
    present=(offered[d.row]==t[:,None]).any(1)
    inside=present[first]&present[second]
    assert inside.sum()==6853 and len(np.unique(q[first[inside]]))==4719
    kit=h.acc[0];affected=h.groups[kit[(kit%P==563)&(kit<N*P)]//P]
    masks.update(probe=inside,outside=~inside,missing_positive=~present[first],
        missing_weak=~present[second],both_outside=~(present[first]|present[second]),
        no_kit=~np.isin(h.groups[pair.query],affected),distant_no_kit=masks['novel']&~np.isin(h.groups[pair.query],affected),
        familiar=h.sim[pair.query]>=.7,moderate=(h.sim[pair.query]>=.4)&(h.sim[pair.query]<.6),
        sparse_positive=np.isin(h.support[pair.active],['1-5','6-25']),
        sparse_weak=np.isin(h.support[pair.negative],['1-5','6-25']),
        common_negative=h.support[pair.negative]=='501+',common_positive=h.support[pair.active]=='501+',
        active_omitted=~present[first]&present[second],negative_omitted=present[first]&~present[second],
        distant_probe=inside&masks['novel'],distant_outside=~inside&masks['novel'])
    for k in range(4):masks['role_'+str(k)]=h.fold[pair.query]==k
    return pair,masks,ok,present
def paired_within(h,pair,masks,v):
    result={};reference=next(iter(v))
    for name,keep in masks.items():
        if not keep.any():continue
        left,right=pair.left[keep],pair.right[keep]
        rows=pair.query[keep]
        who,back,n=np.unique(rows,return_counts=True,return_inverse=True)
        groups=h.groups[who]
        def value(x):
            c=(x[left]>x[right]).astype('f8')+.5*(x[left]==x[right])
            return np.bincount(back,weights=c)/n
        ys={k:value(x)for k,x in v.items()}
        rows={}
        for k,score in ys.items():
            delta=ys[reference]-score
            rows[k]=dict(mean=score.mean(),changes=[int((delta>0).sum()),int((delta<0).sum())],
                         **paired(delta,groups))
        result[name]=dict(n=len(who),pairs=len(left),groups=len(np.unique(groups)),
               first=len(np.unique(pair.active[keep])),second=len(np.unique(pair.negative[keep])),results=rows)
    return result
def auc(y,x):
    # Two-sample probability, equal half credit, positive class measured active.
    a=x[y];b=np.sort(x[~y])
    assert len(a)and len(b)
    return .5*(np.searchsorted(b,a,'left')+np.searchsorted(b,a,'right')).mean()/len(b)
def discrimination(h,d,v,ok,present):
    q=d.keys//P;t=d.keys%P
    mixed=h.mix[q]
    out={}
    for k,keep in dict(all=np.ones(len(q),bool),novel=h.sim[q]<.4,close=h.sim[q]>=.6,mixed=mixed,
                       nominated=present,missing=~present,broad=~np.isin(h.groups[q],[2,7,27])).items():
        y=ok[keep];actual=t[keep]
        targets=[actual==u for u in np.intersect1d(actual[y],actual[~y])]
        scores={}
        for key,x in v.items():
            u=x[keep]
            scores[key]=dict(population=auc(y,u),
                target_mean=np.mean([auc(y[view],u[view])for view in targets]))
        out[k]=dict(active=int(y.sum()),weak=int((~y).sum()),targets=len(targets),results=scores)
    return out
def run(names,tag):
    q=questions();v,receipts=scored(names,q)
    h=Audit()
    pairs,masks,ok,present=comparisons(h,q,v)
    main=paired_within(h,pairs,masks,v)
    overall=discrimination(h,q,v,ok,present)
    methods=[*names,'pair_strict','pair_mean','average','dual']
    for key in ('all','novel','no_kit','distant_no_kit','probe','outside','distant_outside'):
        y=main[key]
        print(key,y['n'],y['pairs'],y['groups'],*[m+'='+f"{y['results'][m]['mean']:.5f}"for m in methods])
        print('contrast',*[m+':'+','.join(f"{a:.5f}"for a in (y['results'][m][k]for k in ('lo','hi','minusthree')))
              for m in methods[1:4]])
    print('global ROC',*[m+'='+f"{overall['all']['results'][m]['population']:.5f}"for m in methods])
    report(TESTS/'assessment'/(tag+'.json'),dict(program=sha(Path(__file__)),input=q.doc,bank=BANK,probe=INDEP,
        ref=names[0],sources=receipts,main=main,discrimination=overall))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('models',nargs='+')
    a=p.parse_args();run(a.models,a.tag)
