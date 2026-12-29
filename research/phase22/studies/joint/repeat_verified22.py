"""Evaluate repeated library composition with query-paired group uncertainty."""
from pathlib import Path
import numpy as np
import os,sys,json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from repeat22 import c,PLAN,TESTS,SEEDS,SCHEMES,load,sha,log,note,provenance
from assessment22 import observations,write
from io22 import THREADS
PRIMARY='protein__evidence'
METRICS=['ap','a1','w1','a10','w10','pref','recall']
def fetch(root,unit):
    slots=[]
    sizes=[]
    q=[];values=[]
    mode,seed=TESTS[unit]
    if not seed:root=c.BASE/'rep96ReplayA'
    for k in range(4):
        slot=unit*4+k+1
        p=root/f'{slot}.json'
        a=json.loads(p.read_bytes())
        assert (a['role'],a['seed'],a['mode'],a['slot'])==(k,seed,mode,slot)
        assert not a['labels'] and a['plan']==sha(PLAN)
        if not seed:
            control=json.loads(p.with_suffix('.control.json').read_bytes())
            assert control['source']==sha(p) and control['matches']==a['checks']>=36
            assert control['code']==sha(Path(__file__).with_name('replay22.py'))
            assert control['worker']==sha(Path(__file__).with_name('repeat22.py'))
            assert control['differences']['treated']==(10864,12478,12290,12110)[k]
        data=load(p.with_suffix('.npz'),a['packet'])
        axis=data.pop('axis')
        x=data.pop('q')
        if k==0:eligible=axis
        np.testing.assert_array_equal(eligible,axis)
        q.append(x)
        sides=data.pop('bucket')
        unique=np.unique(sides)
        assert len(unique)==a['libraries']
        sizes.append(dict(unit=unit,mode=mode,seed=seed,role=k,n=len(x),owners=a['owner_count'],libraries=a['libraries'],
             smallest=a['sizes'][0],largest=a['sizes'][1],matched=a['checks'],edges=a['edges'],packet=a['packet']))
        # The earlier study and the new layout study used the same label
        # for different optional controls. Keep only the latter here.
        found=0
        for key in list(data):
            if key.endswith('__residual'):
                new=key.removesuffix('residual')+'prior_adjusted'
                old=data.pop(key)
                if seed:
                    assert new not in data
                    data[new]=old
                else:
                    assert new in data
                    assert np.sum(old!=data[new])==control['differences'][key.split('__')[1]]
                found+=1
        assert found==3
        values.append(data);slots.append(sha(p))
    index=np.concatenate(q)
    idx=np.argsort(index)
    np.testing.assert_array_equal(index[idx],np.delete(np.arange(18324),15874))
    assert all(set(d)==set(values[0])for d in values)
    orders={key:np.concatenate([d[key]for d in values])[idx] for key in values[0]}
    return index[idx],eligible,orders,slots,sizes
def contrasts():
    for x,y,cat in [('annotated','permuted','protein'),('aligned','shuffled','panel')]:
        yield cat+'__independent',x,y
        for policy in ('as_fit','evidence','geometric'):
            ext=''if policy=='as_fit'else '__'+policy
            yield cat+'__'+policy,'main__'+x+ext,'move__'+y+ext
            yield cat+'_fixed__'+policy,'main__'+x+ext,'main__'+y+ext
    for p in ('','__geometric','__evidence'):
        yield 'annotation'+(p or '__as_fit'),'main__annotated'+p,'main__direct'+p
        yield 'history'+(p or '__as_fit'),'main__aligned'+p,'main__assay'+p
    for key in ('treated','signal'):
        for policy in ('as_fit','geometric','evidence','specific','select','prior_adjusted'):
            a='negative__'+key+(''if policy=='as_fit'else '__'+policy)
            yield key+'__'+policy,a,'main__origin'
            if policy!='as_fit':yield key+'_shift__'+policy,a,'negative__'+key
    yield 'transfer__original','main__origin','origin'
    yield 'transfer__response','negative__signal__geometric','signal'
    yield 'transfer__specific','negative__treated__specific','treated'
    yield 'transfer__evidence','main__annotated__evidence','annotated'
def run(series,name,count=25):
    count=int(count)
    assert count in (5,13,17,21,25)
    root=c.BASE/series
    out=c.BASE/name;out.mkdir(exist_ok=True,parents=True)
    assert not (out/'verified.json').exists()
    records=[];layouts=[];details=[]
    with ThreadPoolExecutor(max_workers=min(7,THREADS))as pool:
        for item in pool.map(lambda x:fetch(root,x),range(count)):
            records.append(item[:3]);layouts.extend(item[-1]);details.extend(item[-2])
    assert len(details)==4*count
    receipt=note(out/'issued.json',dict(inputs=details,plan=sha(PLAN),source=series,control='rep96ReplayA',labels=False,**provenance(__file__)))
    q,axis,ref=records[0]
    obs,scorer,early,prior=observations(q,axis)
    from carrier_eval20 import interval
    np.testing.assert_array_equal(prior,ref['origin'])
    p=scorer.population(obs,np.arange(len(q)),axis)
    ok=p.n>0;mixed=ok&(p.w>0)
    assert ok.sum()==14631 and mixed.sum()==6119
    full=np.ones(len(q),bool)
    pairs=list(contrasts())
    ledger=[];individual=[];pooled=[];folds=[]
    accum={};counts=defaultdict(int)
    def total(k,scores):
        return np.stack([scores[k][m] for m in METRICS]).astype('d')
    def ends(metric):
        return ok if metric in ('ap','recall')else mixed if metric=='pref'else full
    for unit,(index,targets,orders) in enumerate(records):
        np.testing.assert_array_equal(q,index);np.testing.assert_array_equal(axis,targets)
        scheme,seed=TESTS[unit]
        for key in orders:
            if '__' not in key:np.testing.assert_array_equal(orders[key],ref[key])
        with ThreadPoolExecutor(max_workers=min(THREADS,16))as pool:
            scores=dict(zip(orders,pool.map(lambda k:scorer.measures(p,orders[k]),orders)))
        core=dict(unit=unit,mode=scheme,seed=seed)
        for key,x in scores.items():
            ledger.append(dict(**core,method=key,**scorer.summary(p,x,full)))
        scopes=[scheme]
        if scheme.endswith('96'):scopes.append('all96')
        if not seed:scopes=[]
        for tag in scopes:counts[tag]+=1
        delta={key:total(a,scores)-total(b,scores)for key,a,b in pairs}
        for cat in ('protein','panel'):
            delta[cat+'__interaction']=delta[cat+'__evidence']-delta[cat+'__as_fit']
            delta[cat+'__gain_over_independent']=delta[cat+'__evidence']-delta[cat+'__independent']
        for key,u in delta.items():
            for scope in scopes:
                if (scope,key)not in accum:accum[scope,key]=np.zeros_like(u)
                accum[scope,key]+=u
            for j,metric in enumerate(METRICS):
                mask=ends(metric);val=u[j,mask]
                individual.append(dict(**core,comparison=key,metric=metric,n=int(mask.sum()),mean=float(val.mean()),net=float(val.sum())))
        if not seed:
            assert abs(delta[PRIMARY][0,ok].mean()-.003834)<1.e-6
        log('LAYOUT',unit,scheme,seed,delta[PRIMARY][0,ok].mean())
    for (scope,key),value in accum.items():
        value/=counts[scope]
        for j,metric in enumerate(METRICS):
            ix=ends(metric)
            data=value[j]
            comp=dict(scope=scope,comparison=key,metric=metric,layouts=counts[scope])
            samples=[r['mean']for r in individual if r['seed'] and (r['mode']==scope or
                    scope=='all96'and r['mode'].endswith('96'))and r['comparison']==key and r['metric']==metric]
            assert len(samples)==counts[scope]
            rough=interval(data[ix],p.g[ix])
            assert abs(rough['mean']-np.mean(samples))<1.e-10
            row=dict(**comp,n=int(ix.sum()),net=float(data[ix].sum()),minimum_layout=min(samples),
                maximum_layout=max(samples),positive_layouts=sum(x>0 for x in samples),**rough)
            pooled.append(row)
            if key==PRIMARY and metric=='ap':log('PRIMARY',row)
            if metric in ('ap','a10','w10','pref'):
                for k in range(4):
                    mask=ix&(p.fold==k)
                    folds.append(dict(**comp,fold=k,n=int(mask.sum()),mean=float(data[mask].mean()),net=float(data[mask].sum())))
    if count>=13:assert counts['all96']==12
    files={k:write(out,k,r)for k,r in dict(paired=pooled,roles=folds,layout=layouts,individual=individual,metrics=ledger).items()}
    log('SIGNED',note(out/'verified.json',dict(**provenance(__file__),plan=sha(PLAN),issued=receipt,primary=PRIMARY,repeats=dict(counts),tables=files)))
if __name__=='__main__':run(*sys.argv[1:])
