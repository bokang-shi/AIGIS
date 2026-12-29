"""Registered 2 x 2 x 2 readout of receptor alignment and library voting."""
from pathlib import Path
import os,sys,json,time,itertools
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from crossed22 import BASE,LAYOUTS,AXES,sha,load,log,note,provenance
from assessment22 import write,observations
from io22 import THREADS

def inputs(name,mode):
    records=[];proofs=[]
    for k in range(4):
        p=BASE/name/f'{k}_{mode}.json'
        r=json.loads(p.read_text())
        assert not r['labels'] and r['layout']==mode and r['k']==k and r['registration']==AXES
        assert not any(r['control_differences'].values())
        item=load(p.with_suffix('.npz'),r['packet'])
        proofs.append(sha(p));records.append(item)
    axis=records[0]['axis']
    assert all(set(a)==set(records[0]) and np.array_equal(axis,a['axis']) for a in records)
    d={key:np.concatenate([z[key] for z in records]) for key in records[0] if key!='axis'}
    ids=d.pop('q');ix=np.argsort(ids)
    assert np.array_equal(ids[ix],np.delete(np.arange(18324),[15874]))
    d.pop('bucket')
    return ids[ix],axis,{k:v[ix] for k,v in d.items()},proofs

def factorial(a,b):
    # State bits are receiver, graph and sender. These weights split the
    # difference symmetrically over all six orders of adding each input.
    def key(bits):
        i,j,k=bits
        return '__'.join(([b,a][i],['move','main'][j],[b,a][k]))
    def average(bits):
        weights={}
        for j,c in bits:weights[j]=weights.get(j,0)+c
        return weights
    full=key([1,1,1]);empty=key([0,0,0])
    out={'molecule':{a:1,b:-1},'complete':{full:1,empty:-1},
         'change':{full:1,empty:-1,a:-1,b:1},
         'fixed_graph':{full:1,key([0,1,0]):-1},
         'fixed_graph_change':{full:1,key([0,1,0]):-1,a:-1,b:1},
         'both_molecular_graph':{full:1,key([1,0,1]):-1},
         'moved_molecular_graph':{key([0,1,0]):1,empty:-1}}
    for h,name in enumerate(('receiver','graph','speaker')):
        terms=[]
        for seq in itertools.permutations([0,1,2]):
            i=seq.index(h)
            lo=key([int(j in seq[:i]) for j in range(3)])
            hi=key([int(j in seq[:i+1]) for j in range(3)])
            terms.extend([(lo,-1./6),(hi,1./6)])
        out['share_'+name]=average(terms)
        out['last_'+name]={full:1,key([int(i!=h) for i in range(3)]):-1}
    return out

def run(name,destination):
    items={m:inputs(name,m)for m in LAYOUTS}
    q,axis,orders,_=items['official']
    assert len(q)==18323
    dest=BASE/destination;dest.mkdir(parents=True,exist_ok=True)
    stamps={m:rec[-1] for m,rec in items.items()}
    # Load observations only once every forecast in all five layouts is sealed.
    obs,scorer,first,reference=observations(q,axis)
    from carrier_eval20 import interval
    np.testing.assert_array_equal(orders['retained'],reference)
    ledger=[];effects=[];groups=[];subsets=[];pairwise=[]
    for mode,(query,targets,methods,proof)in items.items():
        np.testing.assert_array_equal(axis,targets)
        u=np.searchsorted(q,query)
        np.testing.assert_array_equal(q[u],query)
        p=scorer.population(obs,u,axis);allrows=np.ones(len(u),bool)
        good=(p.n>0);mixed=good&(p.w>0)
        ref='retained__main__retained'
        def work(key):
            m=scorer.measures(p,methods[key])
            rec=dict(layout=mode,method=key,**scorer.summary(p,m,allrows))
            fold=[dict(layout=mode,method=key,fold=k,**scorer.summary(p,m,p.fold==k))for k in range(4)]
            trimmed=[]
            if mode=='official':
                for label,ix in [('one',p.n==1),('more',p.n>1),('mixed',mixed),('weak_only',(p.n==0)&(p.w>0)),
                                 ('small_study',np.bincount(p.g)[p.g]<15) if p.g.dtype.kind in 'iu' and p.g.min()>=0 and p.g.max()<1.e6 else ('no_weak',good&(p.w==0))]:
                    trimmed.append(dict(layout=mode,method=key,subset=label,**scorer.summary(p,m,ix)))
            return m,rec,fold,trimmed
        scores={}
        with ThreadPoolExecutor(max_workers=THREADS)as pool:
            for k,(m,rec,fold,trimmed)in zip(methods,pool.map(work,methods)):
                scores[k]=m;ledger.append(rec);groups.extend(fold);subsets.extend(trimmed)
        for tag,a,b in [('protein','annotated','permuted'),('panel','aligned','shuffled')]:
            mass={}
            for label,coeff in factorial(a,b).items():
                for metric in ['ap','a1','w1','a10','w10','pref']:
                    ix=good if metric=='ap'else mixed if metric=='pref'else allrows
                    values=sum(float(c)*scores[k][metric]for k,c in coeff.items())
                    delta=interval(values[ix],p.g[ix])
                    effects.append(dict(layout=mode,context=tag,effect=label,metric=metric,n=int(ix.sum()),
                                        net=float(values[ix].sum()),**delta))
                    if metric=='ap':mass[label]=delta['mean']
            assert abs(sum(mass['share_'+k]for k in ('receiver','graph','speaker'))-mass['complete'])<1.e-11
            if mode=='official':
                if tag=='protein':
                    assert round(mass['molecule'],6)==.004373 and round(mass['fixed_graph'],6)==-.000700
                log('PRIMARY',tag,{k:round(v,7)for k,v in mass.items()})
        for key,d in scores.items():
            if key==ref:continue
            delta=scorer.compare(p,methods[key],methods[ref],d,scores[ref])
            for metric,item in delta['paired'].items():
                pairwise.append(dict(layout=mode,method=key,reference=ref,metric=metric,
                    first=delta['changed_leader'],sets=delta['changed_sets'],affected=delta['affected_groups'],**item))
        best=max((r for r in ledger if r['layout']==mode),key=lambda r:r['map10'])
        log(mode,best['method'],best['map10'],best['active10'],best['weak10'])
    files={k:write(dest,k,v)for k,v in dict(metrics=ledger,folds=groups,effects=effects,
         subgroups=subsets,paired=pairwise).items()}
    log('SIGNED',note(dest/'summary.json',dict(**provenance(__file__),omissions=stamps,source=name,
            tables=files,shape=[len(orders),len(items)],biological_scope='designated relation mappings')))
if __name__=='__main__':run(*sys.argv[1:])
