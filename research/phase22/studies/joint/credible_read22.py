"""Paired receptor mapping and response contrasts for the exchange rules.

Read complete omitted-role predictions before loading the development labels.
For each rule compare the fully crossed and fixed-contact contrasts separately.
Keep experimental measures apart from all production benchmarks.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys, os, json
import numpy as np
from comparison22 import layout, c, TREES, JOINT, observations, write
from io22 import sha, log, note, provenance, THREADS

def challenges(names):
    for a,b,tag in [('annotated','permuted','protein'),('aligned','shuffled','panel')]:
        yield (tag,'independent','standalone',a,b)
        prefix='main__'+a
        for key in names:
            if key!=prefix and not key.startswith(prefix+'__'):continue
            ext=key[len(prefix):]
            policy=ext[2:] or 'as_fit'
            yield tag,'joint',policy,key,'move__'+b+ext
            yield tag,'fixed',policy,key,'main__'+b+ext
            if ext:yield tag,'gain',policy,key,prefix
    ref='negative__treated'
    for key in names:
        if key.startswith(ref+'__'):
            policy=key[len(ref)+2:]
            yield 'response','gain',policy,key,ref
            if key.replace('treated','origin') in names:
                yield 'response','fixed',policy,key,key.replace('treated','origin')
    yield 'response','independent','standalone','treated','origin'
    yield 'response','fixed','as_fit',ref,'negative__origin'
    yield 'response','joint','as_fit',ref,'main__origin'
    yield 'response','transfer','as_fit',ref,'treated'

def run(source,name):
    out=c.BASE/name
    out.mkdir(exist_ok=True,parents=True)
    layouts={m:layout(source,m)for m in c.LAYOUTS}
    q,axis,methods,keys=layouts['official']
    proof=note(out/'issued.json',dict(**provenance(__file__),sealed={k:d[-1]for k,d in layouts.items()},
        source=source,labels=False,contacts=JOINT,molecular=TREES))
    obs,s,early,ref=observations(q,axis)
    np.testing.assert_array_equal(methods['origin'],ref)
    from carrier_eval20 import interval
    p=s.population(obs,np.arange(len(q)),axis)
    pos=p.n>0; both=pos&(p.w>0)
    assert (len(q),pos.sum(),both.sum())==(18323,14631,6119)
    effect=[];folds=[];derived=[]
    for mode,(queries,targets,ranks,pins) in layouts.items():
        np.testing.assert_array_equal(q,queries)
        np.testing.assert_array_equal(axis,targets)
        pairs=list(challenges(ranks))
        required=sorted(set(k for pair in pairs for k in pair[-2:]))
        assert set(required)<=set(ranks)
        with ThreadPoolExecutor(max_workers=min(THREADS,16))as pool:
            scores=dict(zip(required,pool.map(lambda k:s.measures(p,ranks[k]),required)))
        def pairwise(spec):
            tag,trial,policy,key,control=spec
            a,b=scores[key],scores[control]
            ident=dict(layout=mode,context=tag,contrast=trial,policy=policy,method=key,reference=control)
            all_effects=[];each_fold=[];changes=[]
            for metric in ['ap','a1','w1','a10','w10','pref','recall']:
                ix=pos if metric in ('ap','recall') else both if metric=='pref' else np.ones(len(q),bool)
                v=a[metric].astype(float)-b[metric]
                data=v[ix];gid=p.g[ix]
                zz=dict(**ident,metric=metric)
                all_effects.append(dict(**zz,n=int(ix.sum()),net=float(data.sum()),a=float(a[metric][ix].mean()),
                    b=float(b[metric][ix].mean()),better=int((data>1.e-10).sum()),lower=int((data< -1.e-10).sum()),
                    **interval(data,gid)))
                if metric in ('ap','a10','w10','pref'):
                    for k in range(4):
                        z=ix&(p.fold==k)
                        each_fold.append(dict(**zz,fold=k,n=int(z.sum()),net=float(v[z].sum()),mean=float(v[z].mean())))
                if tag in ('protein','panel') and trial in ('joint','fixed'):
                    assigned,moved=('annotated','permuted')if tag=='protein'else ('aligned','shuffled')
                    base=scores[assigned][metric].astype(float)-scores[moved][metric]
                    changes.append(dict(**zz,n=int(ix.sum()),**interval((v-base)[ix],gid)))
            return all_effects,each_fold,changes
        with ThreadPoolExecutor(max_workers=min(THREADS,16))as pool:
            for a,b,d in pool.map(pairwise,pairs):
                effect.extend(a);folds.extend(b);derived.extend(d)
        if mode=='official':
            for tag in ['protein','panel','response']:
                r=[x for x in effect if x['metric']=='ap'and x['context']==tag and x['contrast'] in
                           (('gain',) if tag=='response' else ('joint',))]
                for x in sorted(r,key=lambda x:-x['mean'])[:3]:
                    log('TOP',tag,x['policy'],x['mean'],x['low'],x['high'],x['a'],x['b'])
                if tag=='protein':assert round(next(x['mean'] for x in r if x['policy']=='as_fit'),6)==-.000452
    tables={k:write(out,k,v)for k,v in dict(effects=effect,folds=folds,interaction=derived).items()}
    log('VERIFIED',note(out/'summary.json',dict(**provenance(__file__),issued=proof,tables=tables,source=source)))
if __name__=='__main__':run(*sys.argv[1:])
