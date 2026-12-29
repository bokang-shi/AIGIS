"""Aggregate signed predictions. All six screens were previously reviewed."""
import json,sys,os
import numpy as np
from six19 import load,sha,save,source_controls,totals
from concurrent.futures import ThreadPoolExecutor
from review19 import contrast,view,table,KEYS
from contrast22 import BASE,PANEL,SEEDS,VOTES,stamp,GEO
from transport22 import axes
def collect(d,folder):
    all_scores={}
    checks=[];inputs={}
    root=BASE/folder
    for policy,kinds,transfer in PANEL:
        arrays={u:np.full((len(SEEDS),2,len(d.doc)),np.nan,'f')for u in VOTES}
        for arm in range(1,7):
            p=root/f'{policy}.{arm}.npz';j=p.with_suffix('.json')
            c=json.loads(j.read_bytes())
            assert sha(p)==c['predictions'] and c['source']==stamp()and c['policy']==policy
            assert len(c['models'])==len(SEEDS)*len(VOTES)
            inputs[p.name]=sha(p);inputs[j.name]=sha(j)
            for id_,r in c['geometry'].items():
                if id_ in inputs:assert inputs[id_]==r
                inputs[id_]=r
            with np.load(p,allow_pickle=False)as w:
                ix=w['index'];np.testing.assert_array_equal(ix,np.flatnonzero(d.doc==arm))
                for vote in VOTES:arrays[vote][:,:,ix]=w[vote]
            checks.append(dict(policy=policy,arm=arm,trained=len(c['models']),features=c['features'],
                               trees=sum(v[1]for v in c['models'].values()),seconds=c['seconds'],
                               contrasts=c['training']['change'][2],fit=c['training']['change'][1],test=len(ix)))
        assert all(np.isfinite(a).all() for a in arrays.values())
        # Fixed half and final average before looking at arm-level outcomes.
        by_seed={k:(.35*a[:,0]+.65*a[:,1])for k,a in arrays.items()}
        by_seed['mix']=.28*by_seed['choice']+.42*by_seed['change']+.3*by_seed['switch']
        all_scores[policy]=by_seed
    return all_scores,inputs,checks

def evaluate(folder,out,tag):
    root=BASE/out;root.mkdir(parents=True,exist_ok=True)
    d=load();s=source_controls(d)
    z,q,l,r=axes(d)
    forecasts,source,counts=collect(d,folder)
    table(root/'sizes.tsv',counts)
    singular=[]
    for policy,a in forecasts.items():
        for k,b in a.items():
            name=policy+'_'+k
            s[name]=b.mean(0)
            for seed,margin in zip(SEEDS,b):
                singular.append(dict(policy=policy,objective=k,seed=seed,**dict(zip(KEYS,totals(d,margin)))))
        for key in ['choice','mix','change','switch']:
            prior=s['BCP_exposure']if key=='switch'else s['ordinary']
            # Fixed hedge toward the same historical score for every arm.
            s[policy+'_'+key+'_hedge']=.5*prior+.5*s[policy+'_'+key]
    table(root/'seeds.tsv',singular)
    links=[]
    for suffix in ['mix','choice','switch','change','mix_hedge']:
        for a,b in [('positions','shuffled'),('positions','topology'),('ensemble','positions'),
                    ('ensemble','topology'),('residual','topology'),('no_transfer','historical'),
                    ('aligned','shuffled_protein'),('aligned','no_transfer'),('pocket','no_transfer'),
                    ('pocket','historical'),('mixed','topology'),('moments','topology')]:
            links.append((a+'_'+suffix,b+'_'+suffix))
    primary=[a+'_mix_hedge'for a,_,_ in PANEL]
    for k in primary:
        for b in ['ordinary','BCP_exposure','PPB3','PPB4']:links.append((k,b))
    # Preserve development winners separately. Do not treat them as a prospective test.
    records=[dict(method=k,**dict(zip(KEYS,totals(d,v))))for k,v in s.items()]
    for field in KEYS:
        top=max([x for x in records if x['method'] not in source_controls(d)],key=lambda a:a[field])
        print('TOP',field,top,flush=True)
        for b in ['ordinary','BCP_exposure','PPB3','PPB4']:links.append((top['method'],b))
    table(root/'summary.tsv',records)
    def compare(pair):
        k,b=pair
        return [dict(method=k,**w)for w in contrast(d,s[k],s[b],b)]
    with ThreadPoolExecutor(max_workers=min(12,int(os.environ['THREADS']))) as pool:
        table(root/'paired.tsv',[v for rows in pool.map(compare,dict.fromkeys(links))for v in rows])
    table(root/'arms.tsv',[dict(arm=a,**r)for a in range(1,7) for r in view(d,s,d.doc==a)[0]])
    info=GEO/tag/'shape.json'
    assert sha(info)==source['shape']
    with np.load(info.with_suffix('.npz'),allow_pickle=False) as a:valid=a['eligible'][q]
    # Distinct chemical widths; no outcome-dependent selection of subgroups.
    groups={'has_geometry':valid,'absent_geometry':~valid,'kinase':d.kind_kinase,'gpcr':d.kind_gpcr,
            'other':~d.kind_gpcr&~d.kind_kinase,'endpoint0':d.ep==0,'endpoint1':d.ep==1,
            'uncertain':np.abs(d.margin_ordinary)<.5,'confident':np.abs(d.margin_ordinary)>=.5}
    panel={k:v for k,v in s.items() if k in primary or k in source_controls(d)}
    table(root/'groups.tsv',[dict(group=key,**r)for key,j in groups.items() for r in view(d,panel,j)[0]])
    save(root/'predictions.npz',**{k:v for k,v in s.items() if k not in source_controls(d)})
    results={k.name:sha(k)for k in root.iterdir()if k.is_file()and k.name!='signed.json'}
    (root/'signed.json').write_text(json.dumps(dict(code=sha(__file__),model=stamp(),inputs=source,
         results=results,scope='six previously reviewed screens, held screen and held chemical group'),sort_keys=True,indent=1))
if __name__=='__main__':evaluate(*sys.argv[1:])
