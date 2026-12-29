"""Check held-screen coverage and the degree of protection from donor regret."""
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
import sys
import numpy as np
import regret22 as r
from regret22 import BASE,sha,signed,note,load,log,THREADS,DESC,FORECASTS,PRIMARY
from six19 import source_controls,totals
from review19 import view,contrast,table,KEYS
def run(source,unit):
    src=BASE/source;root=BASE/unit
    root.mkdir(parents=True,exist_ok=True);assert not (root/'verified.json').exists()
    h=sha(src/'issued.json');receipt=signed(src/'issued.json',h)
    cfg=receipt['setup']
    assert not receipt['held_used'] and cfg['source']==DESC and cfg['primary']==PRIMARY
    assert cfg['inputs']==FORECASTS and cfg['plan']==sha(r.PLAN)and cfg['worker']==sha(r.__file__)
    row=np.zeros(84842,'i4')
    summary=[];arms=[];fits=[];pred={}
    for k in range(1,7):
        path=src/f'arm{k}.json'
        meta=signed(path,receipt['arms'][str(k)])
        assert not meta['held_used']and meta['arm']==k and meta['setup']==cfg
        scores=load(path.with_suffix('.npz'),meta['packet'],['test','pred','names'])
        pick=scores['test'];names=scores['names'].tolist()
        assert np.unique(pick).size==meta['held']==len(pick) and not row[pick].any()
        assert np.isfinite(scores['pred']).all()and scores['pred'].shape==(len(names),len(pick))
        if not pred:pred={x:np.full(len(row),np.nan)for x in names}
        assert list(pred)==names
        for name,v in zip(names,scores['pred']):pred[name][pick]=v
        row[pick]=k
        for name,z in meta['fit'].items():
            fits.append(dict(arm=k,method=name,choices=meta['fit_choices'],contrasts=meta['fit_contrasts'],
                      held=len(pick),**z))
    assert (row>0).all()
    proof=note(root/'issued.json',dict(receipt=h,plan=sha(r.PLAN),code=sha(__file__),labels=False,
                                       parameters=receipt['arms'],historical=DESC))
    d=r.panel()
    np.testing.assert_array_equal(d.doc,row)
    methods=source_controls(d)
    prior='pre__logit__exposure'
    methods['six_exposure']=r.packet('lVoteA',[prior])[prior]
    np.testing.assert_allclose(totals(d,methods['six_exposure'])[2],.5810147421762536,atol=1.e-10,rtol=0.)
    allscores={**methods,**pred}
    splits={j:view(d,{'base':methods['ordinary']},d.doc==j)[1]for j in range(1,7)}
    def evaluate(u):
        v=allscores[u]
        total=totals(d,v)
        zz=[dict(method=u,arm=j,**dict(zip(KEYS,totals(part,v))))for j,part in splits.items()]
        np.testing.assert_allclose(total,[np.mean([p[m]for p in zz])for m in KEYS],rtol=0.,atol=1.e-7)
        sign=v[d.i]*d.label[d.i]
        base=methods['ordinary'][d.i]*d.label[d.i]
        row=dict(method=u,**dict(zip(KEYS,total)),positive=int(((sign>0)&(base<=0)).sum()),
                 negative=int(((sign<=0)&(base>0)).sum()),pooled=float((sign>0).mean()+.5*(sign==0).mean()))
        return row,zz
    pairs=[]
    for key in pred:
        for ref in ['ordinary','BCP_exposure','PPB3','PPB4','six_exposure']:
            pairs.append((key,ref))
        if '_robust_'in key:pairs.append((key,key.replace('_robust_','_pooled_')))
        if '_context_' in key and '0.08'in key:pairs.append((key,key.replace('_context_','_history_')))
    def effect(pair):
        k,ref=pair
        rec=[]
        for row in contrast(d,allscores[k],allscores[ref],ref):
            if not np.isfinite(row['pair_se']):row['pair_se']='NA'
            rec.append(dict(method=k,**row))
        return rec
    with ThreadPoolExecutor(max_workers=min(10,THREADS))as pool:
        for a,b in pool.map(evaluate,allscores):
            summary.append(a);arms.extend(b)
        comparisons=[q for group in pool.map(effect,pairs)for q in group]
    files={}
    for k,z in dict(arms=arms,summary=summary,paired=comparisons,optimisation=fits).items():
        f=root/(k+'.tsv');table(f,z);files[k]=sha(f)
    log('PRIMARY',next(x for x in summary if x['method']==PRIMARY))
    for k in KEYS:log('BEST',k,max((x for x in summary if x['method']in pred),key=lambda q:q[k]))
    stamp=note(root/'verified.json',dict(code=sha(__file__),train=sha(r.__file__),issued=proof,tables=files,
        inputs=FORECASTS,historical=DESC,primary=PRIMARY,estimated=len(fits),rules=len(pred)))
    log('CLOSED',stamp)
if __name__=='__main__':
    with threadpool_limits(1,user_api='blas'):run(*sys.argv[1:])
