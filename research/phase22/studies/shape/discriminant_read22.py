"""Record all historical discriminants before reading the two evaluation cohorts."""
import sys,os
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import discriminant22 as fit
import triad_read22 as base
from triad_read22 import (v,kinase,screen,source_controls,totals,DESC,KEYS,contrast,view,table,THREADS,
                        ThreadPoolExecutor,log,ROOT,SCR,sha,signed,note,load,save)
from discriminant22 import MODES,SEEDS,NAMES,PLAN
PRIMARY='both__all__light'
STUDY='a049f7a9dbe79318ae281b7fb8f39f1040bb814a23d741ce920aac0542fc422a'
def projected(parent,tag,cohort):
    assert sha(fit.__file__)==STUDY
    pins={};inputs=[]
    for seed in SEEDS:
        k=f'{tag}_{cohort.axis}_{seed}'
        f=ROOT/parent/(k+'.json')
        pin=sha(f);rec=signed(f,pin)
        cfg=rec['cfg']
        assert not cfg['labels'] and cfg['seed']==seed and cfg['channel']==tag
        assert cfg['program']==STUDY and cfg['architecture']==sha(PLAN) and cfg['axis']==cohort.axis
        assert sha(f.with_suffix('.npz'))==rec['fit']
        cube=load(SCR/parent/(k+'.npz'),rec['output'])
        np.testing.assert_array_equal(cube.pop('queries'),cohort.q)
        np.testing.assert_array_equal(cube.pop('targets'),cohort.t)
        mask=cube.pop('valid')
        assert set(cube)==set(NAMES) and mask.sum()==rec['present']
        for x in cube.values():
            assert x.shape==(cohort.slots,len(cohort.q),len(cohort.t)) and np.isfinite(x).all()
            assert not np.any(x[:,~mask])
        inputs.append(cube);pins[k]=pin
    def aggregate(name):
        x=np.mean([a[name] for a in inputs],0)
        z=(x-x.mean(2,keepdims=True))/x.std(2,keepdims=True).clip(.000001)
        z=z.clip(-5,5)
        if cohort.axis=='kinase':return kinase.std(z.mean(0))
        return v.votes(z[:2]+.32*z[1::-1]+.35*z[2],cohort.address)
    y={k:aggregate(k)for k in NAMES}
    drug=.58*y['positive']+.42*y['contrast']
    evidence=.15*y['signed']+.25*y['quantity']+.15*y['relative']+.33*y['shrunk']+.12*y['slope']
    return dict(assayed=y['propensity'],positives=drug,effect=evidence,difference=y['relative'],
                all=.48*drug+.42*evidence+.10*y['propensity'],
                scarce=.65*y['shrunk']+.35*y['contrast']),pins
def variants(source,d,reference):
    prior=d.anchors['ordinary']if d.axis=='h6'else kinase.std(reference['receptor'])
    out={};receipts={}
    for name in MODES:
        policy,seals=projected(source,name,d)
        receipts.update(seals)
        for field,margin in policy.items():
            arm=name+'__'+field
            out[arm]=margin
            out[arm+'__light']=prior+.20*margin
            out[arm+'__strong']=prior+.60*margin
            if d.axis=='h6':out[arm+'__exposure']=d.anchors['exposure']+.23*margin
    assert len(receipts)==len(SEEDS)*len(MODES)
    assert all(np.isfinite(x).all() and x.shape==prior.shape for x in out.values())
    return out,receipts
def comparisons(fields):
    for mode,control in [('both','reassigned'),('chiral','achiral'),('shape','moved'),('both','chiral')]:
        for which in ['all','effect','positives']:
            for e in ['','__light']:
                yield mode+'__'+which+e,control+'__'+which+e
    for name in MODES:
        for other in ['positives','assayed']:
            yield name+'__all__light',name+'__'+other+'__light'

def h6(source,unit):
    d=v.h6()
    fields,receipts=variants(source,d,None)
    root=v.BASE/unit;root.mkdir(exist_ok=True,parents=True)
    assert not (root/'verified.json').exists()
    f=save(v.TEMP/unit/'forecasts.npz',ordinary=d.anchors['ordinary'],**fields)
    sig=note(root/'issued.json',dict(code=sha(__file__),parent=sha(fit.__file__),plan=sha(PLAN),labels=False,
              primary=PRIMARY,inputs=receipts,requests=v.REQUESTS,forecasts=f,count=len(fields)))
    z=load(v.TEMP/unit/'forecasts.npz',f)
    a=screen();assert v.REQUESTS==DESC
    baselines=source_controls(a)
    np.testing.assert_array_equal(z.pop('ordinary'),baselines['ordinary'])
    assert len(z)==len(fields)and not set(z)&set(baselines)
    methods={**baselines,**z}
    arms={j:view(a,{'ordinary':baselines['ordinary']},a.doc==j)[1]for j in range(1,7)}
    def evaluate(key):
        x=methods[key]
        return dict(method=key,**dict(zip(KEYS,totals(a,x)))),[dict(method=key,arm=k,**dict(zip(KEYS,totals(s,x))))for k,s in arms.items()]
    summary=[];strata=[]
    with ThreadPoolExecutor(max_workers=min(12,THREADS))as pool:
        for row,arm in pool.map(evaluate,methods):summary.append(row);strata.extend(arm)
    pairs=list(comparisons(z))
    focus=[name+'__all__light'for name in MODES]
    for metric in KEYS:
        choices=sorted((x for x in summary if x['method']in z and not x['method'].startswith(('moved','reassigned'))),key=lambda x:-x[metric])
        focus.extend(x['method']for x in choices[:4])
        log('BEST',metric,choices[0])
    for name in dict.fromkeys(focus):
        pairs.extend((name,ref) for ref in ('ordinary','BCP','BCP_exposure','PPB3','PPB4'))
    def effect(item):
        k,r=item
        records=[]
        for y in contrast(a,methods[k],methods[r],r):
            if not np.isfinite(y['pair_se']):y['pair_se']='NA'
            records.append(dict(method=k,**y))
        return records
    with ThreadPoolExecutor(max_workers=min(10,THREADS))as pool:
        paired=[u for seq in pool.map(effect,pairs)for u in seq]
    files={}
    for k,r in [('summary',summary),('arms',strata),('paired',paired)]:
        p=root/(k+'.tsv');table(p,r);files[k]=sha(p)
    log('H6',note(root/'verified.json',dict(code=sha(__file__),issued=sig,tables=files,primary=PRIMARY,plan=sha(PLAN))))
def kin(source,unit):
    d=v.kinase();reference=kinase.references()
    fields,receipts=variants(source,d,reference)
    dest=kinase.u.OUTPUT/unit;dest.mkdir(exist_ok=True,parents=True);assert not (dest/'summary.json').exists()
    h=save(dest/'discriminants.npz',**fields)
    proof=dict(program=sha(__file__),parent=sha(fit.__file__),plan=sha(PLAN),primary=PRIMARY,
               inputs=receipts,held_labels=False,structural=h)
    pairs=list(comparisons(fields))
    for name in [PRIMARY,'chiral__all__light','shape__all__light']:
        pairs.extend((name,ref)for ref in ['receptor','ppb3_mean','ppb4_max','learned_dynamic','first'])
    kinase.evaluate(dest,fields,reference,proof,pairs)
if __name__=='__main__':
    with threadpool_limits(1,user_api='blas'):
        {'h6':h6,'kinase':kin}[sys.argv[1]](*sys.argv[2:])
