"""Compare supplied H6 choices and separate kinase studies after freezing structural scores."""
from pathlib import Path
import os,sys,time
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
import vote22 as v
from vote22 import THREADS,log,ROOT,SCR,PLAN,sha,signed,note,load,save,SLOTS
import assess22 as kinase
from six19 import load as screen,source_controls,totals,DESC
from review19 import KEYS,contrast,view,table
PRIMARY='triangle__mean__light'
def read(source,name,d):
    f=ROOT/source/f'{name}_{d.axis}.json';pin=sha(f);rec=signed(f,pin)
    assert rec['code']==sha(v.__file__) and rec['name']==name and rec['axis']==d.axis and not rec['labels']
    assert rec['plan']==sha(PLAN) and rec['parent']==sha(ROOT/rec['source']/(name+'.json'))
    z=load(SCR/source/(f.stem+'.npz'),rec['sha'])
    np.testing.assert_array_equal(z.pop('targets'),d.t)
    np.testing.assert_array_equal(z.pop('queries'),d.q)
    assert set(z)==set(rec['proposals'])
    assert all(x.shape==(2,len(d.q),len(d.t))and np.isfinite(x).all()for x in z.values())
    def convert(x):
        if d.axis=='h6':return v.votes(x,d.address)
        return np.mean([kinase.std(x[0]),kinase.std(x[1])],axis=0)
    fields={k:convert(x)for k,x in z.items()}
    def average(*parts):
        return np.mean([fields[band+'_'+p]for p in parts for band in ['broad','middle','narrow']],axis=0)
    means=dict(direct=average('direct','opportunity'),sign=average('dose','signed','paired'),
          combined=average('balanced','selective'),sharp=fields['narrow_balanced'],
          mean=average('balanced','direct','selective','dose'))
    return means,pin
def variants(source,d,reference):
    prior=d.anchors['ordinary']if d.axis=='h6'else kinase.std(reference['receptor'])
    fields={};receipts={}
    for name,*_ in SLOTS:
        fields[name],receipts[name]=read(source,name,d)
    for ending in ('','_null'):
        x,y=[fields[k+ending]for k in ['directed','triangle']]
        fields['ensemble'+ending]={k:.60*x[k]+.40*y[k] for k in y}
    out={}
    for name,values in fields.items():
        for u,m in values.items():
            k=name+'__'+u
            out[k]=m
            out[k+'__light']=prior+.12*m
            out[k+'__strong']=prior+.35*m
            if d.axis=='h6':
                out[k+'__exposure']=d.anchors['exposure']+.15*m
                out[k+'__bcp']=d.anchors['BCP']+.15*m
    assert all(np.isfinite(x).all()and x.shape==prior.shape for x in out.values())
    return out,receipts
def comparisons(keys):
    for k in keys:
        view,field,*tail=k.split('__')
        if '_null'in view or field not in ('mean','combined')or tail not in (['light'],[]):continue
        yield k,k.replace(view+'__',view+'_null__',1)
        if view=='triangle':
            for which in ['plain','single','directed']:yield k,k.replace('triangle__',which+'__',1)
def h6(source,unit):
    d=v.h6()
    fields,receipts=variants(source,d,None)
    root=v.BASE/unit;root.mkdir(exist_ok=True,parents=True)
    assert not (root/'verified.json').exists()
    f=save(v.TEMP/unit/'forecasts.npz',ordinary=d.anchors['ordinary'],**fields)
    sig=note(root/'issued.json',dict(code=sha(__file__),parent=sha(v.__file__),plan=sha(PLAN),labels=False,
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
    focus=[name+'__mean__light'for name,*_ in SLOTS]+['ensemble__mean__light']
    for metric in KEYS:
        choices=sorted((x for x in summary if x['method']in z and '_null' not in x['method']),key=lambda x:-x[metric])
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
    h=save(dest/'structural.npz',**fields)
    proof=dict(program=sha(__file__),parent=sha(v.__file__),plan=sha(PLAN),primary=PRIMARY,
               inputs=receipts,held_labels=False,structural=h)
    pairs=list(comparisons(fields))
    for name in [PRIMARY,'directed__mean__light','ensemble__mean__light']:
        pairs.extend((name,ref)for ref in ['receptor','ppb3_mean','ppb4_max','learned_dynamic','first'])
    kinase.evaluate(dest,fields,reference,proof,pairs)
if __name__=='__main__':
    with threadpool_limits(1,user_api='blas'):
        {'h6':h6,'kinase':kin}[sys.argv[1]](*sys.argv[2:])
