"""Audit training-only landmark forests across all six allocations."""
import os,sys,csv,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from threadpoolctl import threadpool_limits
import score20 as s
from report22 import prior,b
from pooled22 import scope,compare
from forest22 import MODES,FAMILIES,SIGNATURE
from scipy.special import logit
ROOT=Path(os.environ['XXII'])
PIN='0a4c04681a48e2836f884b81c90a5d54ec5c2849bf71b8b38b588c19cacdf0b2'

def combine(scores):
    r={}
    for mode,x in scores.items():
        r[mode]=logit(x[:,0].clip(.015,.985))
        r[mode+'_query']=x[:,1]*4.
        r[mode+'_protein']=x[:,2]*4.
        r[mode+'_select']=r[mode]+.35*(r[mode+'_query']+r[mode+'_protein'])
    r['ensemble']=np.mean([r[k]for k in ['aligned','sequence','profile','equal','tree']],0)
    r['only_relation']=r['aligned']-r['reassigned']
    r['extra_annotation']=r['aligned']-r['sequence']
    r['relative']=r['aligned']-r['compound']
    r['contrast']=np.mean([r[k+'_query']+r[k+'_protein'] for k in ['aligned','profile','equal']],0)
    r['rescore']=r['ensemble']+.35*r['contrast']
    return r

def recover(tag,bank,sd,z,c,reps):
    i,j=b.cut(z['fold'],c)
    b.disjoint(z,i,j)
    certificates={};accum={};diagnostics=[]
    for rep in reps:
        p=bank/f'{sd}_{c}_{rep}.npz'
        mark=p.with_suffix('.json')
        doc=b.get(mark);cfg=doc['cfg']
        family,count,features=FAMILIES[rep]
        assert cfg['code']==PIN and cfg['inputs']==SIGNATURE[tag]
        assert cfg['split']==sd and cfg['cell']==c and cfg['arm']==family
        assert cfg['trees']==count and cfg['max_features']==features
        assert not doc['held_labels']and set(doc['complexity'])==set(MODES)
        assert cfg['train']==b.digest(i)and cfg['forecast']==b.digest(j)and cfg['labels']==b.digest(z['y'][i])
        assert doc['packet']==b.sha(p)
        certificates[mark.name]=b.sha(mark)
        a=b.array(p)
        np.testing.assert_array_equal(i,a['i'])
        np.testing.assert_array_equal(j,a['j'])
        for mode in MODES:
            x=a[mode]
            assert x.shape==(len(j),3) and np.isfinite(x).all()
            assert np.all((x[:,0]>=-1.e-6)&(x[:,0]<=1.+1.e-6))
            diagnostic=doc['complexity'][mode]
            diagnostics.append(dict(allocation=sd,cell=c,repeat=rep,mode=mode,train=len(i),held=len(j),
                variables=diagnostic[0],nodes=diagnostic[1],trees=count,probability_mean=x[:,0].mean(),
                probability_std=x[:,0].std(),task_seconds=doc['seconds']))
            accum[mode]=accum.get(mode,0.)+x.astype('d')/len(reps)
    return j,combine(accum),certificates,diagnostics

def run(tag,series,directory,repeat):
    start=time.monotonic()
    assert b.sha(Path(__file__).with_name('forest22.py'))==PIN
    dest=ROOT/'results/crossed'/directory/tag
    dest.mkdir(parents=True,exist_ok=True)
    bank=ROOT/'models/crossed'/series/tag
    reps=list(map(int,repeat.split(',')))
    base,names,main,_,expected=prior(tag)
    records={};pins={};audit=[]
    for sd in b.SEEDS:
        z,v=b.partition(tag,sd,base)
        estimates={}
        with ThreadPoolExecutor(max_workers=min(6,b.THREADS))as pool:
            for j,calc,docs,trace in pool.map(lambda c:recover(tag,bank,sd,z,c,reps),range(16)):
                pins.update(docs);audit.extend(trace)
                for k,y in calc.items():
                    arr=estimates.setdefault(k,np.full(len(z['y']),np.nan))
                    assert np.isnan(arr[j]).all()
                    arr[j]=y
        assert all(np.isfinite(r).all()for r in estimates.values())
        reference=v[main].astype('d')
        vals={main:reference,**estimates}
        for name in ['ensemble','aligned','profile','sequence','compound','reassigned','rescore','tree',
              'contrast','relative','extra_annotation','only_relation','profile_query','profile_protein','equal']:
            for w in (.05,.20,.55,1.3):vals['augment_'+name+'_'+str(w)]=reference+w*estimates[name]
        records[sd]=z,vals
    assert len(pins)==96*len(reps)
    z,val=records[b.SEEDS[0]]
    keys=list(val)
    stamp=dest/'issued.json'
    b.write(stamp,dict(grade=b.sha(Path(__file__)),tag=tag,main=main,method=keys,study=PIN,packets=pins,
          repeated=reps,signature={str(k):b.digest(np.column_stack(list(v.values())))for k,(q,v)in records.items()}))
    refs=[main,'aligned','reassigned','compound','sequence','tree']
    files=b.evaluate(tag,records,dest,'forest',refs,keys)
    for name,rows in [('fits',audit)]:
        f=dest/(name+'.tsv');b.table(f,rows);files[f.name]=b.sha(f)
    with (dest/'summary.tsv').open()as f:table=list(csv.DictReader(f,delimiter='\t'))
    assert abs(float(table[0]['auroc'])-expected)<1.e-6
    for metric in s.METRIC:
        best=max(table,key=lambda r:float(r[metric]))
        print('TOP',tag,metric,best['method'],best[metric],table[0][metric],flush=True)
    # For the supplementary pooled estimand, use the score mean across
    # allocations, with one prediction per pair and no outcome calibration.
    pool={k:np.mean([v[k]for _,v in records.values()],axis=0)for k in keys}
    a,u,support=scope(z,pool)
    aggregate=[];comparisons=[]
    for k,row in zip(keys,a):aggregate.append(dict(method=k,**dict(zip(s.METRIC,row))))
    for ref in refs:
        diff,tol=compare(z,a,u,keys.index(ref))
        for k,row,width in zip(keys,diff,tol):
            if k==ref:continue
            result=dict(method=k,reference=ref)
            for m,value,r in zip(s.METRIC,row,width):
                result[m]=value;result[m+'_lo']=value-r;result[m+'_hi']=value+r
            comparisons.append(result)
    for name,rows in [('pooled',aggregate),('pooled_contrasts',comparisons)]:
        f=dest/(name+'.tsv');b.table(f,rows);files[f.name]=b.sha(f)
    b.write(dest/'verified.json',dict(files=files,tag=tag,issued=b.sha(stamp),main=main,series=series,
         cohort=len(z['y']),methods=len(keys),training_parts=len(pins),whole_support=support,
         trees=int(sum(r['trees']for r in audit)),seconds=time.monotonic()-start))
if __name__=='__main__':
    with threadpool_limits(1):run(*sys.argv[1:])
