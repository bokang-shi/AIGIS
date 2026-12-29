"""Check transfer controls and compare all 96 double-cold rectangles per study."""
from pathlib import Path
import os,time,sys,csv
import numpy as np
from threadpoolctl import threadpool_limits
from concurrent.futures import ThreadPoolExecutor
import score20 as s
from report22 import prior,b
from pooled22 import scope,compare
from readthrough22 import TYPES,ROOT,ARCH,unpack
PIN='124ab1af319eebe95e767e57b36d4237a915abfc1433b6e219d85004acc802bc'
def combine(a):
    result={}
    for name in TYPES:
        y=a[name]
        result[name]=y[:,0]
        result[name+'_joint_loss']=y[:,1]
        result[name+'_drugwise']=y[:,2]
        result[name+'_proteinwise']=y[:,3]
        result[name+'_mean']=y.mean(1)
    for x in a:
        if x not in TYPES:result[x]=a[x]
    result['change']=result['signed_mean']-result['permuted_mean']
    result['reports']=result['presence_mean']-result['reference_mean']
    result['unexplained']=result['conditional_mean']-result['presence_mean']
    result['combined_effect']=result['combined_mean']-result['profile_mean']
    result['both']=.52*result['signed_mean']+.48*result['conditional_mean']
    result['task']=.35*result['combined_joint_loss']+.45*result['both']+.20*result['profile']
    return result
def recover(z,bank,sd,c,reps,stamp):
    i,j=b.cut(z['fold'],c);b.disjoint(z,i,j)
    seals={};acc={};durations=[]
    for rep in reps:
        key=f'{sd}_{c:02d}_{rep}'
        p=bank/(key+'.json');pin=b.get(p)
        cfg=dict(sd=sd,cell=c,rep=rep,train=b.digest(i),held=b.digest(j),labels=b.digest(z['y'][i]),code=PIN,source=stamp)
        assert pin['cfg']==cfg and not pin['held_outcomes']
        f=p.with_suffix('.npz');assert b.sha(f)==pin['issued']
        records=b.array(f)
        np.testing.assert_array_equal(records.pop('i'),i)
        np.testing.assert_array_equal(records.pop('j'),j)
        assert len(records)==16 and set(records)==set(pin['keys'])
        for name,x in records.items():
            if name in TYPES:assert x.shape==(len(j),4)
            else:assert x.shape==(len(j),)
            assert np.isfinite(x).all()
            acc[name]=acc.get(name,0.)+x.astype('d')/len(reps)
        seals[key]=b.sha(p)
        durations.append(dict(allocation=sd,cell=c,repeat=rep,train=len(i),held=len(j),seconds=pin['seconds']))
    return j,combine(acc),seals,durations
def run(tag,series,atlas,directory,repeat):
    start=time.monotonic()
    assert b.sha(Path(__file__).with_name('readthrough22.py'))==PIN
    x,pin=unpack(tag,atlas);del x
    dest=ROOT/'results/crossed'/directory/tag
    dest.mkdir(parents=True,exist_ok=True)
    assert not (dest/'verified.json').is_file()
    bank=ROOT/'models/crossed'/series/tag
    reps=list(range(int(repeat)))
    base,names,main,_,expected=prior(tag)
    records={};pins={};audit=[]
    for sd in b.SEEDS:
        z,v=b.partition(tag,sd,base)
        estimates={}
        with ThreadPoolExecutor(max_workers=min(6,b.THREADS))as pool:
            for j,calc,docs,trace in pool.map(lambda c:recover(z,bank,sd,c,reps,pin),range(16)):
                pins.update(docs);audit.extend(trace)
                for k,y in calc.items():
                    arr=estimates.setdefault(k,np.full(len(z['y']),np.nan))
                    assert np.isnan(arr[j]).all()
                    arr[j]=y
        assert all(np.isfinite(r).all()for r in estimates.values())
        reference=v[main].astype('d')
        vals={main:reference,**estimates}
        for name in ['reference_mean','signed_mean','permuted_mean','presence_mean','conditional_mean',
                     'change','reports','unexplained','combined_effect','task','both','profile','combined',
                     'combined_drugwise','combined_proteinwise','protein','drug','external_rate','ax_signed']:
            for w in (.15,.50,1.30):vals['augment_'+name+'_'+str(w)]=reference+w*estimates[name]
        records[sd]=z,vals
    assert len(pins)==96*len(reps)
    z,val=records[b.SEEDS[0]]
    keys=list(val)
    stamp=dest/'issued.json'
    b.write(stamp,dict(grade=b.sha(Path(__file__)),tag=tag,main=main,method=keys,study=PIN,packets=pins,atlas=pin,
          repeated=reps,signature={str(k):b.digest(np.column_stack(list(v.values())))for k,(q,v)in records.items()}))
    refs=[main,'signed_mean','presence_mean','permuted_mean','reference_mean','conditional_mean','profile_mean',
          'augment_signed_mean_0.5','augment_permuted_mean_0.5']
    files=b.evaluate(tag,records,dest,'cross_source',refs,keys)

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
         atlas=pin,external=True,seconds=time.monotonic()-start))
if __name__=='__main__':
    with threadpool_limits(1):run(*sys.argv[1:])
