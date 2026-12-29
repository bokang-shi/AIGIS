"""Audit and grade crossed logistic component forecasts, after all 96 cells."""
import os,sys,csv,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from threadpoolctl import threadpool_limits
import score20 as s
from report22 import prior,b
from pooled22 import scope,compare
from profile22 import MODES,RECIPES,SIGNATURE
ROOT=Path(os.environ['XXII'])
PIN='3144a004029e465a75e7460f8497f927b4f78ac20d5e13d62e118c040468f958'

def combine(scores):
    # Each input is a held-row by objective by additive-term array.
    answers={}
    for method,arr in scores.items():
        value=arr.sum(2)
        for i,k in enumerate(RECIPES):answers[method+'_'+k]=value[:,i]
        average=arr[:,:,[0,1,2,3]].mean(1)
        answers[method]=average.sum(1)
        answers[method+'_protein_only']=average[:,1]
        answers[method+'_interaction']=average[:,2]
        answers[method+'_net']=average[:,1]+average[:,2]
    answers['conditional_net']=np.mean([scores[m][:,4:,1:3].sum(2).mean(1)
                                 for m in ('mixed','pairs','functional')],axis=0)
    answers['alignment_net']=answers['mixed_net']-answers['rotated_net']
    answers['broad_net']=.5*answers['mixed_net']+.5*answers['functional_net']
    answers['ranked']=.5*answers['mixed_conditional']+.3*answers['pairs_tempered']+.2*answers['plain_balanced']
    answers['dual']=.5*(answers['mixed_drug']+answers['pairs_protein'])
    return answers

def recover(tag,bank,sd,z,c,reps):
    i,j=b.cut(z['fold'],c)
    b.disjoint(z,i,j)
    certificates={}
    accum={}
    diagnostics=[]
    for rep in reps:
        p=bank/f'{sd}_{c}_{rep}.npz'
        mark=p.with_suffix('.json')
        doc=b.get(mark);cfg=doc['cfg']
        assert cfg['codes']['profile22.py']==PIN and cfg['axis']==SIGNATURE[tag]
        assert cfg['allocation']==sd and cfg['rectangle']==c and cfg['rep']==rep and cfg['recipe']==RECIPES
        assert not doc['uses_held_labels']and cfg['arms']==MODES
        assert cfg['training']==b.digest(i)and cfg['evaluation']==b.digest(j)and cfg['label']==b.digest(z['y'][i])
        assert doc['data']==b.sha(p)
        certificates[mark.name]=b.sha(mark)
        a=b.array(p)
        np.testing.assert_array_equal(i,a['i'])
        np.testing.assert_array_equal(j,a['j'])
        for mode in MODES:
            x=a[mode]
            assert x.shape==(len(j),len(RECIPES),4) and np.isfinite(x).all()
            assert np.ptp(x[:,:,3],axis=0).max()==0
            dual=a[mode+'_dual']
            np.testing.assert_allclose(.18*dual.sum(0,dtype='d'),x[0,:,3],atol=.00075)
            if mode=='chemistry':assert np.count_nonzero(x[:,:,1:3])==0
            audit=a[mode+'_trace']
            assert np.all(audit[-2]<audit[0])and np.isfinite(audit).all()
            diagnostics.append(dict(allocation=sd,cell=c,rep=rep,mode=mode,train=len(i),held=len(j),
               loss=audit[-2].mean(),max_residual=audit[-1].max(),steps=cfg['steps']))
            accum[mode]=accum.get(mode,0.)+x.astype('d')/len(reps)
    return j,combine(accum),certificates,diagnostics

def run(tag,series,directory,repeat):
    start=time.monotonic()
    assert b.sha(Path(__file__).with_name('profile22.py'))==PIN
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
        for name in ['mixed','plain','pairs','rotated','functional','conditional_net','alignment_net',
                     'broad_net','ranked','dual','mixed_net','pairs_net','chemistry','mixed_interaction']:
            for w in (.06,.22,.64):vals['augment_'+name+'_'+str(w)]=reference+w*estimates[name]
        records[sd]=z,vals
    assert len(pins)==96*len(reps)
    z,val=records[b.SEEDS[0]]
    keys=list(val)
    stamp=dest/'issued.json'
    b.write(stamp,dict(grade=b.sha(Path(__file__)),tag=tag,main=main,method=keys,study=PIN,packets=pins,
          repeated=reps,signature={str(k):b.digest(np.column_stack(list(v.values())))for k,(q,v)in records.items()}))
    refs=[main,'mixed','rotated','plain','chemistry','mixed_single']
    files=b.evaluate(tag,records,dest,'logistic',refs,keys)
    for name,rows in [('solvers',audit)]:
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
         max_residual=float(max(r['max_residual']for r in audit)),seconds=time.monotonic()-start))
if __name__=='__main__':
    with threadpool_limits(1):run(*sys.argv[1:])
