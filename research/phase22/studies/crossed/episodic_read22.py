"""Audit the nested learners and read the original crossed estimands."""
from pathlib import Path
import sys,time,csv
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
import numpy as np
import episodic22 as e
from episodic22 import b,ROOT,MODES,LOSSES,BASE
from report22 import prior
from pooled22 import scope,compare
import score20 as s
CODE='112ad56ad3fbae27fcf19f01cf64c92d3b68a55f1e7c76799bfdb418b5794973'
def recover(task):
    folder,axis,pin,sd,z,cell,rep,steps=task
    i,j=b.cut(z['fold'],cell);b.disjoint(z,i,j)
    y=(2*z['y'][i].astype('f')-1)
    seed=sd*1037+rep*87941+cell*239
    arr={};weights=[];hashes={}
    landmarks=None
    for m in MODES:
        pref=f'{sd}_{cell:02}_{m}_{rep}'
        path=folder/(pref+'.json');info=b.get(path);hashes[pref]=b.sha(path)
        assert info['spec']==e.key_cfg(sd,cell,m,i,j,y,seed,steps,CODE,axis,pin) and not info['held_outcomes']
        packet=folder/(pref+'.npz')
        assert b.sha(packet)==info['packet']
        vals=b.array(packet)
        assert np.array_equal(vals['i'],i)and np.array_equal(vals['j'],j)
        stamp=tuple(b.digest(vals[k])for k in ('drug','protein'))
        if landmarks is not None:assert landmarks==stamp
        else:landmarks=stamp
        for side,col in [('drug','drug'),('protein','t')]:
            assert np.isin(vals[side],z[col][i]).all()and not np.isin(vals[side],z[col][j]).any()
        for method in ('fixed',*LOSSES):
            name=m+'_'+method
            dims=(len(e.DRUG)+2*(m!='internal'),len(e.PROT)+2*(m!='internal'))
            x=vals['out_'+method];theta=vals['weights_'+method]
            assert len(theta)==sum(dims)+len(BASE)
            assert x.shape==(len(j),3)and np.isfinite(x).all()and np.isfinite(theta).all()
            assert np.isfinite(vals['dual_'+method]).all()and len(vals['dual_'+method])==len(i)
            if method!='fixed':assert np.isfinite(vals['loss_'+method]).all()and len(vals['loss_'+method])==steps
            d,p,u=e.parameters(theta,*dims)
            if method=='fixed':np.testing.assert_allclose(u,np.exp(BASE))
            labels=vals['labels'].tolist()
            fields={'molecule_'+k:w for k,w in zip(labels[:dims[0]],d,strict=True)}
            fields.update({'receptor_'+k:w for k,w in zip(labels[dims[0]:sum(dims)],p,strict=True)})
            fields.update(dict(zip(labels[sum(dims):],u,strict=True)))
            weights.append(dict(arm=name,sd=sd,cell=cell,rep=rep,**fields))
            arr[name]=x.astype('d')
    return j,arr,weights,hashes

def rules(arr,base,main):
    vals={main:base}
    for mode in MODES:
        for kind in ('fixed',*LOSSES):
            key=mode+'_'+kind
            item=arr[key];total=item.sum(1)
            vals[key]=total
            vals[key+'_pair']=item[:,2]
            vals[key+'_conditional']=total-.85*item[:,0]
        vals[mode+'_mixture']=.55*vals[mode+'_population']+.45*vals[mode+'_within']
    for label in ('fixed',*LOSSES,'mixture','within_pair','within_conditional'):
        vals['aligned_'+label]=vals['signed_'+label]-vals['permuted_'+label]
    for name in ('internal_fixed','internal_population','internal_within','internal_mixture',
                 'internal_within_pair','internal_within_conditional','signed_mixture','permuted_mixture',
                 'signed_within_conditional','permuted_within_conditional','aligned_mixture','aligned_within_pair'):
        for r in (.21,.65,1.5):
            vals['add_'+name+'_'+str(r)]=base+r*vals[name]
    return vals

def run(tag,series,atlas,directory,reps,steps):
    start=time.monotonic()
    assert b.sha(Path(e.__file__))==CODE
    pin=b.sha(e.ROOT/'results/crossed'/atlas/tag/'signed.json')
    dest=ROOT/'results/crossed'/directory/tag
    dest.mkdir(parents=True,exist_ok=True)
    assert not (dest/'verified.json').exists()
    folder=ROOT/'models/crossed'/series/tag
    base,_,main,_,expected=prior(tag)
    records={};pins={};audit=[]
    reps=int(reps);steps=int(steps)
    for sd in b.SEEDS:
        z,v=b.partition(tag,sd,base)
        estim={};visits=np.zeros(len(z['y']),int)
        tasks=[(folder,e.AXES[tag],pin,sd,z,c,r,steps)for c in range(16)for r in range(reps)]
        with ThreadPoolExecutor(max_workers=min(6,b.THREADS))as pool:
            for j,calc,rows,docs in pool.map(recover,tasks):
                pins.update(docs);audit.extend(rows);visits[j]+=1
                for k,y in calc.items():
                    est=estim.setdefault(k,np.zeros((len(z['y']),3)))
                    est[j]+=y/reps
        assert np.all(visits==reps)
        vals=rules(estim,v[main].astype('d'),main)
        assert all(np.isfinite(a).all()for a in vals.values())
        records[sd]=z,vals
    assert len(pins)==96*reps*len(MODES)
    keys=list(vals);stamp=dest/'issued.json'
    b.write(stamp,dict(grade=b.sha(Path(__file__)),tag=tag,main=main,method=keys,study=CODE,packets=pins,atlas=pin,
              repeated=reps,signature={str(k):b.digest(np.column_stack(list(u.values())))for k,(q,u)in records.items()}))
    refs=[main,'internal_fixed','internal_population','internal_mixture','signed_fixed','permuted_mixture',
          'add_internal_fixed_0.65','add_permuted_mixture_0.65','add_permuted_within_conditional_0.65']
    files=b.evaluate(tag,records,dest,'nested_similarity',refs,keys)
    factors=[]
    for name in sorted({x['arm']for x in audit}):
        rows=[x for x in audit if x['arm']==name]
        for label in rows[0]:
            if label in ('arm','sd','cell','rep'):continue
            t=np.asarray([x[label]for x in rows])
            factors.append(dict(method=name,feature=label,n=len(t),mean=t.mean(),median=np.median(t),
                                q1=np.quantile(t,.25),q3=np.quantile(t,.75)))
    f=dest/'weights.tsv';b.table(f,factors);files[f.name]=b.sha(f)
    with (dest/'summary.tsv').open()as f:table=list(csv.DictReader(f,delimiter='\t'))
    assert abs(float(table[0]['auroc'])-expected)<1.e-6
    for metric in s.METRIC:
        top=max(table,key=lambda r:float(r[metric]))
        b.log('TOP',tag,metric,top['method'],top[metric],table[0][metric])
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
         atlas=pin,external_arms=['signed','permuted','aligned'],seconds=time.monotonic()-start))
if __name__=='__main__':
    with threadpool_limits(1):run(*sys.argv[1:])
