"""Forward calibration on earlier, chemically disjoint reports and distinct receptor identities."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys,os,time
import numpy as np
from threadpoolctl import threadpool_limits
from scipy.special import expit
import depth22 as feature
from depth22 import (PLAN,SET,THREADS,COUNT,HOME,ROOT,SCR,CARDS,WIDTH,log,read,receipt,save,sha,pin,stamp)
from compare22 import BASE,EVENT
DESIGN='0c8059071d76cb2e22c3a4d1727aa0feef601f63a23be2e3f196bac05e992099'
MODES=('rank','receptor','signal','all','moved')
SEEDS=(12117,33691,67441)
def bank(unit,y):
    p=ROOT/unit/f'{y}.json';signature=sha(p)
    f=pin(p,signature);cfg=f['config']
    assert cfg['plan']==sha(PLAN) and cfg['transfer']==CARDS[y-2021]
    assert not cfg['labels'] and cfg['year']==y and cfg['code']==sha(feature.__file__)==DESIGN
    z=read(SCR/unit/f'{y}.npz',f['features'])
    assert np.isin(z.ids[z.valid],z.risk).all() and z.x.shape==(len(z.row),COUNT,74)
    return z,signature
def move(ids,valid,seed):
    # Exchange ligand-specific evidence only at identical receptors in the same year.
    key=ids[valid]
    groups=np.argsort(key,kind='stable')
    start=np.flatnonzero(np.r_[True,np.diff(key[groups])!=0])
    size=np.diff(np.r_[start,len(groups)])
    off=np.random.default_rng(seed).integers(1,np.maximum(2,size),size=len(size))
    offsets=np.repeat(start,size)
    changed=offsets+(np.arange(len(key))-offsets+np.repeat(off,size))%np.repeat(size,size)
    rows=np.empty(len(key),'i4');rows[groups]=groups[changed]
    assert np.array_equal(key,key[rows])
    assert np.sum(rows==np.arange(len(rows)))==np.sum(size==1)
    return rows
def clock(receiving,earlier,history,current,blocked):
    path=BASE/'mixed_entry_a/addresses.npz';assert sha(path)==EVENT
    with np.load(path,allow_pickle=False)as a:
        y=a['year']
        pick=y==earlier;hold=y==receiving
        np.testing.assert_array_equal(a['chemical'][pick],history.row)
        np.testing.assert_array_equal(a['chemical'][hold],current.row)
        gr=a['group']
        safe=~np.isin(gr[pick],gr[hold]) & ~np.isin(history.row,current.row)
        ids=history.ids
        available=history.valid&safe[:,None]&~blocked[ids]
        # Only earlier event addresses enter the indexing operation on signs.
        rows=a['q'];mask=pick[rows]
        old=np.cumsum(pick)-1
        loc=old[rows[mask]]
        t=a['t'][mask]
        ok=safe[loc]&~blocked[t]
        loc,t=loc[ok],t[ok]
        pos=a['active'][np.flatnonzero(mask)[ok]]
        weak=a['weak'][np.flatnonzero(mask)[ok]]
        assert earlier<receiving and not np.intersect1d(gr[pick][safe],gr[hold]).size
        assert not np.isin(t,current.risk).any()
        assert not np.intersect1d(history.row[safe],current.row).size
    y=np.zeros(ids.shape,'i1');r,c=np.nonzero((ids[loc]==t[:,None])&available[loc])
    assert len(r)==len(np.unique(loc[r]*COUNT+c))
    y[loc[r],c]=pos[r].astype('i1')-weak[r].astype('i1')
    train_y=y[available]
    stats=dict(year=earlier,removed_groups=int((~safe).sum()),active=int((train_y>0).sum()),
               weak=int((train_y<0).sum()),observations=len(r),cells=len(train_y),
               compounds=int(available.any(1).sum()),receptors=int(np.unique(ids[available]).size),
               signed=stamp(train_y),receptor_intersection=0,chemical_intersection=0)
    return available,train_y,stats
def construct(b,keep,seed):
    t=b.ids[keep];r=b.x[keep].astype('f')
    moved=move(b.ids,keep,seed)if len(t)else np.zeros(0,'i4')
    return r,b.lookup[t].astype('f'),r[moved],t
def assemble(bank,mode):
    z,info,shuffled,_=bank
    if mode=='signal':return z
    if mode=='receptor':return info
    if mode=='rank':return z[:,:24]
    return np.column_stack([info,shuffled if mode=='moved'else z])
def estimate(task,train,test,label,db,folder):
    import lightgbm as lgb
    mode,seed,objective=task
    name=f'{mode}_{seed}_{objective}'
    x=assemble(train,mode)
    y=(label>0 if objective!='weak'else label<0).astype('f')
    if min(y.sum(),len(y)-y.sum())<6:
        return name,None,dict(skipped='fewer than six cases in one class')
    count=np.bincount(train[-1],minlength=WIDTH)
    w=np.ones(len(y),'f')
    if objective=='rare':
        w=(1.+count[train[-1]]/60.)**(-.45);w=w/w.mean()
    rounds=72
    params=dict(objective='binary',learning_rate=.051,max_depth=3,num_leaves=6,
            min_data_in_leaf=18,min_sum_hessian_in_leaf=.20,lambda_l2=3.2,
            feature_fraction=.63,bagging_freq=3,bagging_fraction=.875,seed=seed,
            max_bin=63,deterministic=True,num_threads=2,force_col_wise=True,verbosity=-1)
    pin=dict(view=mode,case=objective,learner=lgb.__version__,parameters=params,train=db,
             label=stamp(y),weights=stamp(w),columns=x.shape[1],rounds=rounds)
    card=folder/(name+'.json');p=folder/(name+'.txt')
    if card.exists():
        cfg=pinfile(card);assert cfg['setup']==pin and cfg['model']==sha(p)
    else:
        data=lgb.Dataset(x,label=y,weight=w)
        fitted=lgb.train(params.copy(),data,num_boost_round=rounds)
        tmp=p.with_suffix('.tmp');fitted.save_model(str(tmp));tmp.replace(p)
        testfit=lgb.Booster(model_file=str(p))
        np.testing.assert_allclose(testfit.predict(x[:250],raw_score=True,num_threads=1),
              fitted.predict(x[:250],raw_score=True,num_threads=1),rtol=0,atol=1.e-12)
        receipt(card,dict(setup=pin,model=sha(p),rounds=fitted.current_iteration()))
        del fitted,testfit,data
    fit=lgb.Booster(model_file=str(p))
    values=np.empty(len(test[0]),'f')
    for i in range(0,len(values),50000):
        sl=slice(i,i+50000);x=assemble(tuple(v[sl]for v in test),mode)
        values[sl]=fit.predict(x,raw_score=True,num_threads=2)
    assert np.isfinite(values).all()
    return name,values,dict(config=sha(card),weight=sha(p),rounds=fit.current_iteration())
def pinfile(p):return pin(p,sha(p))
def run(unit,parent,year):
    assert year in [2022,2023]
    start=time.monotonic()
    target=ROOT/unit/f'{year}.json';dest=SCR/unit/f'{year}.npz'
    folder=HOME/'models/discovery'/unit/str(year);folder.mkdir(parents=True,exist_ok=True)
    current,signature=bank(parent,year)
    inputs={str(year):signature}
    removed=np.zeros(WIDTH,bool);removed[current.risk]=True
    matrices=[];labels=[];details=[]
    for y in range(2021,year):
        h,inputs[str(y)]=bank(parent,y)
        mask,label,stats=clock(year,y,h,current,removed)
        matrices.append(construct(h,mask,60141+y))
        labels.append(label);details.append(stats);log('FILTER',stats);del h
    db=dict(plan=sha(PLAN),inputs=inputs,code=sha(__file__),year=year,calibration=details,training_table=EVENT,
            receiving_labels=False,maximum_training_year=year-1)
    if target.is_file():
        d=pinfile(target);assert d['cfg']==db and sha(dest)==d['forecast'];return
    train=tuple(np.concatenate(x)for x in zip(*matrices))
    y=np.concatenate(labels);del labels,matrices
    test=construct(current,current.valid,60141+year)
    assert not np.intersect1d(train[-1],test[-1]).size
    tasks=[(view,seed,objective)for view in MODES for objective in ['active','rare','weak']for seed in SEEDS]
    saveq={};models={}
    def worker(task):return estimate(task,train,test,y,db,folder)
    with ThreadPoolExecutor(max_workers=min(THREADS//2,9))as pool:
        for name,pred,entry in pool.map(worker,tasks):
            models[name]=entry
            if pred is not None:saveq[name]=pred
    for view in MODES:
        for objective in ('active','rare','weak'):
            labels=[f'{view}_{seed}_{objective}'for seed in SEEDS]
            if labels[0] in saveq:
                saveq[view+'_'+objective]=np.mean([saveq.pop(k)for k in labels],axis=0)
    assert len(saveq)%len(MODES)==0
    h=save(dest,False,**saveq)
    digest=receipt(target,dict(cfg=db,models=models,forecast=h,issued=list(saveq),
            job=os.environ['PBS_JOBID'],release=os.environ['REL'],seconds=time.monotonic()-start))
    log('FORWARD',year,len(saveq),digest)
if __name__=='__main__':
    with threadpool_limits(1):run(sys.argv[1],sys.argv[2],2021+int(sys.argv[3]))
