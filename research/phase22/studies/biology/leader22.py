"""Fit head-to-head adjudicators on held-out-role candidate panels.

Predict the signed first-rank benefit of ordering A ahead of B. Present both
directions in training and again in prediction, then enforce antisymmetry.
A separate head sees only explicitly discordant measured pairs.
"""
import os, sys, json, time, hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import lightgbm as gb
from threadpoolctl import threadpool_limits
from corroborate_fit22 import verified, truth, sha, digest, stamp, LATER, folder, atomic, record

STUDY=Path(__file__).with_name('LEADER.md')
PANEL='23f4e3eb3c46443b9c0dc79bb5be5a588cefa0f182611768352a6192a260e902'
WIDTH=8
U,V=np.triu_indices(WIDTH,1)
OBJECTIVES=('choice','opposed','moment','forest')


def view(z,setting):
    drop={'normal':('reassigned_',),'family':('reassigned_',),
          'swap':('related_',),'without':('related_','reassigned_')}[setting]
    anchor=z.x[:,:,z.columns.index('proposal')].astype('f')
    slots=np.argsort(-anchor,axis=1,kind='stable')[:,:WIDTH]
    idx=np.arange(len(slots))[:,None]
    ids=z.ids[idx,slots]
    # Pair differences in individual votes, plus the mean, disagreements and
    # scale of the common evidence. Strip repeated extrema and membership IDs.
    names=[v for v in z.columns if not v.startswith(drop) and
           not v.endswith(('_margin','_anchor','_max','_entropy','_mass','_testgap'))]
    assert len(names)==len(set(names)) and not set(names).intersection(
        ('id','group','target','fold','role','ligand','paper'))
    columns=[z.columns.index(v) for v in names]
    assert len(columns)>90
    pivots=[i for i,v in enumerate(names) if v in ('base','aggregate','proposal','retriever','consensus')
            or v.endswith(('_sign','_prob','_weight','_report','_weak','_pressure','_direct','_rank'))]
    cube=np.ascontiguousarray(z.x[idx,slots][:,:,columns],dtype='f')
    return ids,slots,cube,pivots,names


def covariates(x,rows,a,b,pivots):
    low=x[rows,a];high=x[rows,b]
    difference=low-high
    return np.ascontiguousarray(np.concatenate([difference,low[:,pivots]+high[:,pivots],
                                                  abs(difference[:,pivots])],axis=1),dtype='f')


def model(path,counters,mode,setting,task,rate,threads):
    descriptors,y,w=counters
    binary=task in ('choice','opposed')
    extreme=task=='forest'
    params=dict(objective='binary' if binary else 'regression',num_leaves=15 if task=='opposed' else 23,
                min_data_in_leaf=12 if task=='opposed' else 46,learning_rate=.052 if binary else .046,
                feature_fraction=.57,bagging_fraction=.84,bagging_freq=1,max_bin=63,lambda_l2=3.,
                num_threads=threads,deterministic=True,force_col_wise=True,verbosity=-1,
                extra_trees=extreme,seed=rate,bagging_seed=rate+71,feature_fraction_seed=rate+29)
    steps={'choice':172,'opposed':112,'moment':158,'forest':213}[task]
    tag=path/(task+'.txt')
    if tag.exists() and (path/(task+'.json')).exists():
        m=json.loads((path/(task+'.json')).read_bytes())
        assert m['sha']==sha(tag)and m['labels']==digest(y)and m['train']==digest(descriptors)
        return gb.Booster(model_file=str(tag))
    train=gb.Dataset(descriptors,label=y,weight=w)
    fit=gb.train(params,train,num_boost_round=steps)
    temp=tag.with_suffix('.writing')
    fit.save_model(str(temp))
    temp.replace(tag)
    note=dict(sha=sha(tag),parameters=params,steps=steps,actual=fit.current_iteration(),rows=len(y),
              train=digest(descriptors),labels=digest(y),weights=digest(w),setting=setting,mode=mode)
    record(path/(task+'.json'),note)
    return fit


def train(mode,setting,role,root,threads):
    begin=time.monotonic()
    z=verified('rkPanelA',mode,role)
    assert z.source==PANEL
    a=truth(z)
    ids,slots,cube,pivots,names=view(z,setting)
    held=np.flatnonzero(a.test)
    fit=np.flatnonzero(a.fit)
    assert not np.intersect1d(fit,held).size
    responses=np.take_along_axis(a.truth,slots[fit],axis=1)
    forecast=ids[held]
    result={'q':z.q[held],'axis':z.axis,'ids':forecast}
    path=root/(mode+str(role)+'_'+setting)
    path.mkdir(parents=True,exist_ok=True)
    cfg=dict(program=sha(Path(__file__)),study=sha(STUDY),panel=PANEL,pins=z.pins,mode=mode,role=role,
             setting=setting,targets=digest(forecast),received=digest(result['q']),training=a.proof,
             held_labels=0,columns=names,pivots=pivots,threads=threads,dataset=LATER)
    meta=path/'training.json'
    if meta.exists():assert json.loads(meta.read_bytes())==cfg
    else:record(meta,cfg)
    del z
    qa,qb=responses[:,U],responses[:,V]
    active=(qa>0).astype('i1')-(qb>0).astype('i1')
    opposed=(qa*qb<0)
    group_weight=1./np.maximum(a.size,1.)**(.8 if setting=='family' else .32)
    q,qj=np.indices((len(held),len(U)),dtype='i4')
    idx=held[q.ravel()]
    fa=U[qj.ravel()];fb=V[qj.ravel()]
    checks={}
    for task in OBJECTIVES:
        mask=opposed if task=='opposed' else active!=0
        if task in ('moment','forest'):
            # Include ties sampled with known probability, preserving expected weight.
            sample=np.random.default_rng(55603+role).random(active.shape)<.19
            mask=(active!=0)|sample
        r,j=np.nonzero(mask)
        assert len(j)>=100 and not np.isin(fit[r],held).any()
        orientation=np.r_[active[r,j],-active[r,j]].astype('f')
        left=np.r_[U[j],V[j]]
        right=np.r_[V[j],U[j]]
        owner=fit[np.r_[r,r]]
        xx=covariates(cube,owner,left,right,pivots)
        charge=group_weight[r]*((1./(U[j]+1)+1./(V[j]+1))**.5)
        if task in ('moment','forest'):
            y=orientation/np.maximum(1.,a.total[np.r_[r,r]]).astype('f')
            charge*=np.where(active[r,j]==0,1./.19,1.)
        else:
            y=(orientation>0).astype('f')
            charge/=np.maximum(1,mask.sum(1)[r])**.55
            if task=='choice':charge*=np.where(opposed[r,j],1.6,1.)
        w=np.r_[charge,charge].astype('f');w/=w.mean()
        assert not np.isnan(xx).any() and np.isfinite(y).all() and (w>0).all()
        fitmodel=model(path,(xx,y,w),mode,setting,task,1531+role*97+OBJECTIVES.index(task)*31,threads)
        del xx
        # Never supply a current leader or a true label when issuing.
        chunks=[]
        for first in range(0,len(idx),20000):
            take=slice(first,first+20000)
            def predict(i,j):
                m=covariates(cube,idx[take],i[take],j[take],pivots)
                return fitmodel.predict(m,num_threads=threads,raw_score=True)
            chunks.append(.5*(predict(fa,fb)-predict(fb,fa)))
        values=np.concatenate(chunks).reshape(len(held),len(U)).astype('f')
        assert np.isfinite(values).all()
        result[task]=values
        checks[task]=sha(path/(task+'.json'))
        print(mode,role,task,len(w),round(time.monotonic()-begin,2),flush=True)
    return result,dict(meta=sha(meta),heads=checks)


def main(mode,setting):
    assert mode in ('ind','joint') and setting in ('normal','family','without','swap')
    home,_=folder(os.environ['UNIT'])
    home.mkdir(parents=True,exist_ok=True)
    n=int(os.environ['THREADS'])//4
    assert n>=1 and not (home/'issued.json').exists()
    with threadpool_limits(limits=1,user_api='blas'),ThreadPoolExecutor(max_workers=4)as pool:
        tasks=[pool.submit(train,mode,setting,k,home,n)for k in range(4)]
        packs,proofs=zip(*(t.result()for t in tasks))
    assert all(np.array_equal(t['axis'],packs[0]['axis'])for t in packs)
    order=np.argsort(np.concatenate([p['q'] for p in packs]))
    v={k:np.concatenate([u[k]for u in packs],axis=0)[order]for k in ('q','ids',*OBJECTIVES)}
    np.testing.assert_array_equal(v['q'],np.delete(np.arange(18324),15874))
    assert np.isin(v['ids'],packs[0]['axis']).all()
    archive=home/'issued.npz'
    atomic(archive,lambda f:np.savez_compressed(f,**v))
    record(home/'issued.json',dict(program=sha(Path(__file__)),study=sha(STUDY),panel=PANEL,
           unit=os.environ['UNIT'],mode=mode,setting=setting,sources=stamp(),proofs=proofs,
           forecasts={k:digest(x)for k,x in v.items()},width=WIDTH,labels=False,
           packet=sha(archive),job=os.environ['PBS_JOBID'],release=os.environ['REL']))
    print('ISSUED',mode,setting,sha(home/'issued.json'),flush=True)


if __name__=='__main__':
    main(*sys.argv[1:])
