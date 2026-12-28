"""Fit molecular list scores with no upstream or downstream training on held roles."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import multiprocessing as mp
import resource
import time,os,sys,json,gc,re
import numpy as np
import lightgbm as lgb
from threadpoolctl import threadpool_limits
import tail_score20 as s
import tail_io20 as io
from tail_score20 import sig,demand,sha

METHODS=('single','competition','rarity','rotated','active','exposure','conditional')
SEED=875883


def register(folder,pin):
    demand(re.fullmatch(r'nTailPack[A-Z]?/[0-9a-f]{16}/[0-9]+\.pbs-8',folder),'Unverified stage')
    p=io.note(io.HOME/folder/'summary.json',pin)
    demand(p['measurements']==0 and not p['trial'] and p['nodes']==s.SIZE and
           p['candidates']==s.WIDTH and p['gp']==io.PRIOR and p['carrier']==io.REGISTRATION
           and p['posterior']==io.SPLIT and p['operator']==sha(s.__file__)and
           p['inputs']==sha(io.__file__) and p['protocol']==sha(io.PLAN)
           and len(p['records'])==12,'Role membership, model, or protocol mismatch')
    return p


def select(folder,registry,k,x,omission,answers):
    q=np.flatnonzero(omission)
    seen=np.zeros(len(q),bool)
    fields=np.empty((len(q),s.WIDTH,133),'f2')
    tail=np.empty((len(q),s.WIDTH,2,45),'f2')
    targets=np.zeros((len(q),s.WIDTH),'i1')
    counts=np.zeros((s.SIZE,s.NL,s.BINS),'i4')
    blocks={}
    masks=[]
    for g in range(4):
        if g==k:continue
        key=f'k{k}g{g}'
        stamp=registry['records'][key]
        card=io.note(io.HOME/folder/(key+'.json'),stamp)
        record=card['stage']
        train=np.flatnonzero(x.clear&(x.fold!=k)&(x.fold!=g))
        receiver=np.flatnonzero(x.clear&(x.fold==g))
        demand(record['omitted']==sorted([k,g]) and sig(train)==record['training'] and
               record['receiver']==sig(receiver)and card['fold']==k and card['receiver']==g
               and card['row_count']==len(receiver)and not card['labels'],'Unprotected calibration')
        src=io.TMP/folder/(key+'.npz')
        demand(sha(src)==card['packet'],'Mutated molecular features')
        ix=np.searchsorted(q,receiver)
        np.testing.assert_array_equal(q[ix],receiver)
        demand(not seen[ix].any(),'Duplicate row')
        with np.load(src,allow_pickle=False)as z:
            np.testing.assert_array_equal(z['q'],receiver)
            ids=z['ids']
            demand(ids.shape==(len(ix),s.WIDTH)and ids.min()>=0 and ids.max()<s.SIZE and
                   np.all(np.diff(np.sort(ids,axis=1),axis=1)>0),'Proposal alias')
            fields[ix]=z['features']
            tail[ix]=z['calibration']
            targets[ix]=answers[ix[:,None],ids]
            counts+=z['histogram']
            np.testing.assert_array_equal(z['histogram'].sum(-1),len(ix))
        seen[ix]=True
        blocks[key]=stamp
        masks.extend(card['clearance']['blocks'])
    demand(seen.all()and np.isfinite(tail).all() and np.isfinite(fields).all() and
           len(set(masks))==6 and (counts.sum(-1)==len(q)).all(),'Incomplete calibration')
    denom=np.maximum(1,(answers>0).sum(1))
    _,owner,ng=np.unique(x.group[q],return_inverse=True,return_counts=True)
    weights=(1.+ng[owner]/46.)**(-.55)
    summary=dict(queries=len(q),identities=sig(q),groups=len(ng),used=blocks,
        labels=sig(targets),weights=sig(weights),denominator=sig(denom),banks=masks,
        available_active=int((answers>0).sum()),available_weak=int((answers<0).sum()),
        selected_active=int((targets>0).sum()),selected_weak=int((targets<0).sum()))
    return fields,tail,targets,denom,weights,counts,summary


def fit_one(data):
    folder,pin,k,nthreads=data
    start=time.monotonic()
    registry=register(folder,pin)
    records,x=io.source()
    omission,held=records.roles.permission(x,(k,))
    demand(not omission[held].any() and not omission[15874], 'Training duty')
    answers=records.roles.outcomes(x,omission)
    demand(answers.shape==(int(omission.sum()),s.SIZE)and set(np.unique(answers))=={-1,0,1},
           'Unrecognized role data')
    dst=io.directory(io.HOME/io.token()/'deployment'/f'group{k}')
    with threadpool_limits(1,user_api='blas'), threadpool_limits(nthreads,user_api='openmp'):
        basic,context,y,den,gweight,counts,summary=select(folder,registry,k,x,omission,answers)
        ref=s.References(counts,io.SEED+k)
        with (dst/'frequency.npz').open('xb')as handle:
            np.savez_compressed(handle,count=counts)
        frequency=sha(dst/'frequency.npz')
        n=len(basic)
        observed=y!=0
        active=y>0
        weights=np.broadcast_to(gweight[:,None],y.shape)
        print('Selected training examples',k,n,summary['groups'],round(time.monotonic()-start,1),flush=True)
        specs={}
        for mode in METHODS:
            matrix=s.combine(basic,context,mode,59)
            report=mode=='exposure'
            sign=mode=='conditional'
            binary=report or sign or mode=='active'
            aims=observed if report else active if binary else active/den[:,None]
            available=observed if sign else slice(None)
            a=np.ascontiguousarray(matrix[available].reshape(-1,matrix.shape[-1]),dtype='f')
            del matrix
            target=np.ascontiguousarray(aims[available].reshape(-1),dtype='f')
            w=np.ascontiguousarray(weights[available].reshape(-1),dtype='f')
            demand(len(a)==len(target)==len(w) and np.all((target>=0)&(target<=1)) and
                   target.sum()>500 and np.isfinite(a).all() and w.min()>0,'Training support')
            steps=108 if sign else 170
            params=dict(objective='binary'if binary else'cross_entropy',metric='None',learning_rate=.055,
               num_leaves=17,min_data_in_leaf=52 if sign else 160,min_sum_hessian_in_leaf=1.1,
               max_bin=71,max_depth=6,max_delta_step=1.32,lambda_l2=3.7,
               feature_fraction=.7,num_threads=nthreads,deterministic=True,force_col_wise=True,
               seed=SEED+k,verbosity=-1)
            ts=lgb.Dataset(a,label=target,weight=w)
            booster=lgb.train(dict(params),ts,num_boost_round=steps)
            dstfile=dst/(mode+'.txt')
            with dstfile.open('xb')as fd:
                fd.write(booster.model_to_string().encode())
            restored=lgb.Booster(model_file=str(dstfile))
            probes=np.linspace(0,len(a)-1,609,dtype=int)[::-1]
            response=booster.predict(a[probes],num_threads=nthreads,raw_score=True)
            np.testing.assert_array_equal(restored.predict(a[probes],num_threads=1,raw_score=True),response)
            np.testing.assert_array_equal(restored.predict(a[probes[:1]],num_threads=1,raw_score=True),response[:1])
            demand(np.isfinite(response).all()and np.unique(response).size>1,'No informative fit')
            specs[mode]=dict(model=sha(dstfile),width=a.shape[1],learned=steps,objective=params['objective'],
                 samples=len(a),target=sig(target),test=sig(response))
            del ts,booster,restored,a,w,target
            gc.collect()
            print('Scorer fitted',k,mode,round(time.monotonic()-start,1),flush=True)
    heads={name:v['model']for name,v in specs.items()}
    metadata=dict(training=summary,held=sig(held),fold=k,exclusion=pin,
        frequency=frequency,rows=ref.n,shuffled=sig(ref.assignment),gaps=ref.gaps,
        features=sha(s.__file__),source=sha(__file__),scores=specs,
        memory_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,
        elapsed=time.monotonic()-start)
    proof=io.save(dst/'receipt.json',metadata)
    return k,dict(models=heads,frequency=frequency,shuffled=sig(ref.assignment),n=ref.n,receipt=proof)


def run(folder,pin):
    start=time.monotonic()
    registry=register(folder,pin)
    dest=io.directory(io.HOME/io.token())
    workers=int(os.environ['THREADS'])//4
    demand(4<=workers<=6,'Check CPU sharing')
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'))as pool:
        models=dict(pool.map(fit_one,[(folder,pin,k,workers)for k in range(4)]))
    demand(sorted(models)==list(range(4))and len({z['receipt']for z in models.values()})==4,
           'Incomplete fitted bank')
    card=dict(fitted=models,protocol=registry['protocol'],code=sha(__file__),features=sha(s.__file__),
       basis=io.PIN,stage=pin,folds=4,models=list(METHODS),width=s.WIDTH,targets=s.SIZE,
       sender=False,legacy_inputs=False,reference_seed=io.SEED)
    package=io.save(dest/'deployment/manifest.json',card)
    result=dict(package=package,folds=4,code=sha(__file__),inputs=pin,arms=list(METHODS),
        seconds=time.monotonic()-start,role_features=sha(io.__file__),legacy=False)
    print('Calibrated stage',package,io.save(dest/'summary.json',result),flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
