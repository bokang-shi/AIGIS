"""Second-stage scoring on paired supervised-chemistry offers."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import gc,sys,time,os,resource,re,multiprocessing as mp
import numpy as np
from threadpoolctl import threadpool_limits
import lightgbm as lgb
import error_paired20 as cross
from error_paired20 import PLAN,io,s,core,surface
from tail_score20 import sha,demand,sig

RANKERS=('rate','assigned','rotated','count')
BASE_MODEL='nTailFit/ff4eb520ecda8b03/345771.pbs-8/deployment'
BASE_HASH='0dc86adb0dcb26bb3340ea3c2ca7bdac29e0e238993bef03c75cbcb3b637707f'


def roles(path,pin):
    demand(re.fullmatch('nErrLearn[A-Z]?/[0-9a-f]{16}/[0-9]+[.]pbs-8',path),
           'Incorrect first-stage package')
    record=io.note(io.HOME/path/'summary.json',pin)
    demand(not any(record[k]for k in ('peer','native','legacy')) and record['source']==cross.REFERENCE
      and record['plan']==sha(PLAN) and record['program']==sha(cross.__file__) and
      record['features']==sha(core.__file__)and record['surface']==sha(surface.__file__),
      'Different fitting protocol')
    return record['keys']


def features(path,record,k,x,training,approved,y):
    q=np.flatnonzero(training)
    demand(record['case_count']==len(q)==18323-len(approved)and record['maps']==6 and
        record['held']==sig(approved) and record['calibration']==sig(q),'Different exclusions')
    n=len(q)
    width=s.WIDTH+core.BONUS
    basic=np.empty((n,width,178),'f2')
    activity=np.empty((n,width,2,25),'f2')
    static=np.empty((n,width,10),'f2')
    target=np.empty((n,width),'i1')
    read=np.zeros(n,bool)
    details={}
    hist=io.note(io.HOME/BASE_MODEL/'manifest.json',BASE_HASH)
    item=hist['fitted'][str(k)]
    previous=io.note(io.HOME/BASE_MODEL/f'group{k}'/'receipt.json',item['receipt'])
    demand(previous['held']==record['held']and previous['training']['identities']==sig(q),
           'Different calibration support')
    for key,pin in record['records'].items():
        meta=io.note(io.HOME/path/(key+'.json'),pin)
        g=meta['issuer']
        idx=np.flatnonzero(x.clear&(x.fold==g))
        slot=np.searchsorted(q,idx)
        demand(meta['held']==k and meta['receiver']==sig(idx) and g!=k and
            not read[slot].any() and meta['basis']==previous['training']['used'][key]and
            meta['sources'][0]['support']==meta['sources'][1]['receiver']and
            meta['sources'][1]['support']==meta['sources'][0]['receiver'],'Unmatched halves')
        np.testing.assert_array_equal(q[slot],idx)
        incoming=io.TMP/path/(key+'.npz')
        demand(sha(incoming)==meta['packet'],'Corrupt calibration')
        with np.load(incoming,allow_pickle=False)as f:
            np.testing.assert_array_equal(f['q'],idx)
            for name,destination in (('basic',basic),('static',static),('activity',activity)):
                z=f[name]
                demand(sig(z)==meta['fields'][name]and np.isfinite(z).all(),'Changed channels')
                destination[slot]=z
                del z
            ids=f['ids']
            demand(ids.min()>=0 and ids.max()<s.SIZE and sig(ids)==meta['fields']['ids'],'Unknown target')
            for frame in ('assigned','rotated'):
                col=core.coordinates(frame)
                demand((np.diff(np.sort(ids[:,col]),axis=1)>0).all(),'Ambiguous proposals')
            target[slot]=y[slot[:,None],ids]
        read[slot]=True
        details[key]=dict(samples=len(slot),sha=pin)
    demand(read.all() and len(details)==3 and sig(target[:,:s.WIDTH])==previous['training']['labels'],
           'Unmatched scorers')
    size=np.maximum(1,(y>0).sum(1))
    _,owners,num=np.unique(x.group[q],return_inverse=True,return_counts=True)
    weights=(1.+num[owners]/46.)**(-.55)
    demand(previous['training']['weights']==sig(weights) and previous['training']['denominator']==sig(size),
           'Unexpected normalization')
    return basic,static,activity,target,size,weights,details


def one(args):
    folder,pin,k,threads=args
    start=time.monotonic()
    rec=roles(folder,pin)[str(k)]
    records,x=io.source()
    train,hold=records.roles.permission(x,(k,))
    labels=records.roles.outcomes(x,train)
    out=io.directory(io.HOME/io.token()/'deployment'/f'group{k}')
    with threadpool_limits(1,user_api='blas'),threadpool_limits(threads,user_api='openmp'):
        basic,static,activity,target,size,weights,details=features(folder,rec,k,x,train,hold,labels)
        print('Training',k,len(target),round(time.monotonic()-start,1),flush=True)
        models={}
        for arm in RANKERS:
            chosen=core.coordinates(arm)
            count=len(chosen)
            y=(target[:,chosen]>0)/size[:,None]
            data=None
            for lo in range(0,len(basic),192):
                rows=slice(lo,lo+192)
                z=core.design(basic[rows][:,chosen],static[rows][:,chosen],activity[rows][:,chosen],arm)
                demand(np.isfinite(z).all(),'Nonfinite values')
                if data is None:data=np.empty((len(basic),count,z.shape[-1]),'f')
                data[rows]=z
            sample=np.broadcast_to(weights[:,None],y.shape).copy()
            cfg=dict(objective='cross_entropy',metric='None',learning_rate=.055,
                num_leaves=17,min_data_in_leaf=160,min_sum_hessian_in_leaf=1.1,
                max_bin=71,max_depth=6,max_delta_step=1.32,lambda_l2=3.7,
                feature_fraction=.7,num_threads=threads,deterministic=True,force_col_wise=True,
                seed=875883+k,verbosity=-1)
            inputs=data.reshape(-1,data.shape[-1])
            dataset=lgb.Dataset(inputs,label=y.astype('f').ravel(),weight=sample.astype('f').ravel())
            model=lgb.train(cfg,dataset,num_boost_round=170)
            file=out/(arm+'.txt')
            with file.open('xb')as f:f.write(model.model_to_string().encode())
            restored=lgb.Booster(model_file=str(file))
            trial=inputs[np.linspace(0,len(inputs)-1,501,dtype=int)]
            forecast=model.predict(trial,num_threads=threads,raw_score=True)
            np.testing.assert_array_equal(forecast,restored.predict(trial,num_threads=1,raw_score=True))
            np.testing.assert_array_equal(forecast[:1],restored.predict(trial[:1],num_threads=1,raw_score=True))
            models[arm]=dict(model=sha(file),responses=sig(y),samples=len(inputs),channels=data.shape[-1],
                 offers=count,probe=sig(forecast))
            del dataset,model,restored,data,inputs
            gc.collect()
            print('Confirmed',k,arm,count,round(time.monotonic()-start,1),flush=True)
    signed=io.save(out/'receipt.json',dict(records=details,fit=pin,manifest=rec['packet'],
        models=models,held=rec['held'],support=rec['calibration'],elapsed=time.monotonic()-start,
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024))
    return k,dict(models={a:t['model']for a,t in models.items()},coefficients=rec['packet'],receipt=signed)


def run(folder,signature):
    start=time.monotonic()
    home=io.directory(io.HOME/io.token())
    models=io.directory(home/'deployment')
    threads=int(os.environ['THREADS'])//4
    demand(4<=threads<=6,'Unexpected CPU allocation')
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'))as pool:
        units=dict(pool.map(one,[(folder,signature,k,threads)for k in range(4)]))
    pin=io.save(models/'manifest.json',dict(models=units,mode=list(RANKERS),supervised=True,
        learner=sha(__file__),features=sha(core.__file__),surface=sha(surface.__file__),
        history=BASE_HASH,previous=signature,plan=sha(PLAN),omissions=4,stage=folder))
    print('Chemistry response',pin,io.save(home/'summary.json',dict(approach=sha(PLAN),role_count=4,
       packet=pin,previous=signature,code=sha(__file__),elapsed=time.monotonic()-start)),flush=True)


if __name__=='__main__':run(*sys.argv[1:])

