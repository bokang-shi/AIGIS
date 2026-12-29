"""Matched placement learner with two-role chemical supports and no incoming labels."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import gc,sys,time,os,resource,re,multiprocessing as mp
import numpy as np
from threadpoolctl import threadpool_limits
import lightgbm as lgb
import chemical_learn20 as origin
import chemical_measure20 as method
import error_scalar20 as core
import error_panel20 as surface
import tail_score20 as s
import tail_pack20 as packer
from chemical_learn20 import PLAN,io
from tail_score20 import sha,demand,sig

RANKERS=('rate','assigned','rotated','count')
BASE_MODEL='nTailFit/ff4eb520ecda8b03/345771.pbs-8/deployment'
BASE_HASH='0dc86adb0dcb26bb3340ea3c2ca7bdac29e0e238993bef03c75cbcb3b637707f'
BLOCKS='nTailPack/c9399369a8dbe982/345748.pbs-8'
REFERENCE='fb2db6f4779291012e7f276fe20545d737fccb0287bdaadf88a2b16551241957'


def roles(path,pin):
    demand(re.fullmatch('nKernel[A-Z]+/[0-9a-f]{16}/[0-9]+[.]pbs-8',path),'Incorrect first-stage package')
    record=io.note(io.HOME/path/'summary.json',pin)
    demand(not record['peers'] and not record['previous_global_fit'] and
           record['plan']==sha(PLAN) and record['script']==sha(origin.__file__)
           and record['core']==sha(method.__file__),'Unrecognized method')
    pack=io.note(io.HOME/path/'support'/'manifest.json',record['deploy'])
    demand(pack['kernel']==method.FILE and pack['plan']==sha(PLAN)and
           pack['algorithm']==sha(method.__file__)and
           set(pack['files'])==set(record['roles'])==set(map(method.tag,method.PAIRS)),
           'Incompatible supports')
    return record,pack


def prepare(path,record,pack,k,g,x,records,registry):
    pair=tuple(sorted((k,g)))
    key=method.tag(pair)
    code=io.note(io.HOME/path/(key+'.json'),record['roles'][key])
    train,held=records.roles.permission(x,pair)
    demand(code['weights']==pack['files'][key] and code['pair']==list(pair) and
           code['kernel']==method.FILE and code['basis']==sha(method.__file__)and
           code['head']==sha(core.__file__)and code['support']==sig(np.flatnonzero(train))and
           code['receiver']==sig(held)and code['words']==sig(x.fp[held]),'Different omission')
    bank=io.nested(records,x,k,g)
    position=np.searchsorted(held,bank.q)
    np.testing.assert_array_equal(held[position],bank.q)
    input=io.TMP/path/(key+'.npz')
    demand(sha(input)==code['record'],'Unexpected receiver packet')
    with np.load(input,allow_pickle=False)as f:
        np.testing.assert_array_equal(f['q'],held)
        predicted=f['predicted']
        stats=f['prior']
        demand(sig(predicted)==code['sealed']and sig(stats)==code['prior'],'Changed inference fields')
        predictions=predicted[position]
        del predicted
    prefix=f'k{k}g{g}'
    meta=io.note(io.HOME/BLOCKS/(prefix+'.json'),registry['records'][prefix])
    seed=io.SEED+101*k+g
    side,split=packer.disjoint_groups(x,bank.q,seed)
    demand(meta['clearance']==split and meta['stage']['training']==code['support']
           and not meta['labels']and meta['stage']['receiver']==sig(bank.q),'Different reference')
    source=io.TMP/BLOCKS/(prefix+'.npz')
    demand(sha(source)==meta['packet'],'Different reference data')
    with np.load(source,allow_pickle=False)as f:
        np.testing.assert_array_equal(f['q'],bank.q)
        fixed=f['ids']
        basics=f['features']
        calibration=f['calibration'][:,:,0].copy()
    def read(sl):
        return s.aligned({name:v[sl]for name,v in bank.head.items()},bank.names,bank.posterior[sl])
    width=s.WIDTH+core.BONUS
    target=np.empty((len(bank.q),width),'i2')
    values=np.empty((len(bank.q),width,178),'f2')
    static=np.empty((len(bank.q),width,10),'f2')
    local=np.empty((len(bank.q),width,2,25),'f2')
    for j,allowed in enumerate((side,~side)):
        support=np.flatnonzero(allowed)
        receiver=np.flatnonzero(~allowed)
        counts=np.zeros((s.SIZE,s.NL,s.BINS),'i4')
        for lo in range(0,len(support),s.BATCH):
            x0=read(support[lo:lo+s.BATCH])
            counts+=s.histogram(s.bins(s.probabilities(x0)))
        frequency=s.References(counts,seed+52+j)
        for lo in range(0,len(receiver),s.BATCH):
            ix=receiver[lo:lo+s.BATCH]
            offers=core.expansion(fixed[ix],predictions[ix],stats)
            frame=surface.surface(read(ix),offers.ids)
            extra=frequency.project(frame)
            np.testing.assert_array_equal(basics[ix],frame.values[:,:s.WIDTH])
            np.testing.assert_array_equal(calibration[ix],extra[:,:s.WIDTH])
            values[ix]=np.concatenate([frame.values,extra],axis=-1,dtype='f2')
            target[ix]=offers.ids
            static[ix]=offers.static
            local[ix]=offers.activity
    return bank.q,values,static,local,target,dict(role=g,support=record['roles'][key],
             reference=registry['records'][prefix],identities=sig(bank.q),candidates=sig(target))


def features(path,record,pack,k,x,records,training,approved,y):
    q=np.flatnonzero(training)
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
    registry=io.note(io.HOME/BLOCKS/'summary.json',REFERENCE)
    demand(previous['held']==sig(approved)and previous['training']['identities']==sig(q)
       and registry['operator']==sha(s.__file__)and registry['inputs']==sha(io.__file__)
       and registry['worker']==sha(packer.__file__)and not registry['trial'],'Different calibrators')
    for g in range(4):
        if g==k:continue
        rows,b,t,e,ids,meta=prepare(path,record,pack,k,g,x,records,registry)
        slot=np.searchsorted(q,rows)
        np.testing.assert_array_equal(q[slot],rows)
        demand(not read[slot].any()and (x.fold[rows]==g).all(),'Unsafe receiver')
        basic[slot],static[slot],activity[slot]=b,t,e
        target[slot]=y[slot[:,None],ids]
        read[slot]=True
        details[str(g)]=meta
        del b,t,e,ids
        print('Two-role receiver',k,g,len(rows),flush=True)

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
    rec,pack=roles(folder,pin)
    records,x=io.source()
    train,hold=records.roles.permission(x,(k,))
    labels=records.roles.outcomes(x,train)
    out=io.directory(io.HOME/io.token()/'deployment'/f'group{k}')
    with threadpool_limits(1,user_api='blas'),threadpool_limits(threads,user_api='openmp'):
        basic,static,activity,target,size,weights,details=features(folder,rec,pack,k,x,records,train,hold,labels)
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
    signed=io.save(out/'receipt.json',dict(records=details,fit=pin,manifest=rec['deploy'],
        models=models,held=sig(hold),support=sig(np.flatnonzero(train)),elapsed=time.monotonic()-start,
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024))
    return k,dict(models={a:t['model']for a,t in models.items()},coefficients=rec['deploy'],receipt=signed)


def run(folder,signature):
    start=time.monotonic()
    home=io.directory(io.HOME/io.token())
    models=io.directory(home/'deployment')
    threads=int(os.environ['THREADS'])//4
    demand(4<=threads<=6,'Unexpected CPU allocation')
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'))as pool:
        units=dict(pool.map(one,[(folder,signature,k,threads)for k in range(4)]))
    pin=io.save(models/'manifest.json',dict(models=units,mode=list(RANKERS),supervised=True,
        learner=sha(__file__),kernel=sha(method.__file__),features=sha(core.__file__),surface=sha(surface.__file__),
        history=BASE_HASH,previous=signature,plan=sha(PLAN),omissions=4,stage=folder))
    print('Kernel learner',pin,io.save(home/'summary.json',dict(approach=sha(PLAN),role_count=4,
       packet=pin,previous=signature,code=sha(__file__),elapsed=time.monotonic()-start)),flush=True)


if __name__=='__main__':run(*sys.argv[1:])

