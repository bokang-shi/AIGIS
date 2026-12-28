"""Matched placement learner with two-role chemical supports and no incoming labels."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import gc,sys,time,os,resource,re,multiprocessing as mp
import numpy as np
from threadpoolctl import threadpool_limits
import lightgbm as lgb
import chemical_train20 as matched
import chemical_axes20 as axes
from chemical_train20 import roles
import chemical_measure20 as method
import error_scalar20 as core
import error_panel20 as surface
import tail_score20 as s
import tail_pack20 as packer
import tail_io20 as io
from tail_score20 import sha,demand,sig

def prepare(path,record,pack,k,g,x,records,arm):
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

    seed=io.SEED+101*k+g
    side,split=packer.disjoint_groups(x,bank.q,seed)
    demand(bank.receipt['training']==code['support']and
           bank.receipt['receiver']==sig(bank.q),'Different reference')
    def read(sl):
        return axes.project({name:v[sl]for name,v in bank.head.items()},bank.names,bank.posterior[sl],arm)
    width=s.WIDTH+core.BONUS
    target=np.empty((len(bank.q),width),'i2')
    values=np.empty((len(bank.q),width,178),'f2')
    static=np.empty((len(bank.q),width,10),'f2')
    local=np.empty((len(bank.q),width,2,25),'f2')
    combined=np.zeros((s.SIZE,s.NL,s.BINS),dtype="i4")
    for j,allowed in enumerate((side,~side)):
        support=np.flatnonzero(allowed)
        receiver=np.flatnonzero(~allowed)
        counts=np.zeros((s.SIZE,s.NL,s.BINS),'i4')
        for lo in range(0,len(support),s.BATCH):
            x0=read(support[lo:lo+s.BATCH])
            counts+=s.histogram(s.bins(s.probabilities(x0)))
        combined+=counts
        frequency=s.References(counts,seed+52+j)
        for lo in range(0,len(receiver),s.BATCH):
            ix=receiver[lo:lo+s.BATCH]
            block=read(ix)
            initial=s.prepared(block)
            offers=core.expansion(initial.ids,predictions[ix],stats)
            frame=surface.surface(block,offers.ids)
            extra=frequency.project(frame)
            np.testing.assert_array_equal(initial.values,frame.values[:,:s.WIDTH])
            values[ix]=np.concatenate([frame.values,extra],axis=-1,dtype='f2')
            target[ix]=offers.ids
            static[ix]=offers.static
            local[ix]=offers.activity

    demand((combined.sum(-1)==len(bank.q)).all(),'Unexpected histogram size')
    return bank.q,values,static,local,target,combined,dict(role=g,support=record['roles'][key],
         split=split,upstream=bank.receipt,identities=sig(bank.q),candidates=sig(target),tails=sig(combined))


def features(path,record,pack,k,x,records,training,approved,y,restriction):
    q=np.flatnonzero(training)
    n=len(q)
    width=s.WIDTH+core.BONUS
    basic=np.empty((n,width,178),'f2')
    activity=np.empty((n,width,2,25),'f2')
    static=np.empty((n,width,10),'f2')
    target=np.empty((n,width),'i1')
    read=np.zeros(n,bool)
    details={}
    combined=np.zeros((s.SIZE,s.NL,s.BINS),dtype="i4")
    for g in range(4):
        if g==k:continue
        rows,b,t,e,ids,counts,meta=prepare(path,record,pack,k,g,x,records,restriction)
        combined+=counts
        slot=np.searchsorted(q,rows)
        np.testing.assert_array_equal(q[slot],rows)
        demand(not read[slot].any()and (x.fold[rows]==g).all(),'Unsafe receiver')
        basic[slot],static[slot],activity[slot]=b,t,e
        target[slot]=y[slot[:,None],ids]
        read[slot]=True
        details[str(g)]=meta
        del b,t,e,ids
        print('Two-role receiver',k,g,len(rows),flush=True)

    demand(read.all() and len(details)==3 and (combined.sum(-1)==len(q)).all() and not training[approved].any(),
           'Unmatched scorers')
    size=np.maximum(1,(y>0).sum(1))
    _,owners,num=np.unique(x.group[q],return_inverse=True,return_counts=True)
    weights=(1.+num[owners]/46.)**(-.55)
    return basic,static,activity,target,size,weights,details,combined


def one(args):
    folder,pin,k,restriction,threads=args
    start=time.monotonic()
    rec,pack=roles(folder,pin)
    records,x=io.source()
    train,hold=records.roles.permission(x,(k,))
    labels=records.roles.outcomes(x,train)
    out=io.directory(io.HOME/io.token()/'deployment'/restriction/f'group{k}')
    with threadpool_limits(1,user_api='blas'),threadpool_limits(threads,user_api='openmp'):
        basic,static,activity,target,size,weights,details,combined=features(folder,rec,pack,k,x,records,train,hold,labels,restriction)
        frequency=out/'frequency.npz'
        with frequency.open('xb')as fh:np.savez_compressed(fh,count=combined)
        print('Training',restriction,k,len(target),round(time.monotonic()-start,1),flush=True)
        models={}
        for arm in ['assigned']:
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
            print('Confirmed',restriction,k,arm,count,round(time.monotonic()-start,1),flush=True)
    signed=io.save(out/'receipt.json',dict(records=details,restriction=restriction,operator=sha(axes.__file__),scope=axes.AXES[restriction],fit=pin,manifest=rec['deploy'],
        frequency=sha(frequency),query_n=int(hold.size),size=sig(size),weights=sig(weights),
        models=models,held=sig(hold),support=sig(np.flatnonzero(train)),elapsed=time.monotonic()-start,
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024))
    return (restriction,k),dict(model=models['assigned']['model'],frequency=sha(frequency),receipt=signed)



def run(folder,signature):
    start=time.monotonic()
    home=io.directory(io.HOME/io.token())
    directory=io.directory(home/'deployment')
    references=axes.controls()
    cores=int(os.environ['THREADS'])
    demand(cores==24,'Twenty-four CPU threads required')
    for arm in axes.AXES:io.directory(directory/arm)
    tasks=[(folder,signature,k,arm,2)for arm in axes.AXES for k in range(4)]
    with ProcessPoolExecutor(max_workers=cores//2,mp_context=mp.get_context('spawn'))as pool:
        models=dict(pool.map(one,tasks))
    demand(len(models)==len(tasks),'Missing omission')
    names={arm:{k:models[arm,k]for k in range(4)}for arm in axes.AXES}
    receipt=io.save(directory/'manifest.json',dict(dataset=signature,plan=sha(axes.PLAN),
       meta=sha(axes.__file__),models=names,stage=folder,trained=True,labels=False,
       schema=references,learner=sha(__file__),previous=sha(matched.__file__)))
    note=dict(elapsed=time.monotonic()-start,manifest=receipt,plan=sha(axes.PLAN),arms=axes.AXES,
        posteriors=io.PRIOR,carriers=io.REGISTRATION,legacy=False,measurement_fields=False,
        reference=signature,roles=4,omitted_together=2)
    print('Rebuilt attribution',receipt,io.save(home/'summary.json',note),flush=True)


if __name__=='__main__':run(*sys.argv[1:])
