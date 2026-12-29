"""Issue the residual-control orders on already sealed raw chemistry only."""
from pathlib import Path
import os,sys,resource,time,multiprocessing as mp,re
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
import numpy as np
import error_live20 as live
import tail_io20 as io
from tail_score20 import demand,sig,sha

REFERENCE='nTailIssue/8a1a0c878e89b9c3/345785.pbs-8'
REFPIN='97053f6d1f15feb00deca75f1adc46da54bc7009673024174fe948f81ecc39ab'
ORIGINAL='e296372a90ddca031797eb800895bd14387d4ecf704e1969ae6e0bfe6f440157'
HIST='nTailFit/ff4eb520ecda8b03/345771.pbs-8/deployment'
RECIPE=Path(__file__).with_name('RESIDUAL_PLAN.md')


def bind(folder,h):
    demand(re.fullmatch(r'nErrFit[A-Z]?/[0-9a-f]{16}/[0-9]+\.pbs-8',folder),'Unexpected issuer')
    home=io.HOME/folder
    info=io.note(home/'summary.json',h)
    demand(info['approach']==sha(RECIPE) and info['role_count']==4,'Unrecognized fit')
    path=home/'deployment'
    spec=io.note(path/'manifest.json',info['packet'])
    v=io.note(io.HOME/spec['stage']/'summary.json',info['previous'])
    demand(v['plan']==sha(RECIPE)and not any(v[k]for k in ('legacy','native','peer'))and
      spec['features']==v['features']and spec['surface']==v['surface']and
      spec['previous']==info['previous'],'Wrong source')
    for k in range(4):
        demand(spec['models'][str(k)]['coefficients']==v['keys'][str(k)]['packet'],
              'Different coefficients')
    return (path,io.HOME/spec['stage']/'coefficients',io.HOME/HIST,info['packet']),v


def unit(task):
    folder,pin,k,threads=task
    timer=time.monotonic()
    mounts,meta=bind(folder,pin)
    workload=meta['keys'][str(k)]
    view=io.fresh(k)
    demand(workload['held']==sig(view.q.astype('i8')) and
           workload['case_count']+len(view.q)==18323,'Unprotected roles')
    first=io.note(io.HOME/io.POST/'summary.json',io.PIN)
    note=io.note(io.ROOT/'results'/io.RAW/f'{k}.json',first['roles'][str(k)]['receipt'])
    source=io.ROOT/'results'/io.RAW/f'{k}.npz'
    demand(sha(source)==note['answer']['packet'],'Different raw source')
    with np.load(source,allow_pickle=False)as f:
        np.testing.assert_array_equal(f['q'],view.q)
        fp=f['fp']
        demand(f['clear'].all()and sig(fp)==note['forecast']['columns']['fp']==
            note['answer']['columns']['fp'],'Alias or fingerprint changed')
    with threadpool_limits(1,user_api='blas'),threadpool_limits(threads,user_api='openmp'):
        app=live.Calibrator(*mounts,threads=threads,role=k)
        r=app.rank(fp,view.axis,view.head,view.names,view.posterior)
    proof=dict(fold=k,support=workload['case_count'],served=len(fp),q=sig(view.q),
        held=workload['held'],fingerprints=sig(fp),eligible=sig(view.axis),
        candidates=sig(r.candidates),orders={key:sig(v)for key,v in r.orders.items()},
        elapsed=time.monotonic()-timer,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
    print('Molecular errors',k,len(fp),round(proof['elapsed'],2),flush=True)
    return k,view.q,view.axis,r,proof


def run(folder,digest):
    started=time.monotonic()
    mounts,meta=bind(folder,digest)
    threads=int(os.environ['THREADS'])//4
    demand(4<=threads<=6 and os.environ['CUDA_VISIBLE_DEVICES']=='-1','CPU verification only')
    out=io.directory(io.HOME/io.token())
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'))as pool:
        parts=list(pool.map(unit,[(folder,digest,k,threads)for k in range(4)]))
    q=np.concatenate([p[1]for p in parts])
    order=np.argsort(q)
    q=q[order]
    np.testing.assert_array_equal(q,np.delete(np.arange(18324),15874))
    axis=parts[0][2]
    for p in parts:np.testing.assert_array_equal(axis,p[2])
    fold=np.concatenate([np.full(len(p[1]),p[0],'i1')for p in parts])[order]
    candidates=np.concatenate([p[3].candidates for p in parts])[order]
    answers={k:np.concatenate([p[3].orders[k]for p in parts])[order]for k in live.ORDERS}
    packet=out/'orders.npz'
    with packet.open('xb')as f:
        np.savez_compressed(f,q=q,eligible=axis,fold=fold,candidates=candidates,**answers)
    emitted=dict(weights=mounts[-1],training=digest,models=folder,origin=io.PIN,
        script=sha(__file__),live=sha(live.__file__),input=ORIGINAL,packet=sha(packet),
        layout={k:z[-1] for k,z in enumerate(parts)},approach=sha(RECIPE),orders=live.ORDERS,
        arms=live.RANKERS,peer=False,legacy=False,measurements=0)
    seal=io.save(out/'issued.json',emitted)
    # Verify the unchanged first 96 before any outcome checks.
    annotation=io.note(io.HOME/REFERENCE/'summary.json',REFPIN)
    prior=io.HOME/REFERENCE/'orders.npz'
    demand(sha(prior)==annotation['packet'],'Different control')
    with np.load(prior,allow_pickle=False)as f:
        np.testing.assert_array_equal(f['q'],q)
        np.testing.assert_array_equal(f['fold'],fold)
        np.testing.assert_array_equal(f['eligible'],axis)
        np.testing.assert_array_equal(f['candidates'],candidates[:,:96])
    for arm in live.RANKERS:
        cols=live.core.coordinates(arm)
        scope=candidates[:,cols]
        demand((np.diff(np.sort(scope),axis=1)>0).all()and np.isin(scope,axis).all(),'Repeated offers')
        for name in ([arm]if arm=='rate'else[arm,arm+'96']):
            take=scope if name==arm else scope[:,:96]
            demand((answers[name][:,:,None]==take[:,None,:]).any(2).all(),'Unexpected receptor')
    record=dict(**emitted,issued=seal,comparison=REFPIN,fixed_nominees=int(candidates[:,:96].size),
                elapsed=time.monotonic()-started)
    print('Molecular issuance',sha(packet),io.save(out/'summary.json',record),flush=True)


if __name__=='__main__':run(*sys.argv[1:])

