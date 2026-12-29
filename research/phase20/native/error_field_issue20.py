"""Issue the residual-control orders on already sealed raw chemistry only."""
from pathlib import Path
import os,sys,resource,time,multiprocessing as mp,re
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
import numpy as np
import error_fields20 as live
import error_issue20 as prior
from error_issue20 import bind
import tail_io20 as io
from tail_score20 import demand,sig,sha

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


def run(folder,digest,stage,pin):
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
    scores={arm:np.concatenate([p[3].logits[arm]for p in parts])[order] for arm in live.RANKERS}
    fields=dict(q=q,eligible=axis,fold=fold,candidates=candidates,**scores)
    for arm,values in scores.items():
        ids=candidates[:,live.core.coordinates(arm)]
        demand(values.shape==ids.shape and np.isfinite(values).all(),'Malformed margin')
        chosen=np.take_along_axis(ids,live.select(values),axis=1)
        np.testing.assert_array_equal(chosen,answers[arm])
        if arm!='rate':
            shortlist=np.take_along_axis(ids,live.select(values[:,:96]),axis=1)
            np.testing.assert_array_equal(shortlist,answers[arm+'96'])
    packet=out/'scores.npz'
    with packet.open('xb')as sink:np.savez_compressed(sink,**fields)
    receipt=dict(weights=mounts[-1],model=folder,fit=digest,live=sha(live.__file__),
       source=sha(prior.live.__file__),script=sha(__file__),roles={k:z[-1]for k,z in enumerate(parts)},
       packet=sha(packet),fields={k:sig(v)for k,v in fields.items()},
       mapping={k:live.core.coordinates(k).tolist()for k in scores},
       outputs={k:sig(v)for k,v in answers.items()},peer=False,measurements=0)
    emitted=io.save(out/'issued.json',receipt)
    base=io.HOME/stage
    meta=io.note(base/'summary.json',pin)
    demand(meta['weights']==mounts[-1]and meta['live']==receipt['source']and
           sha(base/'orders.npz')==meta['packet'],'Wrong reference')
    with np.load(base/'orders.npz',allow_pickle=False)as f:
        for k in ['q','fold','eligible','candidates']:np.testing.assert_array_equal(fields[k],f[k])
        for k,v in answers.items():np.testing.assert_array_equal(f[k],v)
    signed=io.save(out/'summary.json',dict(**receipt,issued=emitted,reference=pin,order=meta['packet'],
                         ranks=sum(v.size for v in answers.values()),elapsed=time.monotonic()-started))
    print('Margins',signed,receipt['packet'],flush=True)


if __name__=='__main__':run(*sys.argv[1:])

