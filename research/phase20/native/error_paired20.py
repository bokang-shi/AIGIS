"""Fit chemistry-to-error functions on strictly separated cohorts.

Each coefficient fit sees observations for its own support half only.
Artifacts for fitting use local scratch. The serving packet retains only the
averaged compressed chemical coefficients and target-level moments.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from threadpoolctl import threadpool_limits
import gc,json,multiprocessing as mp,os,sys,time,resource
import numpy as np
import tail_io20 as io
import tail_score20 as s
import tail_pack20 as packer
from tail_score20 import sha,sig,demand
import error_scalar20 as core
import error_panel20 as surface

BLOCKS='nTailPack/c9399369a8dbe982/345748.pbs-8'
REFERENCE='fb2db6f4779291012e7f276fe20545d737fccb0287bdaadf88a2b16551241957'
PLAN=Path(__file__).with_name('RESIDUAL_PLAN.md')


def prepare(k,g,x,roles,registry):
    key=f'k{k}g{g}'
    code=io.note(io.HOME/BLOCKS/(key+'.json'),registry['records'][key])
    previous=io.TMP/BLOCKS/(key+'.npz')
    demand(sha(previous)==code['packet']and code['labels']==False,'Unexpected training features')
    bank=io.nested(roles,x,k,g)
    seed=io.SEED+101*k+g
    side,parts=packer.disjoint_groups(x,bank.q,seed)
    demand(parts==code['clearance']and bank.receipt['receiver']==code['stage']['receiver']
       and bank.receipt['training']==code['stage']['training'],'Unmatched background')
    n=len(bank.q)
    with np.load(previous,allow_pickle=False)as old:
        np.testing.assert_array_equal(old['q'],bank.q)
        ids=old['ids']
        earlier=old['features']
        prior=old['calibration'][:,:,0].copy()
    features=core.project(x.fp[bank.q])
    result={}
    coefficients=None
    moments=None
    notes=[]
    width=s.WIDTH+core.BONUS
    for j,permitted in enumerate([side,~side]):
        train=np.zeros_like(x.clear,dtype=bool)
        train[bank.q[permitted]]=True
        receiver=np.flatnonzero(~permitted)
        donor=np.flatnonzero(permitted)
        np.testing.assert_array_equal(np.flatnonzero(train),bank.q[donor])
        demand(((x.fold[train]==g)&(x.fold[train]!=k)).all()and not train[15874]and
               x.clear[train].all() and not np.isin(x.group[train],x.group[bank.q[receiver]]).any(),
               'Calibration alias')
        measured=roles.roles.outcomes(x,train)
        hist=np.zeros((s.SIZE,s.NL,s.BINS),'i4')
        response=np.empty((*measured.shape,core.OUTPUTS),'f')
        def read(sl):
            return s.aligned({a:v[sl]for a,v in bank.head.items()},bank.names,bank.posterior[sl])
        for lo in range(0,len(donor),s.BATCH):
            sl=slice(lo,lo+s.BATCH)
            inputs=read(donor[sl])
            response[sl]=core.responses(inputs,measured[sl])
            hist+=s.histogram(s.bins(s.probabilities(inputs)))
        rot,count=core.rotation(measured,core.SEED+101*k+g+j*769)
        weights,stats=core.ridge(features[donor],response,rot)
        del response
        source=s.References(hist,seed+52+j)
        if coefficients is None:
            coefficients=weights.copy()
            moments=stats.copy()
        else:
            coefficients+=weights
            moments+=stats
        for lo in range(0,len(receiver),s.BATCH):
            ix=receiver[lo:lo+s.BATCH]
            obj=surface.prepare(read(ix),features[ix],weights,stats,source,audit=(lo==0))
            np.testing.assert_array_equal(ids[ix],obj.ids[:,:s.WIDTH])
            np.testing.assert_array_equal(earlier[ix],obj.basic[:,:s.WIDTH,:133])
            np.testing.assert_array_equal(prior[ix],obj.basic[:,:s.WIDTH,133:])
            for name in ('ids','basic','activity','static'):
                v=getattr(obj,name)
                if name not in result:result[name]=np.empty((n,*v.shape[1:]),v.dtype)
                result[name][ix]=v
            del obj
        notes.append(dict(support=sig(bank.q[donor]),receiver=sig(bank.q[receiver]),rows=int(train.sum()),
            rotated_outside_class=count,permutation=sig(rot),coefficients=sig(weights),moment=sig(stats),
            active=int((measured>0).sum()),weak=int((measured<0).sum()),histogram=sig(hist)))
        del weights
    demand(result['ids'].shape==(n,width) and result['basic'].shape==(n,width,178)
           and np.isfinite(coefficients).all(),'Incomplete outputs')
    file=io.TMP/io.token()/(key+'.npz')
    with file.open('xb')as h:
        np.savez(h,q=bank.q,**result)
    card=dict(key=key,held=k,issuer=g,receiver=sig(bank.q),count=len(bank.q),sources=notes,
         basis=registry['records'][key],fields={a:sig(v)for a,v in result.items()},packet=sha(file))
    return coefficients,moments,card


def fit(task):
    k,threads=task
    start=time.monotonic()
    registry=io.note(io.HOME/BLOCKS/'summary.json',REFERENCE)
    demand(not registry['trial']and registry['operator']==sha(s.__file__) and
           registry['inputs']==sha(io.__file__)and registry['worker']==sha(packer.__file__)and
           registry['measurements']==0,'Different starting bank')
    roles,x=io.source()
    train,held=roles.roles.permission(x,(k,))
    directory=io.HOME/io.token()
    cards={}
    seen=0
    total=None
    with threadpool_limits(threads,user_api='blas'),threadpool_limits(threads,user_api='openmp'):
        for g in range(4):
            if g==k:continue
            fitted,moments,card=prepare(k,g,x,roles,registry)
            if total is None:
                total=fitted.copy()
                reference=moments.copy()
            else:
                total+=fitted
                reference+=moments
            seen+=card['count']
            cards[card['key']]=io.save(directory/(card['key']+'.json'),card)
            print('Cross fit',k,g,round(time.monotonic()-start,2),flush=True)
            del fitted
            gc.collect()
    demand(int(train.sum())==seen and len(cards)==3 and seen+len(held)==18323,'Wrong fold')
    path=directory/'coefficients'/f'chemistry{k}.npz'
    with path.open('xb')as f:
        np.savez(f,model=total/np.float32(6.),moments=reference/np.float32(6.))
    stats=dict(maps=6,case_count=seen,calibration=sig(np.flatnonzero(train)),held=sig(held),
        packet=sha(path),records=cards,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,
        elapsed=time.monotonic()-start)
    print('Ready',k,stats['packet'],flush=True)
    return k,stats


def run():
    start=time.monotonic()
    directory=io.directory(io.HOME/io.token())
    io.directory(directory/'coefficients')
    io.directory(io.TMP/io.token())
    threads=int(os.environ['THREADS'])//4
    demand(4<=threads<=6,'Unexpected resource grant')
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'))as pool:
        cards=dict(pool.map(fit,[(k,threads)for k in range(4)]))
    demand(len(cards)==4 and sum(c['case_count']for c in cards.values())==3*18323,'Missing role')
    proof=dict(program=sha(__file__),source=REFERENCE,plan=sha(PLAN),
        features=sha(core.__file__),surface=sha(surface.__file__),keys=cards,
        repeated_receivers=3,legacy=False,native=False,peer=False,seconds=time.monotonic()-start)
    print('Cross chemistry',io.save(directory/'summary.json',proof),flush=True)


if __name__=='__main__':run()

