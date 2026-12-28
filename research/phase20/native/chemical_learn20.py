"""Fit independent two-role chemistry predictors. Keep training support private."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os,time,resource,sys,multiprocessing as mp
from threadpoolctl import threadpool_limits
import numpy as np
import chemical_measure20 as method
import tail_io20 as io
from tail_score20 import demand,sha,sig

PLAN=Path(__file__).with_name('DUAL_CHEMISTRY.md')


def formula(x,y):
    a=np.unpackbits(x,axis=2)
    b=np.unpackbits(y,axis=2)
    common=(a[:,None]&b[None]).sum(-1,dtype='i4')
    union=(a[:,None]|b[None]).sum(-1,dtype='i4')
    sim=np.divide(common,union,out=np.ones_like(common,dtype='d'),where=union>0)
    t=sum(sim[:,:,i]for i in range(5))*.2
    return np.floor(np.minimum(1.,.5*(t+t*t*t))*65535.+.5).astype('u2')


def pilot(engine,x):
    query=x[:17].copy()
    query[0]=0
    query[1]=255
    query[2]=query[1]
    query[3,2]=0
    expected=formula(query,query[:8])
    exact=engine.matrix(engine.pack(query),engine.pack(query[:8]),separate=False)
    np.testing.assert_array_equal(expected,exact)
    # Both an exact duplicate and a primary-only duplicate must be blocked.
    trick=query[4:5].copy()
    trick[:,1:]=255-trick[:,1:]
    for case in [query[3:4],trick]:
        try:engine.matrix(engine.pack(case),engine.pack(query))
        except (AssertionError,ValueError,RuntimeError)as err:
            demand('Development chemistry' in str(err),'Unexpected rejection')
        else:raise AssertionError('An identity was accepted')
    return int(exact.size)


def fit(job):
    pair,threads=job
    start=time.monotonic()
    key=method.tag(pair)
    records,x=io.source()
    allowed,hold=records.roles.permission(x,pair)
    known=records.roles.outcomes(x,allowed)
    rows=np.flatnonzero(allowed)
    demand(len(rows)+len(hold)==18323 and len(rows)>9000 and not np.isin(x.group[hold],x.group[rows]).any(),
           'Unexpected support')
    with threadpool_limits(threads,user_api='openmp'),threadpool_limits(threads,user_api='blas'):
        engine=method.Basis(threads)
        tests=pilot(engine,x.fp[rows[:17]])
        print('Verified',key,len(rows),tests,flush=True)
        model,note=method.fit(engine,x.fp[rows],known,pair)
        destination=io.HOME/io.token()/'support'/(key+'.npz')
        with destination.open('xb')as f:np.savez(f,**model)
        stamp=sha(destination)
        print('Fitted',key,stamp,round(time.monotonic()-start,2),flush=True)
        z,stats=method.evaluate(engine,x.fp[hold],model,test=True)
        for ids in [np.array([1]),np.array([0,4,2,4]),np.arange(11)[::-1]]:
            fresh,prior=method.evaluate(engine,x.fp[hold[ids]],model)
            np.testing.assert_array_equal(fresh,z[ids])
            np.testing.assert_array_equal(prior,stats)
        del model
        path=io.TMP/io.token()/(key+'.npz')
        with path.open('xb')as f:np.savez(f,q=hold,predicted=z,prior=stats)
        packet=sha(path)
    summary=dict(pair=list(pair),plan=sha(PLAN),basis=sha(method.__file__),kernel=method.FILE,
         head=sha(method.core.__file__),source=sha(io.__file__),support=sig(rows),
         receiver=sig(hold),axis=sig(np.flatnonzero(x.ok)),n=len(hold),tests=tests,vetoes=2,
         early=False,legacy=False,peer=False,weights=stamp,record=packet,words=sig(x.fp[hold]),
         sealed=sig(z),prior=sig(stats),**note,elapsed=time.monotonic()-start,
         peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
    identity=io.save(io.HOME/io.token()/(key+'.json'),summary)
    print('Finished',key,identity,round(summary['elapsed'],2),summary['peak_mib'],flush=True)
    return key,identity


def main():
    start=time.monotonic()
    home=io.directory(io.HOME/io.token())
    io.directory(home/'support')
    io.directory(io.TMP/io.token())
    threads=int(os.environ['THREADS'])//3
    demand(6<=threads<=8,'Expected 18-24 cores')
    with ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context('spawn'))as pool:
        roles=dict(pool.map(fit,[(pair,threads)for pair in method.PAIRS]))
    weights={}
    for name,value in roles.items():
        item=io.note(home/(name+'.json'),value)
        weights[name]=item['weights']
    digest=io.save(home/'support'/'manifest.json',dict(algorithm=sha(method.__file__),kernel=method.FILE,
        width=method.SIZE,plan=sha(PLAN),files=weights,policy='chemistry_on_training_complement'))
    receipt=io.save(home/'summary.json',dict(script=sha(__file__),plan=sha(PLAN),core=sha(method.__file__),
        roles=roles,deploy=digest,peers=False,previous_global_fit=False,elapsed=time.monotonic()-start))
    print('Sealed supports',receipt,digest,flush=True)


if __name__=='__main__':main()

