"""Earlier receptor kernels, donor-only and without any learner or label access."""
import time
import os
import json
from pathlib import Path
import resource
import numpy as np
from threadpoolctl import threadpool_limits
import early_kernel20 as core
from early_kernel20 import require,sha,TARGETS,PROFILES

STAMP='de2eb42e298608411fedaa61c3e5dc918fc04498adc4c5e5a5aaa52b08ffec9b'
CENSUS='nEraBank/7b3ab63a8c6b7129/343418.pbs-8'
EARLIER='nEraIssueD/e3abb731e0a04ef9/344064.pbs-8/deployment'
ROOT=Path(os.environ['XX'])/'results/native'
PLAN=Path(__file__).with_name('EARLY_GP_PLAN.md')


def clock(root):
    return root/os.environ['UNIT']/os.environ['REL']/os.environ['PBS_JOBID']


def stage(destination,data):
    with destination.open('x')as f:
        json.dump(data,f,sort_keys=True,indent=2,allow_nan=False,
            default=lambda x:x.item()if isinstance(x,np.generic)else x.tolist())
        f.write('\n')
    return sha(destination)


def earlier():
    engine=core.ready()
    import earlier_inputs20 as form
    import earlier_fit20 as training
    q=form.fields()
    x,record=training.cache(CENSUS,STAMP,q)
    return engine,form,training,q,x,record


def oracle(worker,x,fp):
    e=worker.engine
    controls=e.d.check(worker.local,fp)
    d=worker.local.project(fp[:2],2).astype('f2')
    y=core.witness(x[:2])
    local=worker.projected(x[:2],d)
    expected=worker.fields(x[[0]],fp[[0]])
    np.testing.assert_array_equal(local[:1],expected)
    repeat=worker.fields(x[[1,0,1]],fp[[1,0,1]])
    np.testing.assert_array_equal(repeat,local[[1,0,1]])
    _,gp,transfer=core.parts(local)
    grouped=np.concatenate((y,e.g.extract(d)),axis=2)
    verify={}
    for j,k in enumerate(e.g.ARMS):
        i=e.w.ARMS.index(k)
        gram=worker.bank[i]
        check=e.w.verify(gram,y)
        predicted=e.w.project(gram,e.g.given(e.w.select(y),grouped))
        slots=e.w.select(y).d
        rows=[(a,int(b))for a in range(2)for b in [slots[a,0],slots[a,2],slots[a,-1],0]]
        exact=e.w.reference(gram,grouped,rows)
        error=float(np.max(np.abs(predicted[tuple(np.asarray(rows).T)]-exact)))
        require(error<2.e-9,'Independent receiver solve failed')
        np.testing.assert_array_equal(np.concatenate((predicted[:,:,:6],predicted[:,:,-4:]),2).astype('f2'),gp[:,:,i])
        np.testing.assert_array_equal(predicted[:,:,6:-4].astype('f2').reshape(2,TARGETS,3,6),transfer[:,:,j])
        verify[k]=dict(**check,paired_error=error)
    base=core.chemistry_channels(x[:2])
    matrix={k:core.design(e,k,base,local).shape[-1]for k in PROFILES}
    return dict(ligand=controls,protein=verify,models=matrix,single=e.c.sig(expected),
                reordered=e.c.sig(repeat),combined=e.c.sig(local))


def run():
    begin=time.monotonic()
    e,form,_,q,x,record=earlier()
    out=clock(ROOT)
    out.mkdir(parents=True,exist_ok=False)
    fp=e.original.representation(q['words'])
    require(e.c.sig(fp)==record['packed']and fp.shape==(form.N,5,256),'Different regenerated chemistry')
    require(not e.c.REMOTE or e.c.THREADS>=12,'Insufficient workers')
    with threadpool_limits(1,user_api='blas'):
        worker=core.Historical(ROOT/EARLIER,threads=e.c.THREADS)
        e.c.eq(worker.eligible,q['eligible'])
        require(worker.registration.permitted(fp,q['clear']).all()and len(worker.local.z)==core.SIZE,
                'Unauthorised historical or query cohort')
        require(worker.record['assignment']==record['bank']['assignment'],'Changed sign reassignment')
        direct=worker.registration.scan(fp[:6],q['clear'][:6])
        e.c.eq(x[:6],direct)
        proof=oracle(worker,x,fp)
        manifest=dict(census=STAMP,cohort=e.c.sig(q['q']),column=e.c.sig(q['eligible']),
           groups=e.c.sig(q['groups']),assignment=e.c.sig(q['fold']),expressions=e.c.sig(fp),proof=proof,
           basis=core.REGISTERED,earlier_source=core.EARLY,solvers=core.SOLVERS,anchors=worker.record,
           labels=0,rows=len(q['q']),screens=14,roles=list(form.FOLDS),cases=core.SIZE,
           plan=sha(PLAN),module=sha(core.__file__),worker=sha(__file__),threads=e.c.THREADS)
        key=stage(out/'probe.json',manifest)
        print('Operator proof',key,round(time.monotonic()-begin,2),flush=True)
        location=clock(Path(os.environ['SCR'])/'native')
        location.mkdir(parents=True,exist_ok=False)
        dest=location/'responses.npy'
        y=np.lib.format.open_memmap(dest,mode='w+',dtype='f2',shape=(form.N,TARGETS,core.WIDTH))
        steps=2*e.c.THREADS
        for i in range(0,len(x),steps):
            sl=slice(i,min(i+steps,len(x)))
            y[sl]=worker.fields(x[sl],fp[sl])
            if i==0:
                require(e.c.sig(y[:2])==proof['combined'],'Operator geometry differed')
            if i%(8*steps)==0:
                print('Projected',sl.stop,round(time.monotonic()-begin,2),flush=True)
        y.flush()
        shape=list(y.shape)
        del y
        metadata=dict(**manifest,pilot=key,features=sha(dest),shape=shape,seconds=time.monotonic()-begin,
              memory_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
        print('Earlier GP fields',stage(out/'summary.json',metadata),flush=True)


if __name__=='__main__':
    run()

