"""Issue each strictly restricted model. No outcome table enters this process."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys,os,time,resource,re,multiprocessing as mp
import numpy as np
from threadpoolctl import threadpool_limits
import chemical_axes20 as axes
import chemical_projection20 as service
import tail_io20 as io
from tail_score20 import sig,sha,demand,WIDTH,RAW

ORIGINAL='nDualIssue/0fc05e2e67295671/346190.pbs-8'
PREVIOUS='27331c99b87ba94c4eb9429d1f2468c582a3accf3a83046076e35db3fc54bc9c'
UNRESTRICTED=('retained','retained96')


def open_fit(name,pin):
    demand(re.fullmatch('nAxisFit[A-Z]?/[a-f0-9]{16}/[0-9]+[.]pbs-8',name),'Unverified fit')
    root=io.HOME/name
    note=io.note(root/'summary.json',pin)
    models=root/'deployment'
    manifest=io.note(models/'manifest.json',note['manifest'])
    demand(note['arms']==axes.AXES and not note['legacy']and not note['measurement_fields'] and
           manifest['schema']==axes.controls()and note['plan']==manifest['plan']==sha(axes.PLAN) and
           manifest['meta']==sha(axes.__file__) and manifest['dataset']==note['reference'] and
           note['roles']==4 and note['omitted_together']==2,'Unrecognized placement learner')
    basis=io.HOME/manifest['stage']
    history=io.note(basis/'summary.json',note['reference'])
    demand(history['deploy']==service.SUPPORT and not history['previous_global_fit']and
           not history['peers'],'Wrong molecular kernel')
    return note,manifest,(models,basis/'support',note['manifest'])


def unit(task):
    folder,pin,k,threads=task
    t0=time.monotonic()
    note,manifest,parameters=open_fit(folder,pin)
    pieces=io.fresh(k)
    authority=io.note(io.HOME/io.POST/'summary.json',io.PIN)
    reference=io.note(io.ROOT/'results'/io.RAW/f'{k}.json',authority['roles'][str(k)]['receipt'])
    source=io.ROOT/'results'/io.RAW/f'{k}.npz'
    demand(sha(source)==reference['answer']['packet'],'Inconsistent raw fields')
    with np.load(source,allow_pickle=False)as f:
        np.testing.assert_array_equal(pieces.q,f['q'])
        fp=f['fp']
        demand(f['clear'].all()and sig(fp)==reference['answer']['columns']['fp']==
               reference['forecast']['columns']['fp'],'Unapproved or misaligned chemistry')
    supports=set()
    for arm in axes.AXES:
        current=manifest['models'][arm][str(k)]
        fact=io.note(parameters[0]/arm/f'group{k}'/'receipt.json',current['receipt'])
        demand(fact['scope']==axes.AXES[arm] and fact['held']==sig(pieces.q.astype('i8'))and
               fact['manifest']==service.SUPPORT and fact['operator']==sha(axes.__file__)and
               fact['query_n']==len(fp)and fact['frequency']==current['frequency']and
               fact['models']['assigned']['model']==current['model']and
               set(map(int,fact['records']))==set(range(4))-{k},'Improper role')
        supports.add((fact['support'],fact['size'],fact['weights']))
    demand(len(supports)==1,'Different role normalization')
    with threadpool_limits(1,user_api='blas'),threadpool_limits(threads,user_api='openmp'):
        app=service.Bench(*parameters,threads=threads,role=k,arms=tuple(axes.AXES))
        r=app.rank(fp,pieces.axis,pieces.head,pieces.names,pieces.posterior)
        ix=np.linspace(0,len(fp)-1,4,dtype=int)[::-1]
        # Eliminate even the unused columns physically in a separate caller.
        test=service.Bench(*parameters,threads=threads,role=k,arms=('direct',))
        direct=pieces.names.index('direct')
        f=test.rank(fp[ix],pieces.axis,{a:b[ix]for a,b in pieces.head.items()},
                    ('direct',),pieces.posterior[ix][:,:,[direct]])
        for a,b in [(f.logits,r.logits),(f.orders,r.orders),(f.offers,r.offers)]:
            for key in a:np.testing.assert_array_equal(a[key],b[key][ix])
    proof=dict(k=k,held=sig(pieces.q.astype('i8')),approved=len(fp),examples=len(ix),
         scores={name:sig(z)for name,z in r.logits.items()},
         nominees={name:sig(z)for name,z in r.offers.items()},
         answers={name:sig(z)for name,z in r.orders.items()},
         time=time.monotonic()-t0,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
    print('Reissued',k,len(fp),round(proof['time'],2),flush=True)
    return k,pieces.q,pieces.axis,r,proof


def run(folder,pin):
    start=time.monotonic()
    home=io.directory(io.HOME/io.token())
    meta,reference,params=open_fit(folder,pin)
    threads=int(os.environ['THREADS'])//4
    demand(4<=threads<=6 and os.environ['CUDA_VISIBLE_DEVICES']=='-1','Require CPU only')
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'))as pool:
        parts=list(pool.map(unit,[(folder,pin,k,threads)for k in range(4)]))
    axis=parts[0][2]
    for p in parts:np.testing.assert_array_equal(p[2],axis)
    q=np.concatenate([p[1]for p in parts])
    ix=np.argsort(q)
    q=q[ix]
    np.testing.assert_array_equal(q,np.delete(np.arange(18324),15874))
    fold=np.concatenate([np.full(len(p[1]),p[0],'i1')for p in parts])[ix]
    out=dict(q=q,fold=fold,eligible=axis)
    for key in axes.AXES:
        for name,where in [('offers_', 'offers'),('logits_','logits')]:
            out[name+key]=np.concatenate([getattr(p[3],where)[key]for p in parts])[ix]
        for tag in (key,key+'96'):
            out[tag]=np.concatenate([p[3].orders[tag]for p in parts])[ix]
            depth=WIDTH if tag!=key else service.WIDTH
            covered=out['offers_'+key][:,:depth]
            rows=service.select(out['logits_'+key][:,:depth])
            np.testing.assert_array_equal(np.take_along_axis(covered,rows,axis=1),out[tag])
    file=home/'orders.npz'
    with file.open('xb')as f:np.savez(f,**out)
    issued=dict(script=sha(__file__),service=sha(service.__file__),activation=sha(axes.__file__),
         origin=folder,fit=pin,weights=meta['manifest'],written=sha(file),
         plan=sha(axes.PLAN),channels=axes.AXES,keys={a:sig(v)for a,v in out.items()},
         fields={str(p[0]):p[4]for p in parts},raw=io.PIN,legacy=False,labels=False,earlier=False)
    seal=io.save(home/'issued.json',issued)
    # After sealing, audit against the previous fully aligned and control model.
    old=io.note(io.HOME/ORIGINAL/'summary.json',PREVIOUS)
    older=io.HOME/ORIGINAL/'scores.npz'
    orders=io.HOME/ORIGINAL/'orders.npz'
    demand(sha(older)==old['scores'] and sha(orders)==old['packet'],'Incorrect baseline')
    with np.load(older,allow_pickle=False)as f,np.load(orders,allow_pickle=False)as v:
        for item in ['q','fold','eligible']:
            np.testing.assert_array_equal(out[item],f[item])
            np.testing.assert_array_equal(out[item],v[item])
        cols=old['mapping']['assigned']
        exposure=out['offers_retained']!=f['candidates'][:,cols]
        changes={tag:int(np.sum(out[tag]!=v[tag.replace('retained','assigned')])) for tag in UNRESTRICTED}
        gap=np.abs(out['logits_retained']-f['assigned'])
        checks=dict(changed=changes,offers=int(exposure.sum()),different_logits=int((gap!=0).sum()),
             maximum_gap=float(gap.max()))
    print('Retained parity',checks,flush=True)
    summary=dict(**issued,sealed=seal,previous=PREVIOUS,reproduction=checks,seconds=time.monotonic()-start)
    result=io.save(home/'summary.json',summary)
    demand(not any(changes.values())and not exposure.any(),'Unmatched original controls')
    print('Ablation issuance',result,flush=True)


if __name__=='__main__':run(*sys.argv[1:])
