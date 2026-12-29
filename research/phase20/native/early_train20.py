"""Role-disjoint earlier posterior. Only the training positions reach assay storage."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import time,json,gc,re,resource,multiprocessing as mp
import numpy as np
import lightgbm as lgb
from threadpoolctl import threadpool_limits
import early_kernel20 as core
import early_cells20 as cells
from early_kernel20 import require,sha,TARGETS,PROFILES

SAMPLING=1476098
PLAN=Path(__file__).with_name('EARLY_GP_PLAN.md')


def reservoir(engine,q,index,sign,x,packed,k):
    """Include all observed rows and oversample high-coverage alternatives."""
    rng=np.random.default_rng(SAMPLING+k)
    _,g,counts=np.unique(q['groups'][index],return_inverse=True,return_counts=True)
    size=counts[g]
    result=[]
    for lo in range(0,len(index),48):
        sl=slice(lo,lo+48)
        block=index[sl]
        n=len(block)
        base=core.chemistry_channels(x[block])
        # The four coverage priorities are unchanged from the rebuilt earlier
        # census. Maxima, selection and sampling all stay within a molecule.
        strength=core.witness(x[block])[:,:,:4]
        rank=np.argsort(-strength,axis=1,kind='stable')[:,:23,:]
        pressure=np.full((n,TARGETS),.016,'f')
        r=np.arange(n)[:,None]
        pressure[r,rank.reshape(n,-1)]=.145
        pressure[r,rank[:,:7].reshape(n,-1)]=.55
        z=sign[sl]
        pressure[z!=0]=1.
        a,b=np.nonzero(rng.random(pressure.shape,dtype='f')<pressure)
        w=((1.+size[sl][a]/46.)**(-.55)/pressure[a,b]).astype('f')
        result.append((block[a],b,z[a,b],w,base[a,b]))
    h,t,y,w,original=[np.concatenate(u)for u in zip(*result)]
    del result
    require((q['fold'][h]!=k).all() and np.count_nonzero(y)==np.count_nonzero(sign),
            'Omitted role leaked or measurement absent')
    require(not np.isin(q['groups'][h],q['groups'][q['fold']==k]).any() and
            not np.isin(q['cluster'][h],q['cluster'][q['fold']==k]).any(),
            'Cross-omission identity or group')
    require(np.isfinite(w).all()and w.min()>0 and np.isfinite(original).all(),
            'Bad design values')
    sig=engine.c.sig
    docs=dict(count=len(y),counts=np.bincount(y.astype(int)+1).tolist(),rows=sig(h),columns=sig(t),
        training=sig(q['q'][index]),omitted=sig(q['q'][q['fold']==k]),class_sign=sig(y),
        weight=sig(w),seed=SAMPLING+k,group_count=len(counts),n=len(index))
    return original,packed[h,t],y,w,docs


def train(params):
    k,folder,pin,nthreads=params
    start=time.monotonic()
    e,form,training,q,x,record=cells.earlier()
    out=cells.clock(cells.ROOT)/'deployment'/f'group{k}'
    out.mkdir(parents=True,exist_ok=False)
    source,d=source_packet(folder,pin,e,q,record,verify=False)
    # Registry bits were checked in earlier() and their omitted records here.
    idx,info=training.observations(q,k)
    with threadpool_limits(1,user_api='blas'),threadpool_limits(nthreads,user_api='openmp'):
        base,feature,y,weight,draw=reservoir(e,q,idx,info['y'],x,source,k)
        print('Selected',k,len(y),draw['counts'],round(time.monotonic()-start,2),flush=True)
        doc={}
        for key in PROFILES:
            kind=e.train.ARMS[key][-1]
            selected=(y!=0)if kind=='sign'else slice(None)
            labels=((y[selected]!=0)if kind=='report'else(y[selected]>0)).astype('f')
            matrix=core.design(e,key,base[selected],feature[selected])
            require(labels.sum()>40 and len(labels)-labels.sum()>20 and matrix.ndim==2,
                    'Insufficient training support')
            settings=dict(objective='binary',metric='None',learning_rate=.067,max_delta_step=1.45,
                min_data_in_leaf=46 if kind=='sign'else 175,num_leaves=13,max_depth=6,max_bin=67,
                min_sum_hessian_in_leaf=2.1,lambda_l2=4.5,deterministic=True,force_col_wise=True,
                feature_fraction=.7,num_threads=nthreads,seed=core.SEED+k,verbosity=-1)
            data=lgb.Dataset(matrix,label=labels,weight=weight[selected])
            steps=92 if kind=='sign'else 156
            model=lgb.train(dict(settings),data,num_boost_round=steps)
            path=out/(key+'.txt')
            with path.open('xb')as fd:
                fd.write(model.model_to_string().encode('utf-8'))
            digest=sha(path)
            copy=lgb.Booster(model_file=str(path))
            rows=np.linspace(0,len(matrix)-1,447,dtype=int)[::-1]
            values=model.predict(matrix[rows],raw_score=True,num_threads=nthreads)
            e.c.eq(values,copy.predict(matrix[rows],raw_score=True,num_threads=1))
            e.c.eq(values[:1],copy.predict(matrix[rows[:1]],raw_score=True,num_threads=1))
            require(np.isfinite(values).all() and len(np.unique(values))>1,'Noninformative replay')
            doc[key]=dict(sha=digest,positive=int(labels.sum()),n=len(labels),width=matrix.shape[-1],
                      seed=settings['seed'],rounds=steps,test=e.c.sig(values))
            del model,copy,matrix,data
            gc.collect()
            print('Verified',k,key,round(time.monotonic()-start,2),flush=True)
    record=dict(role=k,draw=draw,counts=info['counts'],models=doc,
           input=pin,measurements=training.HISTORY,elapsed=time.monotonic()-start,
           memory_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
    return k,cells.stage(out/'training.json',record),doc


def source_packet(folder,pin,e,q,base,verify=True):
    require(re.fullmatch(r'nEarlyGP[A-Z]?/[0-9a-f]{16}/[0-9]+\.pbs-8',folder),
            'Unknown build')
    d=e.c.note(cells.ROOT/folder/'summary.json',pin)
    require(d['plan']==sha(PLAN)and d['module']==sha(core.__file__)and d['worker']==sha(cells.__file__)
            and d['census']==cells.STAMP and d['labels']==0 and d['rows']==3518
            and d['cases']==core.SIZE and d['basis']==core.REGISTERED
            and d['expressions']==base['packed'],'Unknown earlier-only fields')
    for name,field in [('cohort','q'),('column','eligible'),('groups','groups'),('assignment','fold')]:
        require(d[name]==e.c.sig(q[field]),'Rolled registry')
    path=Path(cells.os.environ['SCR'])/'native'/folder/'responses.npy'
    if verify:require(sha(path)==d['features'],'Corrupt earlier kernel')
    z=np.load(path,allow_pickle=False,mmap_mode='r')
    require(z.shape==(3518,TARGETS,core.WIDTH) and z.dtype==np.float16
            and e.c.sig(z[:2])==d['proof']['combined'],'Wrong feature layout')
    return z,d


def run(folder,pin):
    start=time.monotonic()
    e,form,training,q,x,base=cells.earlier()
    source,d=source_packet(folder,pin,e,q,base)
    out=cells.clock(cells.ROOT)
    deploy=out/'deployment'
    deploy.mkdir(parents=True,exist_ok=False)
    nthreads=e.c.THREADS//4
    require(4<=nthreads<=8,'Check parallel allocation')
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'))as executor:
        fitted=list(executor.map(train,[(k,folder,pin,nthreads)for k in range(4)]))
    require([k for k,*_ in fitted]==list(range(4)), 'Missing analytical role')
    # Re-check the data used by all workers after writing the last role.
    require(sha(source.filename)==d['features']and sha(x.filename)==base['array'],
            'Source changed during computation')
    roles={str(k):{name:v['sha']for name,v in models.items()}for k,_,models in fitted}
    card=dict(plan=sha(PLAN),build=pin,early=core.REGISTERED,source=sha(core.__file__),
        fit=sha(__file__),eligible=e.c.sig(q['eligible']),primary=d['anchors']['primary'],
        controls=d['anchors']['controls'],assignment=d['anchors']['assignment'],
        kernel=e.w.BIOLOGY,roles=roles,axis='earlier',legacy_inputs=False,all_development=False,
        earlier_source=core.EARLY,solvers=core.SOLVERS)
    package=cells.stage(deploy/'manifest.json',card)
    main=dict(earlier=pin,weights=package,folds={str(k):receipt for k,receipt,_ in fitted},
             checks=len(PROFILES)*4,threads=nthreads*4,elapsed=time.monotonic()-start,
             memory_mib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss//1024)
    print('Earlier weights',package,cells.stage(out/'summary.json',main),flush=True)


if __name__=='__main__':
    import sys
    run(*sys.argv[1:])
