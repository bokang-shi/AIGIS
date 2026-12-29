"""Estimate joint active mass for an exact expected-AP list decoder.

For each receptor i known to be active in a training query, pair it with
every other nominee j. Weight this event by inverse complete active count.
The fitted probability that j is also active then estimates the ratio
E[Y_i Y_j / M] / E[Y_i / M]. M counts all active targets, even when some
are missing from the nomination list. The ordinary mass regressor already
estimates the denominator. A missing recorded hit is a retrieval absence.
The outcome here is not experimental inactivity.
"""
from receptor_contest22 import *
import receptor_merge22 as merger
import receptor_set22 as sets
import receptor_contest22 as contest
TRIALS=['real','shuffle','history','none']

def join(p,tables,arm,q,i,j):
    n=p.a
    a=p.x[q,i,:n]
    b=p.x[q,j,:n]
    va=p.voters[q,i];vb=p.voters[q,j]
    h=p.t[q,i];t=p.t[q,j]
    assert np.all(h!=t)
    cols=[a,b,b-a,va,vb,vb-va,np.sqrt(va*vb),p.context[q]]
    if arm!='none':
        channel=tables['shuffle'] if arm=='shuffle'else tables['real']
        start=3 if arm=='history'else 0
        cols.extend([channel[h,t,start:],channel[t,h,start:]])
    result=np.column_stack(cols).astype('f',copy=False)
    assert np.isfinite(result).all()
    return result

def fit(p,rows,tables,arm,site,protocol,threads,role):
    query,positive=np.nonzero(rows.truth>0)
    q=np.repeat(query,WIDTH-1)
    i=np.repeat(positive,WIDTH-1)
    j0=np.tile(np.arange(WIDTH-1),len(query))
    j=j0+(j0>=i)
    target=(rows.truth[q,j]>0).astype('f')
    total=rows.total[q]
    assert (total>=1).all()and np.all(rows.truth[q,i]>0)
    covered=(rows.truth>0).sum(1)
    assert target.sum()==(covered*(covered-1)).sum()
    assert np.all(covered<=rows.total)
    w=(rows.size[q].astype('f')**(-.27)/total).astype('f')
    w/=w.mean()
    config=dict(objective='binary',metric='None',max_bin=95,num_leaves=16,
       learning_rate=.063,force_col_wise=True,deterministic=True,verbosity=-1,
       feature_fraction=.79,lambda_l2=5.,min_data_in_leaf=83,num_threads=threads,seed=857644+role)
    steps=128
    start=time.monotonic()
    for left in range(0,len(q),26572):
        sl=slice(left,left+26572)
        block=join(p,tables,arm,q[sl],i[sl],j[sl])
        if not left:design=np.empty((len(q),block.shape[1]),'f')
        design[sl]=block
    data0=gb.Dataset(design,label=target,weight=w)
    model=gb.train(config,data0,num_boost_round=steps)
    assert model.current_iteration()==steps
    path=site/(arm+'.txt.gz')
    atomic(path,lambda stream:stream.write(gzip.compress(model.model_to_string().encode(),mtime=0)))
    note=site/(arm+'.json')
    record(note,dict(inputs=protocol,iterations=steps,settings=config,model=sha(path),
         label=digest(target),weight=digest(w),predictors=digest(design),shape=list(design.shape),
         training_queries=len(rows.truth),eligible=int((covered>0).sum()),multiple=int((covered>=2).sum()),
         conditional_events=len(query),coactive=int(target.sum()),receiver=digest(query),active=digest(positive)))
    log('trained',site.name,arm,len(q),int(target.sum()),round(time.monotonic()-start,2))
    return model,sha(note)

def project(p,tables,weights,threads):
    n=len(p.t);value=np.zeros((n,WIDTH,WIDTH,len(weights)),dtype='f2')
    i,j=np.nonzero(~np.eye(WIDTH,dtype=bool));denom=len(i)
    tick=time.monotonic()
    for left in range(0,n,92):
        right=min(n,left+92)
        count=right-left
        q=np.repeat(np.arange(left,right),denom)
        a=np.tile(i,count);b=np.tile(j,count)
        for index,(key,model)in enumerate(weights.items()):
            x=join(p,tables,key,q,a,b)
            y=model.predict(x,num_threads=threads)
            assert y.min()>=0. and y.max()<=1.
            value[q,a,b,index]=y
        if not left:log('projection-rate',right,n,round(time.monotonic()-tick,3))
    assert np.isfinite(value).all()
    return value

def one(d,mode,k,bank,links,tables,home,scratch,threads):
    site=home/(mode+str(k));site.mkdir(exist_ok=True,parents=True)
    z=assemble(verified('rkPanelA',mode,k),bank,EXTRA,'none')
    rows=truth(z)
    p=inputs(z,d,rows,links)
    meta=site/'protocol.json'
    record(meta,dict(mode=mode,role=k,training=digest(z.q[rows.fit]),held=digest(z.q[rows.test]),
        evidence=digest(z.x),candidate=digest(z.ids),origin=z.source,components=z.pins,
        labels=rows.proof,held_signs=0,terms=p.names[:p.anchor],controls=list(tables),
        registry=bank.references,columns=links.sources,implementation=sha(Path(__file__))))
    del z.x
    protocol=sha(meta)
    weights={};manifest={}
    for key in TRIALS:
        weights[key],manifest[key]=fit(p.train,rows,tables,key,site,protocol,threads,k)
        gc.collect()
    del p.train
    now=project(p.test,tables,weights,threads)
    out=dict(q=z.q[rows.test],ids=z.ids[rows.test],axis=z.axis,score=now)
    stamp=scratch/(mode+str(k)+'.npz')
    atomic(stamp,lambda f:np.savez(f,**out))
    ledger=site/'complete.json'
    record(ledger,dict(input=protocol,models=manifest,methods=TRIALS,atlas=sha(stamp),
       entries={k:digest(a)for k,a in out.items()},seconds=None))
    log('issued',mode,k,sha(ledger),list(now.shape))
    return sha(ledger)

def run():
    a=argparse.ArgumentParser();a.add_argument('modes',nargs='+',choices=['ind','joint'])
    cfg=a.parse_args()
    torch.set_num_threads(1)
    threads=int(os.environ['THREADS']);assert threads>=2
    home,temp=folder(os.environ['UNIT'])
    for path in (home,temp):path.mkdir(exist_ok=True,parents=True)
    d=registered()
    sources={key:interactions(d,mode)for key,mode in [('real','real'),('shuffle','shuffled')]}
    links=sources['real']
    assert links.sources[:3]==['sequence','domains','function']
    tables={k:x.matrix.numpy()for k,x in sources.items()}
    EQ(tables['real'][:,:,3:],tables['shuffle'][:,:,3:])
    previous={k:sha(Path(__file__).with_name(k))for k in ('receptor_merge22.py','receptor_contest22.py',
          'receptor_set22.py','corroborate_fit22.py','ap_conditional22.py')}
    receipts={}
    for mode in cfg.modes:
        origin='rkReachB'if mode=='ind'else'rkReachD'
        bank=archive(d,origin,threads)
        with threadpool_limits(limits=1,user_api='blas'),ThreadPoolExecutor(max_workers=2)as pool:
            jobs={str(k):pool.submit(one,d,mode,k,bank,links,tables,home,temp,threads//2)for k in range(4)}
            receipt={k:v.result()for k,v in jobs.items()}
        ledger=home/(mode+'.json')
        record(ledger,dict(steps=receipt,parameters=vars(cfg),job=os.environ['PBS_JOBID'],release=os.environ['REL'],
            database=LATER,origin=ARCHIVE,context=origin,registration=bank.references,
            code=previous,links={k:x.anchor for k,x in sources.items()},held_used=0))
        receipts[mode]=sha(ledger)
        log('verified',mode,sha(ledger))
        del bank
        gc.collect()
    record(home/'bundle.json',dict(program=sha(Path(__file__)),results=receipts))
    log('sealed',sha(home/'bundle.json'))
if __name__=='__main__':run()
