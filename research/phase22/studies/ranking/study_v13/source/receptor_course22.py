"""Uncertainty and cohort transfer for exact annual receptor searches.

Use identical cluster draws on every policy. Each draw keeps all rows
of each sampled document or family of chemicals, including ties and
partial coverage. Each metric retains its own evaluation population.
"""
from receptor_assess22 import *
from concurrent.futures import ThreadPoolExecutor
def batch_random(seed,draws,groups,contrasts,ratio):
    table=np.column_stack((contrasts,ratio))
    n,k=table.shape
    rng=np.random.default_rng(seed)
    # Regular clustered bootstrap, n draws from n groups.
    index=rng.integers(n,size=(draws,n),dtype='i4')
    offsets=np.arange(draws,dtype='i8')[:,None]*n
    counts=np.bincount((offsets+index).ravel(),minlength=n*draws)
    x=counts.reshape(draws,n).astype('f8')@table
    den=x[:,contrasts.shape[1]:]
    assert (den>0).all()and n==groups
    return x[:,:contrasts.shape[1]]/den
def draws(primary,cluster,names,points,threads,size):
    unique,label=np.unique(cluster,return_inverse=True)
    label=label.ravel()
    totals=lambda x:np.bincount(label,weights=x,minlength=len(unique))
    fields=[];denominators=[];terms=[]
    for name in names:
        a,b=name.split('__')
        for key in ('map10','choice','a1','w1','a3','w3','a10','w10','recall10'):
            mask=applies(primary,key)
            numer=(points[b][key]-points[a][key])*mask
            fields.append(totals(numer))
            denominators.append(totals(mask.astype('f8')))
            terms.append((name,key,int(mask.sum())))
    values=np.column_stack(fields);counts=np.column_stack(denominators)
    estimates=values.sum(0)/counts.sum(0)
    seeds=np.random.SeedSequence(2583117+len(label)).spawn(size//64)
    assert len(unique)>=16 and size%64==0
    with threadpool_limits(limits=1,user_api='blas'),ThreadPoolExecutor(max_workers=threads)as pool:
        jobs=[pool.submit(batch_random,s,64,len(unique),values,counts)for s in seeds]
        outcome=np.concatenate([p.result()for p in jobs])
    assert outcome.shape==(size,len(terms))
    bounds=np.quantile(outcome,[.025,.975],axis=0)
    results={}
    for i,(arm,key,n)in enumerate(terms):
        table=results.setdefault(arm,{})
        table[key]=dict(n=n,effect=estimates[i],se=outcome[:,i].std(ddof=1),
           low=bounds[0,i],high=bounds[1,i],positive=np.mean(outcome[:,i]>0),
           negative=np.mean(outcome[:,i]<0))
    return dict(groups=len(unique),draws=size,forecast=digest(outcome),table=results)
def bootstrap(d,year,table,root,threads,draw_count):
    p=root/(str(year)+'_orders.npz')
    columns=[n for n in table['scores']]
    sealed=data(p,table['orders'],columns+['index','axis'])
    EQ(sealed.pop('axis'),d.axis)
    EQ(sealed.pop('index'),frame(d,year).index)
    bank=evaluate_bank(d,year)
    assert digest(bank.labels)==table['labels']
    metrics={k:score(bank,v)for k,v in sealed.items()}
    for name,policy in metrics.items():assert values(bank,policy)==table['scores'][name]
    paired_keys=[]
    for key in table['contrasts']:
        a,b=key.split('__')
        if any(b.endswith('_'+term)for term in ('blend','active','one','two','broad','duel')):
            paired_keys.append(key)
    ledger={}
    for unit,cluster in bank.clusters.items():
        if len(np.unique(cluster))<16:continue
        log('resampling',year,unit,len(paired_keys),draw_count)
        obj=draws(bank,cluster,paired_keys,metrics,threads,draw_count)
        for key,tests in obj['table'].items():
            for metric,t in tests.items():
                q=table['contrasts'][key]['all'][metric][unit]
                assert abs(t['effect']-q['delta'])<1.e-10
        ledger[unit]=obj
    return ledger
def run():
    p=argparse.ArgumentParser()
    p.add_argument('arms',nargs='+')
    p.add_argument('--years',nargs='+',type=int,default=[END,FUTURE])
    p.add_argument('--draws',type=int,default=4096)
    cfg=p.parse_args();torch.set_num_threads(1)
    d=registered();threads=int(os.environ['THREADS'])
    root,_=folder(os.environ['UNIT']);root.mkdir(exist_ok=True,parents=True)
    results={}
    for year in cfg.years:
        log('initial',year,cfg.arms)
        t=compute(d,cfg.arms,year,threads,root)
        t['bootstrap']=bootstrap(d,year,t,root,threads,cfg.draws)
        results[str(year)]=t
    ledger=dict(analyses=results,registry=d.pin,current=LATER,
        programs={k:sha(Path(__file__).with_name(k))for k in ('receptor_course22.py','receptor_assess22.py',
          'receptor_rank22.py','contest_metrics_late22.py','prospect_duel22.py','prospect_blindpair22.py')},
        command=vars(cfg),job=os.environ['PBS_JOBID'],version=os.environ['REL'])
    note=root/'contrasts.json.gz'
    atomic(note,lambda f:f.write(gzip.compress(json.dumps(ledger,sort_keys=True,allow_nan=False,default=native).encode(),mtime=0)))
    log('done',sha(note),note.stat().st_size)
if __name__=='__main__':run()
