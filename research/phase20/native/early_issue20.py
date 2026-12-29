"""Issue the earlier posterior directly from previously approved molecular expressions.

No cached feature or outcome packet enters a prediction. The previous direct
chemistry rerun is read only after this runner seals each role.
"""
from pathlib import Path
import json,os,gc,time,resource
import numpy as np
from threadpoolctl import threadpool_limits
import early_kernel20 as core
import early_posterior20 as api
from early_kernel20 import require,sha

WEIGHTS='4beea93ef22947b42f4e3991d4ed15b55d5ca715665ad3962e7fca4b30d93bf5'
PACKAGE='nEarlyTrain/4cd3286cb5e85784/345638.pbs-8'
BANK='nEraIssueD/e3abb731e0a04ef9/344064.pbs-8/deployment'
BUILD='30eccdef667cf4f92b604237c02194c776a3e099c8ff04a0d6c6cc759650f5e4'
OLDER='nRawEarly/ee62523cc500a6ee/344667.pbs-8'
OLDPIN='023fb5749a550aaba66893b41fa014fafa4c270b142c18b9a2062495fcd48521'
ROLE=(876,882,880,880)


def save(dest,record):
    with dest.open('x')as h:
        json.dump(record,h,sort_keys=True,allow_nan=False,indent=2)
        h.write('\n')
    return sha(dest)


def packet(directory,key,data,c):
    out=directory/(str(key)+'.npz')
    with out.open('xb')as handle:
        np.savez_compressed(handle,**data)
    return dict(packet=sha(out),columns={k:c.sig(v)for k,v in data.items()})


def launch():
    started=time.monotonic()
    e=core.ready()
    import earlier_inputs20 as prior
    c=e.c
    require(c.REMOTE and c.THREADS>=10,'Earlier bank requires the private endpoint')
    root=Path(os.environ['XX'])/'results/native'
    dst=root/os.environ['UNIT']/os.environ['REL']/os.environ['PBS_JOBID']
    dst.mkdir(parents=True,exist_ok=False)
    card=c.note(root/PACKAGE/'summary.json',BUILD)
    require(card['weights']==WEIGHTS and card['earlier']==api.REFERENCE,'Fitted role mismatch')
    # The string archive supplies the cohort, group and identity routing only.
    path=Path(os.environ['XVIII'])/'inputs/fixed/prior_earlier.npz'
    with np.load(c.pin(path,prior.PRIOR),allow_pickle=False)as z:
        selected=np.flatnonzero(z['clean'])
        clear=z['clean'][selected]
        words=z['sm'][selected].astype(str)
        fold=z['fold'][selected]
        group=z['groups'][selected]
        cluster=z['cluster'][selected]
        targets=np.flatnonzero(z['ok'])
    with np.load(prior.earlier(),allow_pickle=False)as f:
        q=f['q']
    c.eq(q,selected+prior.START)
    with np.load(prior.aliases(),allow_pickle=False)as z:
        c.eq(np.flatnonzero(z['safe'][prior.START:]),selected)
        c.eq(z['eligible'],targets)
        c.eq(z['fold'][q],fold)
    require(len(q)==3518 and clear.all()and tuple(np.bincount(fold))==ROLE,
            'Unapproved roster')
    engine=api.Earlier(root/BANK,root/PACKAGE/'deployment',WEIGHTS,c.THREADS)
    c.eq(engine.axis,targets)
    proof(engine,e,words,clear,dst)
    samples={}
    all_fp=[]
    captures={}
    for k,n in enumerate(ROLE):
        idx=fold==k
        record=c.note(root/PACKAGE/'deployment'/f'group{k}'/'training.json',card['folds'][str(k)])
        require(record['draw']['training']==c.sig(q[~idx]) and record['draw']['omitted']==c.sig(q[idx]),
                'Wrong omitted role')
        require(all(not np.isin(values[idx],values[~idx]).any()for values in (group,cluster)),
                'Identity or study leak')
        result=engine.submit(words[idx].tolist(),clear[idx],role=k,batch=48)
        elapsed=time.monotonic()-started
        require(tuple(result.orders)==api.COLUMNS and result.posterior.shape==(n,2117,6)
                and result.posterior.dtype==np.float32 and np.isfinite(result.posterior).all(),
                'Incomplete raw prediction')
        for a in result.orders.values():
            require(a.shape==(n,10)and np.isin(a,targets).all()and
                    np.all(np.diff(np.sort(a,axis=1),axis=1)>0),'Invalid ordering')
        data=dict(q=q[idx],fold=fold[idx],clear=clear[idx],fp=result.fp,eligible=result.eligible,
                  posterior=result.posterior,names=np.array(result.names),**result.orders)
        samples[k]=packet(dst,k,data,c)
        samples[k].update(dict(role=k,n=n,weights=card['folds'][str(k)]))
        captures[k]={key:c.sig(v)for key,v in dict(**result.carrier,
                     **{x:y.astype('f')for x,y in result.head.items()},
                     q=q[idx],fp=result.fp,eligible=result.eligible,fold=fold[idx],clear=clear[idx]).items()}
        all_fp.append(e.original.hash_rows(np.ascontiguousarray(result.fp[:,0])))
        print('Raw posterior role',k,n,round(elapsed,2),samples[k]['packet'],flush=True)
        del data,result,record
        gc.collect()
    packets=save(dst/'ungraded.json',samples)
    old=c.note(root/OLDER/'summary.json',OLDPIN)
    verified=0
    for k,n in enumerate(ROLE):
        require(not any(np.isin(all_fp[k],all_fp[j]).any()for j in range(k)),
                'Primary fingerprint crosses held roles')
        u=old['blocks'][str(k)]['columns']
        for name,sig in captures[k].items():
            require(sig==u[name],'Earlier direct changed at '+name)
        verified+=len(captures[k])
    summary=dict(program=sha(__file__),service=sha(api.__file__),engine=sha(core.__file__),
             bank=core.REGISTERED,models=WEIGHTS,stage=PACKAGE,model_summary=BUILD,
             tests=sha(dst/'checks.json'),reference=OLDPIN,labels=0,approval='earlier',
             sealed=packets,blocks=samples,columns=list(api.COLUMNS),posterior=list(api.ORDER),
             rows=3518,alerts=14,verified=verified,targets=2117,fresh_strings=True,
             elapsed=time.monotonic()-started,memory_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
    print('Early confirmed',save(dst/'summary.json',summary),flush=True)


def proof(engine,e,words,clear,dst):
    pos=np.arange(0,len(words),len(words)//4)[:4]
    def predict(p,k):
        return engine.submit(words[p].tolist(),clear[p],batch=k)
    first=predict(pos,4)
    check={}
    for name,ix,step in [('single',[1],1),('reverse',[3,2,1,0],3),('repeat',[1,2,1,3,0],2)]:
        b=predict(pos[ix],step)
        e.c.eq(b.fp,first.fp[ix])
        e.c.eq(b.posterior,first.posterior[ix])
        for key,a in b.orders.items():e.c.eq(a,first.orders[key][ix])
        for key,a in b.head.items():e.c.eq(a,first.head[key][ix])
        check[name]=dict(ranks=len(ix)*10*len(api.COLUMNS),dense=b.posterior.size)
    try:
        engine.submit(words[pos[:1]].tolist(),np.zeros(1,bool))
    except ValueError as ex:
        require(str(ex)=='Unapproved incoming structures','Wrong veto failure')
    else:raise ValueError('Blocked receiver accepted')
    log=dict(model='mean',checks=check,blocked=True,reference=e.c.sig(first.posterior))
    print('Posterior checks',save(dst/'checks.json',log),flush=True)


if __name__=='__main__':
    with threadpool_limits(1,user_api='blas'):
        launch()
