"""Full catalogue response learning with crossed controls on chemistry and protein structure."""
import sys,time,gc,os
from types import SimpleNamespace as NS
import numpy as np
import lightgbm as lgb
import dual_graph20 as f
from dual_graph20 import d,c,w,wave,arc

FILES=f.FILES+('dual_train20.py','DUAL_FIT.md')
# Chemistry support variant, transfer graph, target and controls.
ARMS={
 'direct':(0,'','active'),
 'reverse':(1,'','active'),
 'independent':(2,'','active'),
 'moved':(0,'','shift'),
 'consensus':(0,'union','active'),
 'relocated':(0,'null_union','active'),
 'swapped':(1,'union','active'),
 'nullswap':(1,'null_union','active'),
 'separate':(2,'union','active'),
 'signed_null':(0,'union','shift'),
 'count':(0,'union','opportunity'),
 'protein':(0,'biology','active'),
 'scrambled':(0,'matched','active'),
 'panel':(0,'panel','active'),
 'exposure':(0,'union','report'),
 'conditional':(0,'union','sign'),
}
def packet(k):
    tag='dual_fit_A'
    return c.STORE/tag/f'fold{k}.json',c.MODEL/tag/f'fold{k}'
def open_cache(stamp):
    record=c.note(d.ROOT/'transferred.json',stamp)
    assert record['source']==c.code(f.FILES) and record['base']==f.SOURCE and not record['labels_opened']
    assert record['arms']==list(f.ARMS) and record['response_columns']==list(f.ROLES)
    graph=np.load(c.pin(d.CACHE/'transferred.npy',record['cache']),mmap_mode='r')
    assert graph.dtype==np.float16 and list(graph.shape)==record['shape']
    z,raw,gp=wave.archive(f.SOURCE)
    chem,x=f.chemistry(record['chemistry'])
    assert chem['queries']==c.sig(z['q']) and chem['eligibility']==c.sig(z['eligible'])
    return z,raw,gp,x,graph
def design(name,b,gp,chem,joined):
    method,graph,kind=ARMS[name]
    moved=kind=='shift'
    limited=kind=='opportunity'
    pos,neg=(9,10)if moved else(2,3)
    local=chem[...,method,:].astype('f')
    cols=[b,local[...,[0,1,11,12,13,14]]]
    if not limited:cols.append(local[...,[pos,neg]])
    if graph:
        a=gp[...,w.ARMS.index(graph),:].astype('f')
        r=joined[...,f.ARMS.index(graph),method,:].astype('f')
        cols.extend([a[...,[0,1,6,7,8,9]],r[...,:2]])
        if not limited:
            plus,minus=(4,5)if moved else(2,3)
            v=local[...,pos]-local[...,neg]
            numerator=r[...,plus]-r[...,minus]
            vote=a[...,plus]-a[...,minus]
            contrast=np.stack((v,numerator,vote,v-numerator,b[...,66]-b[...,67]-vote),axis=-1)
            cols.extend([a[...,[plus,minus]],r[...,[plus,minus]],contrast])
    out=np.concatenate(cols,axis=-1,dtype='f')
    if not np.isfinite(out).all():raise ArithmeticError(name)
    return out
def fit(v,k,home):
    q,t,y,weight,doc=arc.train_rows(v,k,False)
    b,gp=wave.demand(v,q,t)
    chem=v.chem[q,t]
    joint=v.graph[q,t]
    c.log('DUAL SELECTED',k,doc['count'],doc['labels'],c.sig(b))
    models={};records={}
    for key,(_,_,kind)in ARMS.items():
        sign=kind=='sign'
        selected=(y!=0)if sign else slice(None)
        labels=(y[selected]!=0 if kind=='report'else y[selected]>0).astype('f')
        mat=design(key,b,gp,chem,joint)[selected]
        assert 40<labels.sum()<len(labels)-20 and mat.ndim==2
        params=dict(objective='binary',metric='None',learning_rate=.067,max_delta_step=1.45,
                min_data_in_leaf=46 if sign else 175,num_leaves=13,max_depth=6,max_bin=67,
                min_sum_hessian_in_leaf=2.1,lambda_l2=4.5,deterministic=True,force_col_wise=True,
                feature_fraction=.7,num_threads=c.THREADS,seed=2801331+k,verbosity=-1)
        data=lgb.Dataset(mat,label=labels,weight=weight[selected])
        steps=92 if sign else 156
        trainer=lgb.train(dict(params),data,num_boost_round=steps)
        p=home/(key+'.txt')
        h=c.write(p,lambda out:out.write(trainer.model_to_string().encode()))
        m=lgb.Booster(model_file=str(c.pin(p,h)))
        r=np.linspace(0,len(labels)-1,447,dtype=int)[::-1]
        raw=trainer.predict(mat[r],raw_score=True,num_threads=c.THREADS)
        c.eq(raw,m.predict(mat[r],raw_score=True,num_threads=1))
        c.eq(raw[:1],m.predict(mat[r[:1]],raw_score=True,num_threads=1))
        models[key]=m
        records[key]=dict(h=h,rows=len(mat),columns=mat.shape[1],positive=labels.sum(),
                           rounds=steps,params=params,sample=c.sig(raw))
        del trainer,mat,data
        gc.collect();c.log('TWO-SIDED MODEL',k,key)
    return models,records,doc
def predict(models,raw,gp,chem,graph,threads):
    score=np.empty((*raw.shape[:2],len(ARMS)),dtype='f')
    b=wave.basis(raw)
    for j,key in enumerate(ARMS):
        matrix=design(key,b,gp,chem,graph)
        col=matrix.reshape(-1,matrix.shape[2])
        score[:,:,j]=models[key].predict(col,raw_score=True,num_threads=threads).reshape(raw.shape[:2])
    return score
def run(stamp):
    k=int(os.environ['SLOT'])-1
    assert 0<=k<4 and c.REMOTE
    receipt,home=packet(k)
    source=receipt.with_suffix('.npz')
    setup=dict(script=c.code(FILES),input=stamp,role=k,held_labels=0,groups=list(ARMS),
               legacy_route=False,sample_exclusion='outer',lgb=str(lgb.__version__),threads=c.THREADS)
    if receipt.exists():
        h=c.sha(receipt);u=c.note(receipt,h)
        assert u['setup']==setup
        for key,q in u['models'].items():c.pin(home/(key+'.txt'),q['h'])
        c.pin(source,u['packet'])
        c.log('DUAL CLOSED',k,h,u['packet']);return
    z,raw,gp,chem,joined=open_cache(stamp)
    engine=c.archive();x,_,q=c.roster(engine)
    c.eq(z['q'],q);c.eq(z['eligible'],x['eligible']);c.eq(z['fold'],x['fold'][q])
    tr,y,_=c.registered_training(engine,x,k)
    v=NS(g=x['groups'][q],train=tr[q],labels=y[q],x=raw,gp=gp,chem=chem,graph=joined,scores=z,fold=z['fold'])
    models,meta,doc=fit(v,k,home)
    held=np.flatnonzero(~v.train)
    assert (x['fold'][q[held]]==k).all()and not v.labels[held].any()
    scores=np.empty((len(held),c.S,len(ARMS)),'f2')
    t=time.perf_counter()
    for i in range(0,len(held),32):
        sl=slice(i,i+32)
        r=held[sl]
        data=tuple(a[r]for a in (raw,gp,chem,joined))
        y0=predict(models,*data,c.THREADS)
        scores[sl]=y0
        if i==0:
            for j in ([3,9,3,1],[0]):
                c.eq(y0[j],predict(models,*(u[j]for u in data),1))
        n=min(i+32,len(held))
        if i==0 or n%640==0 or n==len(held):
            c.log('DUAL SCORE',k,n,round((time.perf_counter()-t)*len(held)/n,1))
    assert np.isfinite(scores).all()
    h=c.store(source,dict(q=q[held],eligible=z['eligible'],names=list(ARMS),raw=scores),False)
    token=c.save(receipt,dict(setup=setup,models=meta,sample=doc,packet=h,positions=c.sig(q[held])))
    c.log('DUAL CLOSED',k,token,h)
if __name__=='__main__':
    with c.threadpool_limits(1,user_api='blas'):run(sys.argv[1])
