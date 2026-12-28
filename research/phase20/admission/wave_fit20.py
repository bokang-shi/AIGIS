"""Map-independent scoring, query-conditional GP evidence and matched controls."""
from types import SimpleNamespace as NS
import gc,os,sys,time
import numpy as np
import lightgbm as lgb
import admit20 as c
import arc20 as arc
import wave20 as w
import wave_build20 as wb
SCHEMA={name:(name,'active')for name in w.ARMS}
SCHEMA.update(dict(direct=('-', 'active'),rotation=('biology','rotated'),
                   coverage=('biology','exposure'),report=('union','report'),sign=('union','sign')))
SCRIPT=tuple(dict.fromkeys(wb.SCRIPT+('wave_fit20.py','WAVEFIT.md')))
def home(probe):return c.STORE/('wave_fit_probe'if probe else'wave_fit_A')
def weights(k,probe=False):return c.MODEL/home(probe).name/f'role{k}'
def archive(stamp):
    g=c.note(w.HOME/'receipt.json',stamp)
    assert g['no_labels']and not g['pilot'] and g['script']==c.code(wb.SCRIPT)
    assert g['history']==wb.f.HISTORY and g['matrix']==w.BIOLOGY and g['source']==w.STAMP
    assert g['keys']==list(w.ARMS) and g['fields']==list(w.FIELDS)
    z,x,h=arc.archive(w.STAMP)
    assert g['roster']==c.sig(z['q']) and g['support']==c.sig(z['support'])
    t=np.load(c.pin(w.CACHE/'predictions.npy',g['cache']),mmap_mode='r')
    assert list(t.shape)==g['shape'] and t.shape==(len(z['q']),c.S,len(w.ARMS),len(w.FIELDS)) and t.dtype==np.float16
    return z,x,t

def basis(x):
    """Query-wide historical chemistry, without reference to a fitted slate."""
    assert x.shape[1:]==(c.S,12,11)
    direct=x[:,:,:4].reshape(*x.shape[:2],44)
    cp=x[:,:,4:9,(0,1,4,7)].reshape(*x.shape[:2],20)
    y=w.witness(x)[:,:,:4].astype('f')
    peak=y.max(axis=1,keepdims=True)
    sim=x[:,:,(0,2,3),4].astype('f')
    return np.concatenate((direct,cp,y,peak-y,sim.max(axis=1,keepdims=True)-sim),axis=2,dtype='f')
def matrix(key,base,gp):
    graph,kind=SCHEMA[key]
    if graph=='-':return base
    g=gp[...,w.ARMS.index(graph),:].astype('f')
    if kind=='exposure':z=g[...,[0,1,6,7,8,9]]
    else:
        p,n=(4,5)if kind=='rotated'else (2,3)
        z=g[...,[0,1,p,n,6,7,8,9]]
        direct=base[...,66]-base[...,67]
        agreement=direct-(g[...,p]-g[...,n])
        z=np.concatenate([z,np.stack((agreement,g[...,p]-g[...,n]),axis=-1)],axis=-1)
    return np.concatenate((base,z),axis=-1)

def demand(v,q,t):
    order=np.lexsort((t,q));groups=q[order]//64
    by=np.r_[0,np.flatnonzero(np.diff(groups))+1,len(q)]
    direct=np.empty((len(q),75),'f')
    gp=np.empty((len(q),len(w.ARMS),len(w.FIELDS)),'f2')
    for i,j in zip(by[:-1],by[1:]):
        loc=order[i:j];rows,back=np.unique(q[loc],return_inverse=True)
        b=basis(v.x[rows])
        direct[loc]=b[back,t[loc]]
        gp[loc]=v.gp[q[loc],t[loc]]
    assert np.isfinite(direct).all()and np.isfinite(gp).all()
    return direct,gp
def fitted(v,k,probe):
    q,t,y,weight,rec=arc.train_rows(v,k,probe)
    direct,gp=demand(v,q,t)
    c.log('SAMPLED',k,len(q),c.sig(direct),c.sig(gp))
    models={};md={}
    for key,(_,kind)in SCHEMA.items():
        sign=kind=='sign'
        sample=y!=0 if sign else slice(None)
        yy=(y[sample]!=0 if kind=='report'else y[sample]>0).astype('f')
        if sign:assert (y[sample]!=0).all()
        assert 40<yy.sum()<len(yy)-20
        inputs=matrix(key,direct,gp)[sample]
        params=dict(objective='binary',metric='None',learning_rate=.067,max_delta_step=1.45,
                min_data_in_leaf=46 if sign else 175,num_leaves=13,max_depth=6,max_bin=67,
                min_sum_hessian_in_leaf=2.1,lambda_l2=4.5,deterministic=True,force_col_wise=True,
                feature_fraction=.7,num_threads=c.THREADS,seed=2801331+k,verbosity=-1)
        data=lgb.Dataset(inputs,label=yy,weight=weight[sample])
        rounds=23 if probe else (92 if sign else 156)
        m=lgb.train(dict(params),data,num_boost_round=rounds)
        model=weights(k,probe)/(key+'.txt')
        digest=c.write(model,lambda f:f.write(m.model_to_string().encode('utf8')))
        m2=lgb.Booster(model_file=str(c.pin(model,digest)))
        rows=np.linspace(0,len(inputs)-1,441,dtype=int)[::-1]
        got=m.predict(inputs[rows],raw_score=True,num_threads=c.THREADS)
        c.eq(got,m2.predict(inputs[rows],raw_score=True,num_threads=1))
        c.eq(got[:1],m2.predict(inputs[rows[:1]],raw_score=True,num_threads=1))
        md[key]=dict(model=digest,params=params,rows=len(yy),events=yy.sum(),columns=inputs.shape[1],
                rounds=rounds,check=c.sig(got))
        models[key]=m2
        del data,inputs,m
        gc.collect()
        c.log('WAVE CALIBRATED',k,key,len(yy),int(yy.sum()))
    return models,md,rec
def predict(models,x,gp,threads):
    raw=basis(x)
    out=np.empty((*x.shape[:2],len(SCHEMA)),'f')
    for j,key in enumerate(SCHEMA):
        z=matrix(key,raw,gp)
        m=z.reshape(-1,z.shape[-1])
        out[:,:,j]=models[key].predict(m,raw_score=True,num_threads=threads).reshape(x.shape[:2])
    assert np.isfinite(out).all()
    return out
def run(probe,stamp):
    k=int(os.environ.get('SLOT','1'))-1;assert 0<=k<4
    receipt=home(probe)/f'fold{k}.json';pkt=receipt.with_suffix('.npz')
    setup=dict(probe=probe,role=k,source=stamp,script=c.code(SCRIPT),models=list(SCHEMA),
               labels_held=0,native_slate=False,version=lgb.__version__)
    if receipt.exists():
        g=c.note(receipt,c.sha(receipt));assert g['setup']==setup
        for key,value in g['models'].items():c.pin(weights(k,probe)/(key+'.txt'),value['model'])
        c.pin(pkt,g['packet'])
        c.log('WAVE COMMITTED',k,c.sha(receipt),g['packet']);return
    z,x,gp=archive(stamp)
    g=c.archive();d,_,q=c.roster(g)
    c.eq(z['q'],q);c.eq(z['fold'],d['fold'][q]);c.eq(z['eligible'],d['eligible'])
    tr,y,_=c.registered_training(g,d,k)
    v=NS(g=d['groups'][q],labels=y[q],train=tr[q],fold=z['fold'],x=x,gp=gp,scores=z)
    models,metadata,reg=fitted(v,k,probe)
    test=np.flatnonzero(~v.train)
    assert (v.fold[test]==k).all() and not v.labels[test].any()
    if probe:test=test[:164]
    pred=np.empty((len(test),c.S,len(SCHEMA)),'f2')
    start=time.perf_counter()
    for lo in range(0,len(test),32):
        sl=slice(lo,lo+32)
        xc=x[test[sl]];zv=gp[test[sl]]
        estimate=predict(models,xc,zv,c.THREADS)
        pred[sl]=estimate
        if lo==0:
            ix=[4,3,2,4]
            c.eq(estimate[ix],predict(models,xc[ix],zv[ix],1))
            c.eq(estimate[:1],predict(models,xc[:1],zv[:1],1))
            c.log('WAVE ORDER INVARIANT',k,c.sig(pred[sl]))
        n=min(lo+32,len(test))
        if n%640==0 or n==len(test):
            c.log('ISSUE',k,n,'full estimate',round((time.perf_counter()-start)*4582/n,2))
    assert np.isfinite(pred).all()
    digest=c.store(pkt,dict(q=q[test],eligible=z['eligible'],names=list(SCHEMA),raw=pred),False)
    h=c.save(receipt,dict(setup=setup,models=metadata,sample=reg,packet=digest,roster=c.sig(q[test])))
    c.log('WAVE COMMITTED',k,h,digest)
if __name__=='__main__':
    assert sys.argv[1]in ('probe','all')
    with c.threadpool_limits(limits=1,user_api='blas'):run(sys.argv[1]=='probe',sys.argv[2])
