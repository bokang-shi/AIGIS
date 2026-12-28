"""Fitted five-view curve summaries for all historical original catalogue recipients."""
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import lightgbm as lgb
import os,sys,time,gc,json
import admit20 as c
import curve20 as cv
import sweep20 as sweep

NAMES=sweep.SCRIPTS+('sweep_full20.py','arc20.py','ARC.md')
PRIMARY=(0,1,2,3)
ARMS={'exposed':((0,),'active'),'shifted':((11,),'active'),'witness':((2,),'active'),
    'coverage':((0,1),'active'),'mixed':(PRIMARY,'active'),'moved':((0,1,9,10),'active'),
    'fixed':(PRIMARY,'active'),'separate':(tuple(range(9)),'active'),
    'report':(tuple(range(9)),'recorded'),'condition':(tuple(range(9)),'sign')}
SEED=1476098
def fitdir(trial=False):return c.STORE/('arc_probe'if trial else'arc_A')
def modeldir(k,trial=False):return c.MODEL/fitdir(trial).name/('role'+str(k))
def archive(stamp):
    h=c.note(sweep.HOME/'ranks.json',stamp)
    assert h['script']==c.code(sweep.SCRIPTS+('sweep_full20.py',))
    assert h['archive']==c.PROFILES and h['raw']==cv.SIGNED and not h['labels_opened']
    z=c.read(c.pin(sweep.HOME/'ranks.npz',h['scores']))
    c.eq(z['roles'],cv.R);c.eq(z['fields'],cv.D)
    assert c.sig(z['q'])==h['roster']
    cols=np.load(c.pin(sweep.CACHE/'cache.npy',h['cache']),mmap_mode='r')
    assert cols.shape==(len(z['q']),c.S,len(cv.R),len(cv.D))
    assert cols.dtype==np.float16
    return z,cols,h
def gather(x,mode):
    assert x.shape[-2:]==(len(cv.R),len(cv.D))
    ids,objective=ARMS[mode]
    n=7 if mode=='fixed'else len(cv.D)
    # Keep the exact channel order in the two matched comparisons.
    return np.concatenate([x[...,j,:n]for j in ids],axis=-1).astype('f')
def train_rows(v,role,trial):
    h=v.g
    a=v.labels
    assert not a[~v.train].any()
    mask=np.flatnonzero(v.train)
    rng=np.random.default_rng(SEED+role)
    if trial:mask=np.sort(rng.choice(mask,1600,False))
    g=np.bincount(h[mask])
    using=v.scores['rank']
    q=[];t=[];y=[];w=[]
    for lo in range(0,len(mask),256):
        b=mask[lo:lo+256];n=len(b);j=np.arange(n)[:,None]
        pressure=np.full((n,c.S),.016,'f')
        pressure[j,using[b,:23,:].reshape(n,-1)]=.145
        pressure[j,using[b,:7,:].reshape(n,-1)]=.55
        out=a[b]
        pressure[out!=0]=1.
        ix,it=np.nonzero(rng.random(pressure.shape,dtype='f')<pressure)
        q.append(b[ix]);t.append(it);y.append(out[ix,it]);w.append(1./pressure[ix,it])
    q,t,y,weights=[np.concatenate(a)for a in (q,t,y,w)]
    assert np.count_nonzero(y)==np.count_nonzero(v.labels[mask])
    assert not np.intersect1d(h[v.fold==role],h[q]).size
    assert np.all(v.train[q]) and not (v.fold[q]==role).any()
    # Damp extremely large query series without assigning target-specific weights.
    weights=(weights*(1.+g[h[q]]/46.)**(-.55)).astype('f')
    records=dict(count=len(y),labels=np.bincount(1+y.astype(int)).tolist(),rows=c.sig(q),targets=c.sig(t),
                 classes=c.sig(y),pressure=c.sig(weights),unique=c.sig(v.scores['q'][mask]),queries=len(mask))
    return q,t,y,weights,records
def fit(v,k,trial):
    q,t,y,w,rec=train_rows(v,k,trial)
    payload=v.x[q,t]
    assert np.isfinite(payload).all()
    c.log('ARC TRAINING',k,len(t),rec['labels'])
    models={};doc={}
    for name,(_,use)in ARMS.items():
        matrix=gather(payload,name)
        index=(y!=0)if use=='sign'else np.ones(len(y),bool)
        labels=(y[index]!=0)if use=='recorded'else(y[index]==1)
        assert 50<labels.sum()<len(labels)-20
        par=dict(objective='binary',metric='None',learning_rate=.057,max_delta_step=1.5,
            min_data_in_leaf=54 if use=='sign'else 185,num_leaves=13,max_depth=6,max_bin=69,
            min_sum_hessian_in_leaf=2.4,lambda_l2=4.5,deterministic=True,force_col_wise=True,
            feature_fraction=.69,num_threads=c.THREADS,seed=SEED+k,verbosity=-1)
        rounds=18 if trial else(98 if use=='sign'else 164)
        data=lgb.Dataset(matrix[index],label=labels.astype('f'),weight=w[index])
        m=lgb.train(dict(par),data,num_boost_round=rounds)
        p=modeldir(k,trial)/(name+'.txt')
        digest=c.write(p,lambda f:f.write(m.model_to_string().encode()))
        model=lgb.Booster(model_file=str(c.pin(p,digest)))
        b=matrix[np.unique(np.linspace(0,len(y)-1,613,dtype=int))[::-1]]
        a=m.predict(b,raw_score=True,num_threads=c.THREADS)
        c.eq(a,model.predict(b,raw_score=True,num_threads=1))
        c.eq(a[-1:],model.predict(b[-1:],raw_score=True,num_threads=1))
        assert np.isfinite(a).all()
        models[name]=model
        doc[name]=dict(digest=digest,objective=use,params=par,examples=len(labels),positives=int(labels.sum()),
                       columns=matrix.shape[-1],test=c.sig(a),rounds=m.current_iteration())
        c.log('ARC CALIBRATED',k,name,m.current_iteration(),len(labels))
        del m,data,matrix;gc.collect()
    return rec,models,doc
def score(models,x,threads):
    assert x.ndim==4 and x.shape[1]==c.S and x.shape[-2:]==(len(cv.R),len(cv.D))
    pred=np.empty((*x.shape[:2],len(models)),'f')
    for j,(name,m) in enumerate(models.items()):
        design=gather(x,name)
        data=design.reshape(-1,design.shape[-1])
        pred[:,:,j]=m.predict(data,num_threads=threads,raw_score=True).reshape(x.shape[:2])
    assert np.isfinite(pred).all()
    return pred
def run(trial,stamp):
    k=int(os.environ.get('SLOT','1'))-1;assert 0<=k<4
    root=fitdir(trial);out=root/f'fold{k}.json';pkt=out.with_suffix('.npz')
    info=dict(arm=list(ARMS),schema=ARMS,probe=trial,source=stamp,scripts=c.code(NAMES),
              outer=k,library=lgb.__version__,held_labels=0)
    if out.exists():
        m=c.note(out,c.sha(out));assert m['setup']==json.loads(json.dumps(info))
        for tag,rec in m['models'].items():c.pin(modeldir(k,trial)/(tag+'.txt'),rec['digest'])
        c.pin(pkt,m['predictions'])
        c.log('ARC COMMITTED',k,c.sha(out),c.sha(pkt));return
    z,x,_=archive(stamp)
    g=c.archive();d,_,q=c.roster(g)
    c.eq(z['eligible'],d['eligible']);c.eq(z['q'],q);c.eq(z['fold'],d['fold'][q])
    tr,y,_=c.registered_training(g,d,k)
    v=NS(g=d['groups'][q],labels=y[q],train=tr[q],fold=z['fold'],x=x,scores=z)
    records,weights,doc=fit(v,k,trial)
    test=np.flatnonzero(~v.train);assert (v.fold[test]==k).all()
    if trial:test=test[:127]
    raw=np.empty((len(test),c.S,len(ARMS)),'f2')
    start=time.perf_counter()
    for i in range(0,len(test),32):
        sl=slice(i,i+32)
        p=x[test[sl]]
        r=score(weights,p,c.THREADS)
        raw[sl]=r
        if i==0:
            rows=[5,0,3,5]
            c.eq(score(weights,p[rows],1),r[rows])
            c.eq(score(weights,p[:1],1),r[:1])
            assert np.isfinite(raw[sl]).all()
        if i%512==0 or i+32>=len(test):
            n=min(i+32,len(test))
            c.log('ARC INDEPENDENT',k,n,round((time.perf_counter()-start)/n*4582,2))
    assert np.isfinite(raw).all()
    scores=c.store(pkt,dict(q=q[test],eligible=z['eligible'],roles=np.asarray(list(ARMS)),raw=raw),False)
    h=c.save(out,dict(setup=info,models=doc,training=records,rows=c.sig(q[test]),labels_opened=False,
                      predictions=scores,replay='exact prior to half compression, first 32 and singleton'))
    c.log('ARC COMMITTED',k,h,scores)
if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[1]in ('probe','all')
    run(sys.argv[1]=='probe',sys.argv[2])
