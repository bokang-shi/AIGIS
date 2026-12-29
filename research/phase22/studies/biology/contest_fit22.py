"""Direct competition and decomposed likelihood on the complete supported catalogue."""
from pathlib import Path
import gc,os,sys,time,multiprocessing as mp
import numpy as np
from threadpoolctl import threadpool_limits
import fit_grid22 as f
import contest_bank22 as bank
import contest_loss22 as loss
from cohort22 import BASE,MODELS,FAST,N,T,THREADS,sha,signed,save,load,note,log,package,approved,precedent
from contest_bank22 import DESIGNS,STUDY,PINS
HEADS=('active','contest','penalty','observed','sign')
METHODS=tuple(DESIGNS)
def design(ix,j=None):
    index=ix if j is None else (ix,j)
    x=f.direct[index]
    if not VIEWS:return np.ascontiguousarray(x)
    a=[v[index] for v,h in VIEWS.values()]
    # The final signed local vote and the two sides of the signed graph response.
    # Measure disagreement before allowing boosts to condition on it.
    d=x[...,81]-x[...,82]
    marg=np.stack([v[...,13]for v in a],axis=-1)
    vote=np.stack([v[...,14]for v in a],axis=-1)
    y=np.stack([v for m in (marg,vote)for v in (
           m.max(axis=-1),m.min(axis=-1),m.mean(axis=-1),m.std(axis=-1),
           d*m.mean(axis=-1),(m*d[...,None]>0.).mean(axis=-1,dtype='f'))],axis=-1)
    return np.concatenate([x,*a,y],axis=-1,dtype='f')

def config(key,seed,unit,pins):
    return dict(plan=sha(STUDY),inputs=PINS,features=pins,prior=sha(bank.__file__),
                source=sha(__file__),loss=sha(loss.__file__),seed=seed,threads=THREADS,
                design=key,unit=unit,heads=list(HEADS),labels=False)

def fit(k):
    base=BASE/UNIT/f'role{k}'
    dest=MODELS/UNIT/f'role{k}'
    done=base/'verified.json'
    if done.exists():
        info=signed(done,sha(done));assert info['config']==SETUP
        assert sha(base/'scores.npz')==info['scores']
        for name in HEADS:assert sha(dest/(name+'.txt'))==info['models'][name]['model']
        return k,sha(done)
    dest.mkdir(exist_ok=True,parents=True);base.mkdir(exist_ok=True,parents=True)
    q,t,z,w,held,proof=approved(OLD,f.data,k)
    prev=precedent(OLD,k);assert proof==prev['sample']
    started=time.monotonic()
    # Fixed weights and role sampling. Do not condition the feature mapper on the labels.
    probe=design(q[:40],t[:40]);dims=probe.shape[1]
    matrix=np.empty((len(q),dims),'f')
    for ix in range(0,len(q),48000):
        a=slice(ix,ix+48000)
        matrix[a]=design(q[a],t[a])
    assert np.isfinite(matrix).all()
    np.testing.assert_array_equal(matrix[:40],probe)
    params=dict(prev['models']['protein']['params'])
    params.update(num_threads=THREADS//4,num_leaves=23,max_depth=7,learning_rate=.049,
         min_data_in_leaf=148,feature_fraction=.78,lambda_l2=6.5,seed=SEED+k)
    nwork=THREADS//4;logs={};models=[]
    log('READY',k,matrix.shape,int((z>0).sum()),int((z<0).sum()))
    for key in HEADS:
        tmp=dest/(key+'.txt');mark=base/(key+'.json')
        if mark.exists():
            card=signed(mark,sha(mark));assert card['config']==SETUP and card['key']==key
            record=card['model']
            assert sha(tmp)==record['model']
            clone=OLD.lgb.Booster(model_file=str(tmp))
        else:
            opts=dict(params)
            if key=='sign':
                use=z!=0;vals=matrix[use];a=z[use];weights=w[use]
                rounds=128
                opts.update(max_depth=5,num_leaves=11,min_data_in_leaf=65)
            else:
                vals=matrix;a=z;weights=w;rounds=196
            y=((a!=0)if key=='observed'else(a>0)).astype('f')
            offset=0.
            if key in ('contest','penalty'):
                obj=loss.Contest(q,z,w,8. if key=='penalty'else 1.)
                offset=float(obj.offset);opts['objective']=obj
                opts.update(min_sum_hessian_in_leaf=.7,lambda_l2=2.1)
            data=OLD.lgb.Dataset(vals,label=y,weight=weights)
            m=OLD.lgb.train(dict(opts),data,num_boost_round=rounds)
            assert m.current_iteration()>0
            stamp=OLD.c.write(tmp,lambda out:out.write(m.model_to_string().encode()))
            clone=OLD.lgb.Booster(model_file=str(OLD.c.pin(tmp,stamp)))
            pos=np.linspace(0,len(y)-1,331,dtype=int)
            before=m.predict(vals[pos],raw_score=True,num_threads=nwork)
            after=clone.predict(vals[pos],raw_score=True,num_threads=1)
            np.testing.assert_array_equal(before,after)
            if callable(opts['objective']):opts['objective']=key
            record=dict(model=stamp,options=opts,rounds=m.current_iteration(),rows=len(y),columns=dims,
                        offset=offset,labels=OLD.c.sig(y),pressure=OLD.c.sig(weights))
            note(mark,dict(config=SETUP,key=key,model=record))
            del m,data,vals
        models.append(clone);logs[key]=record
        log('TRAINED',k,key,logs[key]['rounds'],round(time.monotonic()-started,2))
    del matrix;gc.collect()
    out=np.empty((len(held),T,len(HEADS)),'f2')
    for lo in range(0,len(held),32):
        sl=slice(lo,lo+32)
        x=design(held[sl]);v=x.reshape(-1,dims)
        for j,(key,m) in enumerate(zip(HEADS,models)):
            z=m.predict(v,raw_score=True,num_threads=nwork)+logs[key]['offset']
            out[sl,:,j]=z.astype('f').reshape(len(x),T)
            if not lo:
                a=np.array([6,4,988,3,170,3],dtype=int)
                u=design(np.repeat(held[0],len(a)),a)
                np.testing.assert_array_equal(u,v[a])
                np.testing.assert_array_equal(out[0,a,j],(m.predict(u,raw_score=True,num_threads=1)+logs[key]['offset']).astype('f').astype('f2'))
        if lo%1600==0:log('SCORED',k,lo,round(time.monotonic()-started,2))
    assert np.isfinite(out).all()
    h=save(base/'scores.npz',raw=out,q=f.data['q'][held],axis=f.data['eligible'],heads=HEADS)
    card=note(done,dict(role=k,config=SETUP,scores=h,training=proof,held_labels=0,models=logs,
                       seconds=time.monotonic()-started,job=os.environ['PBS_JOBID']))
    return k,card

def run(inputs,unit,slot,seed):
    global OLD,VIEWS,SETUP,SEED,UNIT
    start=time.monotonic()
    assert THREADS>=4 and not THREADS%4 and loss.check()
    key=METHODS[slot-1];UNIT=unit+str(slot).zfill(2);SEED=seed
    root=BASE/UNIT;root.mkdir(exist_ok=True,parents=True)
    OLD=package();bank.data()
    VIEWS=bank.open_views(inputs,key)
    SETUP=config(key,seed,UNIT,{str(i):h for i,(_,h) in VIEWS.items()})
    log('READY',UNIT,key,time.monotonic()-start)
    with mp.get_context('fork').Pool(4)as pool:
        folds=dict(pool.map(fit,range(4)))
    if (root/'verified.json').exists():
        z=signed(root/'verified.json',sha(root/'verified.json'))
        assert z['roles']=={str(k):v for k,v in folds.items()} and z['config']==SETUP
        return
    pin=note(root/'verified.json',dict(config=SETUP,roles=folds,job=os.environ['PBS_JOBID'],
        version=OLD.lgb.__version__,program=os.environ['REL'],labels=False,seconds=time.monotonic()-start))
    log('SEALED',key,pin,round(time.monotonic()-start,2))
if __name__=='__main__':
    with threadpool_limits(1,user_api='blas'):run(sys.argv[1],sys.argv[2],*map(int,sys.argv[3:5]))
