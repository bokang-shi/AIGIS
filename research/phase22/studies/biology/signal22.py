"""Conditional sign and admission objectives on all 2,117 targets."""
from pathlib import Path
import numpy as np
import os,sys,json,time,multiprocessing as mp
from scipy.special import expit
from threadpoolctl import threadpool_limits
from cohort22 import (BASE,MODELS,FAST,save,load,sha,note,signed,PLAN,THREADS,T,N,
                      log,package,precedent,approved)
import fit_grid22 as f
from grid22 import KEYS
from survey22 import source,PINS
SCHEDULE=Path(__file__).with_name('SIGN.md')
LABELS=('observed','weak','yield','conditional','duel','crossed')
def comparisons(q,t,y,w,k):
    def pairs(key,cap):
        i=np.argsort(key,kind='stable')
        edges=np.r_[0,np.flatnonzero(np.diff(key[i])!=0)+1,len(i)]
        a=[];b=[];v=[]
        rng=np.random.default_rng(45118+k)
        for lo,hi in zip(edges,edges[1:]):
            if hi-lo<2:continue
            ids=i[lo:hi]
            x=ids[y[ids]==1];z=ids[y[ids]==0]
            if not len(x) or not len(z):continue
            n=len(x)*len(z)
            if n>cap:
                r=rng.choice(n,cap,replace=False)
                h=x[r//len(z)];j=z[r%len(z)]
            else:
                h=np.repeat(x,len(z));j=np.tile(z,len(x))
            a.append(h);b.append(j);v.append(np.sqrt(w[h]*w[j])/len(h))
        left,right,mass=map(np.concatenate,[a,b,v])
        assert (key[left]==key[right]).all()and (y[left]>y[right]).all()
        return left,right,mass*sum(w.astype('d'))/mass.sum()/2
    rows=pairs(q,1000000);columns=pairs(t,256)
    return rows,columns
def objective(labels,weight,edges,second):
    y=labels.astype('d');w=weight.astype('d');n=len(labels)
    def value(x,data):
        p=expit(x)
        g=.38*w*(p-y);h=.38*w*p*(1-p)+1.e-5
        for scale,(a,b,v) in zip((.43,.19)if second else(.62,0.),edges):
            if scale<=0:continue
            # Minus log(sigmoid(x_active - x_weak)) on opposite measured signs.
            r=expit(x[b]-x[a]);d=scale*r*v;e=d*(1-r)
            g+=np.bincount(b,weights=d,minlength=n)-np.bincount(a,weights=d,minlength=n)
            h+=np.bincount(a,weights=e,minlength=n)+np.bincount(b,weights=e,minlength=n)
        return g,h
    return value
def fit(k):
    V=MODELS/UNIT/f'fold{k}'
    keep=BASE/UNIT/f'fold{k}.json'
    dest=BASE/UNIT/f'fold{k}.npz'
    if keep.exists():
        h=sha(keep);doc=signed(keep,h)
        assert doc['setup']==SETUP and sha(dest)==doc['packet']
        for label,rec in doc['models'].items():assert sha(V/(label+'.txt'))==rec['hash']
        return k,h
    V.mkdir(exist_ok=True,parents=True)
    stamp=time.monotonic()
    q,t,z,weight,held,proof=approved(OLD,f.data,k)
    prior=precedent(OLD,k)
    assert prior['sample']==proof
    vals=f.packed(q,t)
    assert np.isfinite(vals).all()
    observed=z!=0
    npos=np.bincount(q,weights=z>0,minlength=N)
    dose=(z>0).astype('f')/np.maximum(npos[q],1)
    targets=(z[observed]>0).astype('f')
    w=weight[observed].astype('f')
    edges=comparisons(q[observed],t[observed],targets,w,k)
    log('ROLES',k,vals.shape,observed.sum(),[len(x[0])for x in edges])
    opts=dict(prior['models']['protein']['params'])
    opts.update(num_threads=THREADS//4,seed=41673+k,feature_fraction=.8,num_leaves=17,
                learning_rate=.055,min_data_in_leaf=136,max_depth=6)
    models=[];records={}
    for arm in LABELS:
        spec=dict(opts)
        sign=arm in ('conditional','duel','crossed')
        if sign:
            mat=vals[observed];y=targets;u=w
            spec.update(min_data_in_leaf=59,lambda_l2=7.,num_leaves=13)
            if arm!='conditional':
                spec['objective']=objective(targets,w,edges,arm=='crossed')
        else:
            mat=vals;u=weight
            y={'observed':observed,'weak':z<0,'yield':dose}[arm].astype('f')
            if arm=='yield':spec.update(objective='cross_entropy')
        dataset=OLD.lgb.Dataset(mat,label=y,weight=u)
        rounds=155 if not sign else 116
        m=OLD.lgb.train(dict(spec),dataset,num_boost_round=rounds)
        file=V/(arm+'.txt')
        h=OLD.c.write(file,lambda g:g.write(m.model_to_string().encode()))
        check=OLD.lgb.Booster(model_file=str(OLD.c.pin(file,h)))
        pick=np.linspace(0,len(mat)-1,449,dtype=int)
        np.testing.assert_array_equal(m.predict(mat[pick],raw_score=True,num_threads=THREADS//4),
                  check.predict(mat[pick],raw_score=True,num_threads=1))
        if callable(spec['objective']):spec['objective']=arm
        records[arm]=dict(hash=h,rows=len(mat),rounds=m.current_iteration(),config=spec,
                          labels=OLD.c.sig(y),weights=OLD.c.sig(u))
        models.append(check)
        del m,dataset,mat
        log('FIT',k,arm,round(time.monotonic()-stamp,2))
    del vals
    output=np.empty((len(held),T,len(models)),'f2')
    for n in range(0,len(held),48):
        sl=slice(n,n+48)
        mat=f.packed(held[sl]);v=mat.reshape(-1,mat.shape[-1])
        for j,m in enumerate(models):
            output[sl,:,j]=m.predict(v,raw_score=True,num_threads=THREADS//4).astype('f').reshape(len(mat),T)
        if n%1440==0:log('PREDICT',k,n,time.monotonic()-stamp)
    assert np.isfinite(output).all()
    h=save(dest,scores=output,q=f.data['q'][held],axis=f.data['eligible'],methods=np.asarray(LABELS))
    r=OLD.c.save(keep,dict(models=records,role=k,held=len(held),labels=False,packet=h,setup=SETUP,
        rows=proof,chemical_pairs=len(edges[0][0]),receptor_pairs=len(edges[1][0]),seconds=time.monotonic()-stamp))
    return k,r
def run(unit,index):
    global UNIT,SETUP,OLD
    UNIT=unit;index=int(index)
    assert THREADS%4==0
    start=time.monotonic()
    original=source(index)
    key=KEYS[index]
    root=BASE/UNIT;root.mkdir(exist_ok=True,parents=True)
    assert not (root/'verified.json').exists()
    OLD=package();f.p=OLD
    SETUP=dict(source=original,code=sha(__file__),features=sha(f.__file__),plan=sha(SCHEDULE),
               graph=key,threads=THREADS,labels=False)
    frame=signed(BASE/'bFrameA/verified.json',PINS[0]);gram=signed(BASE/'bGramA/verified.json',PINS[1])
    assert frame['plan']==gram['plan']==sha(PLAN)
    f.data=load(BASE/'bFrameA/indices.npz',frame['indices'])
    axis=load(BASE/'bGramA/axis.npz',gram['axis'])
    path=FAST/'bFrameA/base.npy'
    assert sha(path)==frame['derived']
    f.direct=np.load(path,mmap_mode='r',allow_pickle=False)
    f.extra=f.prepare(key,OLD,axis,gram)
    with mp.get_context('fork').Pool(4)as pool:
        folds=dict(pool.map(fit,range(4)))
    digest=OLD.c.save(root/'verified.json',dict(setup=SETUP,roles=folds,labels=False,
      job=os.environ['PBS_JOBID'],seconds=time.monotonic()-start))
    log('FINAL',key,digest)
if __name__=='__main__':
    with threadpool_limits(1,user_api='blas'):run(*sys.argv[1:])
