"""Separate positive retrieval from response conditional on historical exposure.

Both representations and all fitted coefficients are learned without receiving
panel labels. A receiving structure can only appear on the query side.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,time,sys,hashlib
import numpy as np
from scipy.sparse import load_npz
from scipy.linalg import eigh,cho_factor,cho_solve
from threadpoolctl import threadpool_limits
import basis22 as basis
import vote22 as cohort
from basis22 import sha,PLAN,ROOT,SCR,THREADS,signed,note,log,pt
from io22 import save
BASIS='284cad6ac755b7a51878c8f0ae4365a9c63bd4f5b33f5e3c6513dc04a9022c0e'
COHORT='8577201c77475b86469310778122ee47c661136b9b6e7381fcbfa948f41ca1b8'
MODES={'chiral':['chiral'],'achiral':['achiral'],'shape':['triangle'],'moved':['triangle_null'],
       'both':['chiral','triangle'],'reassigned':['chiral','triangle_null']}
SEEDS=(135101,510517)
NAMES=('propensity','positive','contrast','signed','quantity','relative','shrunk','slope')
def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def receive(parent,axis,channel,ids):
    record=ROOT/parent/(channel+'.json')
    pin=sha(record);state=signed(record,pin);c=state['cfg']
    assert c['plan']==sha(PLAN) and c['source']==sha(basis.__file__)==BASIS
    assert not c['labels'] and c['bank']==digest(ids.astype('i8')) and c['slot']==channel
    p=SCR/parent/(channel+'.npz');assert sha(p)==state['output']
    x=load_npz(p)
    assert x.shape[0]==len(ids) and x.has_canonical_format
    mask=ids<pt.KIN if axis=='h6' else ids>=pt.KIN
    return x[mask].tocsr(),pin
def features(parent,d,view,ids,landmarks):
    time0=time.monotonic()
    n=d.n;size=n+len(d.q);sources={}
    features=np.zeros((size,len(landmarks)),dtype='f')
    assert landmarks.min()>=0 and landmarks.max()<n
    seen=np.zeros(size,'i2')
    for channel in MODES[view]:
        x,sources[channel]=receive(parent,d.axis,channel,ids)
        assert x.shape[0]==size and np.isfinite(x.data).all()
        count=np.bincount(x.indices[:x.indptr[n]],minlength=x.shape[1])
        idf=(1.+np.log((n+1.)/(1.+count))).clip(1.,10.).astype('f')
        x.data*=np.sqrt(idf[x.indices])
        norm=np.sqrt(x.multiply(x).sum(1).A1)
        x.data/=np.repeat(norm.clip(.00001),np.diff(x.indptr))
        seen+=norm>.00001
        lib=x[landmarks].T.tocsr()
        def apply(i):
            block=slice(i,min(i+1024,size))
            z=(x[block]@lib).toarray()
            assert z.min()>=0 and z.max()<=1.0001
            features[block]+=z*(.22+.78*z)
        with ThreadPoolExecutor(max_workers=min(THREADS,20))as pool:
            list(pool.map(apply,range(0,size,1024)))
        del lib,x
        log('PROJECT',d.axis,channel,len(landmarks),time.monotonic()-time0)
    # A molecule with no conformer retains the single measured chemistry view.
    features/=seen[:,None].clip(1)
    mask=seen>0
    return features,mask,sources
def whiten(x,valid,n):
    assert valid[:n].sum()>n*.90 and np.isfinite(x).all()
    mu=x[:n].sum(0,dtype='d')/valid[:n].sum()
    x-=mu.astype('f');x[~valid]=0.
    with threadpool_limits(min(THREADS,12),user_api='blas'):
        cov=(x[:n].T@x[:n]).astype(float)/valid[:n].sum()
        eig,u=eigh((cov+cov.T)*.5,check_finite=False)
        assert eig[-1]>0.
        keep=np.flatnonzero(eig>eig[-1]*1.e-6)[-320:]
        lam=max(eig[-1]*.001,np.median(eig[keep])*.14)
        w=(u[:,keep]/np.sqrt(eig[keep]+lam)).astype('f')
        y=x@w
    y[~valid]=0.
    lengths=np.sqrt((y*y).mean(1))
    # Protect all fits against high-leverage activity cliffs.
    y/=np.maximum(lengths[:,None]/3.,1.)
    assert np.isfinite(y).all()
    return y,dict(rank=len(keep),energy=float(eig[keep].sum()/eig.sum()),floor=float(lam),
                  mean=mu.astype('f'),loading=w)
def study(d,x,valid):
    n=d.n;q=len(d.q);h=len(d.t);a=d.slots*h;b=x.shape[1]
    group=d.c.astype('i8')*h+d.target
    assert group.min()>=0 and group.max()<a
    order=np.argsort(group,kind='stable')
    limits=np.r_[0,np.cumsum(np.bincount(group,minlength=a))]
    panel=d.i*d.slots+d.c.astype('i8')
    size=np.bincount(panel)
    baseline=np.bincount(panel,weights=d.label)/size.clip(1)
    pos=(d.y>0).astype('d')
    local=(d.label-baseline[panel])*np.sqrt((size[panel]-1)/(size[panel]+2.))
    response=np.column_stack([pos*2-1,d.label,local])
    # Full-bank receptor direction, signed discriminator and conditional dose.
    factors=np.zeros((a,b,len(NAMES)),'f')
    counts=np.zeros((a,3),dtype='i8')
    def target(j):
        take=order[limits[j]:limits[j+1]]
        take=take[valid[d.i[take]]]
        if not len(take):return
        z=x[d.i[take]].astype('d')
        labels=response[take]
        active=pos[take]
        count=len(take);strength=float(active.sum())
        counts[j]=[count,int(strength),count-int(strength)]
        center=z.mean(0)
        yes=(z.T@active)/(strength+12.)
        no=(z.sum(0)-z.T@active)/(count-strength+12.)
        # Scale density by historical support. Missing assays have no signed label.
        factors[j,:,0]=center*count/(count+30.)
        factors[j,:,1]=yes
        factors[j,:,2]=yes-.6*no
        if count>=2:
            z-=center
            labels=labels-labels.mean(0)
            gram=z.T@z
            rhs=z.T@labels
            for r,pen in enumerate((.19*count+54.,.85*count+420.)):
                mat=gram.copy()
                mat.flat[::b+1]+=pen
                coef=cho_solve(cho_factor(mat,check_finite=False),rhs,check_finite=False)
                if r==0:
                    factors[j,:,3:6]=coef
                else:
                    factors[j,:,6]=coef[:,1]+.65*coef[:,2]
                    factors[j,:,7]=coef[:,0]
    with ThreadPoolExecutor(max_workers=min(THREADS,20))as workers:list(workers.map(target,range(a)))
    assert int(counts[:,0].sum())==int(valid[d.i].sum())
    result={}
    with threadpool_limits(min(THREADS,12),user_api='blas'):
        for i,name in enumerate(NAMES):
            score=x[n:]@np.ascontiguousarray(factors[:,:,i]).T
            result[name]=score.reshape(q,d.slots,h).transpose(1,0,2).copy()
    assert np.isfinite(factors).all() and all(np.isfinite(v).all()for v in result.values())
    return result,factors,counts
def run(parent,unit,slot):
    start=time.monotonic()
    assert sha(cohort.__file__)==COHORT
    ids=pt.inputs();view=list(MODES)[slot-1]
    dst=ROOT/unit;dst.mkdir(parents=True,exist_ok=True)
    for load in [cohort.h6,cohort.kinase]:
        d=load()
        for seed in SEEDS:
            key=f'{view}_{d.axis}_{seed}'
            p=dst/(key+'.json')
            w=dst/(key+'.npz')
            scores=SCR/unit/(key+'.npz')
            cfg=dict(program=sha(__file__),architecture=sha(PLAN),channel=view,bank=parent,axis=d.axis,seed=seed,
                     cohort=COHORT,basis=BASIS,labels=False)
            if p.exists():
                sealed=signed(p,sha(p));assert sealed['cfg']==cfg
                assert sealed['output']==sha(scores) and sealed['fit']==sha(w)
                continue
            landmark=np.random.default_rng(seed).choice(d.n,832,replace=False)
            features0,valid,inputs=features(parent,d,view,ids,landmark)
            x,param=whiten(features0,valid,d.n);del features0
            fields,weights,counts=study(d,x,valid)
            del x
            model=save(w,landmark=landmark,loading=param.pop('loading'),mean=param.pop('mean'),weights=weights,
                       counts=counts,ids=d.t,names=np.asarray(NAMES))
            output=save(scores,targets=d.t,queries=d.q,valid=valid[d.n:],**fields)
            stamp=note(p,dict(cfg=cfg,inputs=inputs,fit=model,output=output,columns=param,
                  historical_events=int(counts[:,0].sum()),present=int(valid[d.n:].sum()),job=os.environ['PBS_JOBID'],
                  release=os.environ['REL'],seconds=time.monotonic()-start))
            log('TRAINED',key,stamp,round(time.monotonic()-start,3))
if __name__=='__main__':
    with threadpool_limits(1):run(sys.argv[1],sys.argv[2],int(sys.argv[3]))
