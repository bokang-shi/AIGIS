"""Learn within-molecule receptor preferences with outer study exclusion."""
import sys
from pathlib import Path
import numpy as np
import lightgbm as lgb
from threadpoolctl import threadpool_limits
import approved22 as u
from io22 import load,signed,log,note,sha,save,provenance,THREADS

PLAN=Path(__file__).with_name('DUEL.md')
PINS={'gReadKin':'c43ded65ad6064d593c7fb75c30596dbc306e3309e595691eeb2e0ca7963175e',
      'gKTriangles':'de0f3d2a4728c643f55a34be96a1d60fdfc2767fcb408128b77964a66824e9e2'}
ARMS=('aligned','reassigned','rewired','nested','projected')
SEEDS=(645021,604701)
OBJECTIVES=('active','order')

def history():
    out={}
    for key,pin in PINS.items():
        base=u.OUTPUT/key
        card=signed(base/'issued.json',pin)
        assert not card['labels'] and not card['per_case']['held_labels']
        if key=='gReadKin':
            name='discriminants.npz'
            cols=[a+'__'+b for a in ('chiral','both','reassigned')
                  for b in ('effect','difference','positives','assayed','scarce')]
        else:
            name='structural.npz'
            cols=[a+n+'__'+b for a in ('ensemble','triangle','directed')for n in ('','_null')
                  for b in ('combined','mean','sharp')]
        out.update(load(base/name,card['per_case']['structural'],cols))
    assert all(x.shape==(947,424) and np.isfinite(x).all() for x in out.values())
    return out

def features(d,h,arm):
    moved=arm=='reassigned'
    projected=np.stack([u.standard(v,eps=.0001,cap=10.)for k,v in h.items()
          if k.startswith(('chiral__','reassigned__'if moved else 'both__')) or
          (k.startswith(('ensemble','triangle','directed')) and ('_null' in k)==moved)],axis=-1)
    assert projected.shape==(947,424,19)
    def design(b,idx):
        if arm=='projected':return projected[idx]
        fields=[b,d.aux[idx]]
        if arm!='nested':fields.append(projected[idx])
        return np.ascontiguousarray(np.concatenate(fields,axis=-1),'f')
    rel=np.stack([u.graph(d.reg,k) for k in ('pocket','domain','history')],-1)
    if arm=='rewired':
        p=np.random.default_rng(43868).permutation(len(rel))
        rel=rel[p][:,p]
    if arm=='projected':rel=rel[:,:,:0]
    return design(d.x,d.tr),design(d.v,d.te),rel

def sample(d,objective,seed):
    g=np.random.default_rng(seed)
    _,ig,cg=np.unique(d.group,return_inverse=True,return_counts=True)
    _,isrc,cs=np.unique(d.source,return_inverse=True,return_counts=True)
    wt=(cg[ig.ravel()]*cs[isrc.ravel()])**(-.5)
    rows=[]
    for i,y in enumerate(d.y):
        ids=np.flatnonzero(np.isfinite(y))
        if ids.size<2:continue
        v=y[ids]
        if objective=='active':
            a,b=np.flatnonzero(v>65),np.flatnonzero(v<=65)
            if not len(a) or not len(b):continue
            p=np.repeat(a,len(b));q=np.tile(b,len(a))
        else:
            p,q=np.where(v[:,None]-v[None,:]>=8.)
            if not len(p):continue
        left=ids[p];right=ids[q]
        # Fixed, outcome-free opponent prior. The sign of the label is
        # only used in defining the two training objectives above.
        order=np.argsort(np.argsort(-d.anchor[i],kind='stable'),kind='stable')
        mass=.10+1./np.sqrt(order[left]+1.)+1./np.sqrt(order[right]+1.)
        k=min(len(p),96)
        sel=g.choice(len(p),k,replace=False,p=mass/mass.sum())
        rows.append((np.full(k,i),left[sel],right[sel],np.full(k,wt[i]/k**.87)))
    i,j,k,w=[np.concatenate(t) for t in zip(*rows)]
    assert len(i)>50 and np.all(d.y[i,j]>d.y[i,k])
    w=w/w.mean()
    return np.tile(i,2),np.r_[j,k],np.r_[k,j],np.repeat([1,0],len(i)),np.tile(w,2)

def pair(bank,g,i,j,k):
    a=bank[i,j];b=bank[i,k]
    return np.ascontiguousarray(np.concatenate([a-b,a+b,g[j,k]],axis=-1),'f')

def issue(model,x,rel,anchor):
    z=np.empty(anchor.shape,'f')
    for start in range(0,len(x),24):
        sub=anchor[start:start+24]
        marks=np.argsort(-sub,axis=1,kind='stable')[:,[0,1,2,3,4,5,6,7,14,31,67,175]]
        i,j,k=np.broadcast_arrays(np.arange(start,start+len(sub))[:,None,None],
                                   np.arange(424)[None,:,None],marks[:,None,:])
        def margin(a,b):
            f=pair(x,rel,i.ravel(),a.ravel(),b.ravel())
            return model.predict(f,raw_score=True,num_threads=THREADS).reshape(i.shape)
        v=.5*(margin(j,k)-margin(k,j))
        assert np.max(np.abs(v[j==k]))<1.e-6
        z[start:start+len(sub)]=v.mean(-1)
    assert np.isfinite(z).all()
    return z

def main(unit,slot):
    fold=u.b.FOLDS[int(slot)-1]
    d=u.inputs(fold)
    h=history()
    dest=u.OUTPUT/unit/fold
    models=u.MODEL/unit/fold
    models.mkdir(parents=True,exist_ok=True)
    assert not (dest/'issued.json').exists()
    packets={};proof={};sizes={}
    table={(m,s):sample(d,m,s)for m in OBJECTIVES for s in SEEDS}
    log('PAIRS',fold,len(d.tr),len(d.te),[(k,len(v[0]))for k,v in table.items()])
    for arm in ARMS:
        tr,te,rel=features(d,h,arm)
        for (objective,seed),(i,j,k,y,w) in table.items():
            f=pair(tr,rel,i,j,k)
            name=f'{arm}__{objective}__{seed}'
            opt=dict(objective='binary',learning_rate=.058,num_leaves=21,min_data_in_leaf=74,
                     feature_fraction=.74,bagging_fraction=.87,bagging_freq=1,max_bin=95,
                     lambda_l2=7,verbosity=-1,seed=seed,deterministic=True,num_threads=THREADS,
                     force_col_wise=True)
            model=lgb.train(opt,lgb.Dataset(f,label=y,weight=w),num_boost_round=123)
            path=models/(name+'.txt');model.save_model(str(path))
            proof[path.name]=sha(path)
            packets[name]=issue(model,te,rel,d.seed)
            sizes[name]=[int(len(y)),int(f.shape[1]),int(model.num_trees())]
            assert model.num_trees()>0
            log('FIT',name,sizes[name])
    assert len(packets)==len(ARMS)*len(OBJECTIVES)*len(SEEDS)
    pin=save(dest/'forecasts.npz',idx=d.te,**packets)
    log('SEALED',fold,note(dest/'issued.json',dict(**provenance(__file__),plan=sha(PLAN),fold=fold,inputs=PINS,
          base=u.SCREEN,extra=u.DOSE,nested=u.NESTED,models=proof,train=sizes,forecast=pin,
          test_mask=False,held_labels=False,competitor_features=False)))
if __name__=='__main__':
    with threadpool_limits(1,user_api='blas'):main(*sys.argv[1:])
