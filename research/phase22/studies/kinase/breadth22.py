"""Predict broad kinase responses, then condition on plausible active neighbours."""
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit,softmax
import lightgbm as lgb
from threadpoolctl import threadpool_limits
import approved22 as u
from io22 import log,load,save,signed,note,sha,provenance,THREADS
import duel22 as duel
PLAN=Path(__file__).with_name('BREADTH.md')
SEEDS=(147363,62291,11857)
ARMS=('aligned','narrow','reassigned','uncoupled')
def fields(data,x,index,h):
    # Only field values available for all 424 candidates. No tested panel is required.
    proj=np.stack([u.standard(h[key][index],.0001,8.)for key in
             ('both__effect','both__difference','ensemble__combined','chiral__effect')],axis=2)
    raw=np.concatenate([x,data.aux[index],proj],axis=2)
    v=np.stack([x[:,:,-1],x[:,:,0],x[:,:,16],x[:,:,20],proj[:,:,0],proj[:,:,2],
                data.aux[index,:,0],data.aux[index,:,18]],axis=2)
    panel=np.stack([x[:,:,-1],v.mean(-1),v.std(-1),v.max(-1)],axis=2)
    ordered=-np.sort(-raw,axis=1)
    features=[ordered[:,k]for k in (0,2,6,14,38,99)]
    for n in (3,12,36):
        features.extend([ordered[:,:n].mean(1),ordered[:,0]-ordered[:,n]])
    for m in (1.,2.,3.):features.append((raw>m).sum(1))
    for z in [v.mean(-1),x[:,:,-1],proj[:,:,0]]:
        choice=np.argsort(-z,axis=1,kind='stable')
        for n in (1,5,19):
            tagged=v[np.arange(len(v))[:,None],choice[:,:n]]
            features.extend([tagged.mean(1),tagged.std(1)])
    return raw,panel,np.ascontiguousarray(np.column_stack(features),'f')

EXPECTED=len(SEEDS)*(2+2*len(ARMS))
def fit(x,y,w,loss,steps,seed,folder,name):
    p=folder/(name+'_'+str(seed)+'.txt')
    if p.is_file():
        m=lgb.Booster(model_file=str(p))
        assert m.num_feature()==x.shape[1] and 0<m.num_trees()<=steps
        return m
    params=dict(objective=loss,n_jobs=THREADS,seed=seed,verbosity=-1,num_leaves=9,
                max_depth=4,learning_rate=.042,min_data_in_leaf=18 if len(x)<1000 else 76,
                feature_fraction=.48,bagging_fraction=.83,bagging_freq=1,force_col_wise=True,
                lambda_l2=2.4,max_bin=63)
    train=lgb.Dataset(x,y,weight=w,free_raw_data=True)
    model=lgb.train(params,train,num_boost_round=steps)
    model.save_model(str(p))
    return model

def issue(model,x,raw=True):
    return model.predict(x,raw_score=raw,num_threads=THREADS).astype('f')

def context(d,idx,panel,training,arm):
    # Each training row has a smaller donor pool than the final held rows.
    # Other observations of the same chemical group and linked studies are excluded.
    allow=d.inner if training else np.ones((len(idx),len(d.y)),bool)
    if training:
        assert not (allow&(d.group[:,None]==d.group)).any()
        assert not (allow&(d.source[:,None]==d.source)).any()
    assert allow.any(1).all()
    valid=np.isfinite(d.y).astype('f')
    hot=(d.y>65.).astype('f')
    dose=np.nan_to_num(d.y,nan=0.).clip(0,100)/100.
    if arm=='reassigned':
        j=np.random.default_rng(477325).permutation(424)
        valid=valid[:,j];hot=hot[:,j];dose=dose[:,j]
    broad=hot.sum(1)/valid.sum(1).clip(1)
    r=u.graph(d.reg,'aligned')
    if arm=='reassigned':r=r[j][:,j]
    np.fill_diagonal(r,-np.inf)
    nearby=softmax(13.*r,axis=1).astype('f')
    # Expected shared positives under a query-specific ensemble, with spillover
    # to adjacent pockets and a null that does not condition on shared targets.
    prior=softmax(1.40*panel[:,:,0]+.45*panel[:,:,1],axis=1).astype('f')
    near=prior@nearby
    evidence=.78*prior+.22*near
    matched=evidence@hot.T
    tested=evidence@valid.T
    response=evidence@dose.T
    mix=np.log(.08+(matched+.25*response)/(.08+tested))
    if arm=='uncoupled':mix=np.zeros_like(mix)
    polarity=1 if arm!='narrow'else -1
    scale=np.clip(np.log((broad+.012)/.060),-1.7,1.7)
    family=polarity*.82*scale[None,:]
    a,b,c,r,s=[d.grams[k][idx]for k in u.VIEWS]
    gram=.31*a+.13*b+.16*c+.23*r+.17*s
    # Compare nested profile evidence, historical chemistry and joint matching.
    signals=[1.8*mix+family,15.*gram+family,13.*gram+1.40*mix+family]
    seq=[]
    for strength in signals:
        w=softmax(np.where(allow,strength,-1.e6),axis=1).astype('f')
        assert not np.any(w[~allow])
        mass=w@valid
        prob=(w@hot)/(.024+mass)
        level=(w@dose)/(.024+mass)
        enrichment=prob-(w@broad)[:,None]
        seq.extend([mass,prob,level,enrichment,prob@nearby.T,level@nearby.T,
                    u.standard(prob),u.standard(level)])
    seq.extend([near,prior,prior@nearby.T,panel[:,:,0]@nearby.T])
    # Compare score proximity to the leading prediction, not to the true active.
    seq.append(panel[:,:,0]-panel[:,:,0].max(1,keepdims=True))
    return np.stack(seq,2).astype('f')

def train(output,slot):
    fold=u.b.FOLDS[int(slot)-1];d=u.inputs(fold)
    root=u.OUTPUT/output;models=u.MODEL/output/fold
    models.mkdir(exist_ok=True,parents=True)
    assert not (root/(fold+'.json')).is_file()
    h=duel.history()
    x,p,xg=fields(d,d.x,d.tr,h)
    v,q,vg=fields(d,d.v,d.te,h)
    active=(d.y>65.).astype('f')
    seen=np.isfinite(d.y)
    counts=active.sum(1);mass=seen.sum(1)
    fraction=(counts+.5)/(mass+12.)
    _,inv,number=np.unique(d.source,return_inverse=True,return_counts=True)
    _,g,c=np.unique(d.group,return_inverse=True,return_counts=True)
    weight=(number[inv.ravel()]*c[g.ravel()])**(-.45)
    weight/=weight.mean()
    scores={'idx':d.te}
    for seed in SEEDS:
        for code,truth,loss in [('broad',(fraction>.035).astype('f'),'binary'),
                    ('fraction',np.log(fraction),'regression')]:
            m=fit(xg,truth,weight,loss,109,seed,models,code)
            scores[f'{code}_{seed}']=issue(m,vg,False)
    log('BREADTH',fold,len(d.tr),len(d.te),len(xg[0]))
    i,j=np.where(seen)
    for arm in ARMS:
        a=context(d,d.tr,p,True,arm)
        b=context(d,d.te,q,False,arm)
        train=np.concatenate([x[i,j],a[i,j]],1)
        test=np.concatenate([v,b],2).reshape(len(v)*424,-1)
        assert np.isfinite(train).all() and np.isfinite(test).all()
        # Equalise broad and narrow source contributions, then train a genuine
        # broad-response specialist with an alternative conditional distribution.
        odds=np.clip(fraction/.035,.15,5.)
        profile=odds**(-.6 if arm=='narrow'else .6)
        for key,target,loss in [('hit',active,'binary'),('dose',np.nan_to_num(d.y,nan=0.).clip(0.,100.)*.01,'regression')]:
            w=(weight*profile/np.sqrt(1.+mass))[i]
            w*=1.+1.6*active[i,j]+.75*expit(p[i,j,0]-2.)
            w/=w.mean()
            for sd in SEEDS:
                m=fit(train,target[i,j],w,loss,145,sd,models,arm+'_'+key)
                scores[f'{arm}_{key}_{sd}']=issue(m,test).reshape(len(v),424)
        log('ARM',fold,arm)
    path=root/(fold+'.npz')
    if path.is_file():
        dig=sha(path)
        old=load(path,dig)
        assert set(old)==set(scores)
        for key in scores:np.testing.assert_array_equal(old[key],scores[key])
        log('REPRODUCED',fold,dig,len(scores)-1)
    else:dig=save(path,**scores)
    hashes={k.name:sha(k)for k in models.glob('*.txt')}
    assert len(hashes)==len(scores)-1==EXPECTED
    log('ISSUED',note(root/(fold+'.json'),dict(**provenance(__file__),plan=sha(PLAN),fold=fold,
            inputs=[u.SCREEN,u.NESTED,u.DOSE,duel.PINS],models=hashes,labels=False,mask=False,forecast=dig)))
if __name__=='__main__':
    with threadpool_limits(1,user_api='blas'):train(*sys.argv[1:])
