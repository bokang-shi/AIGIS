"""Score the complete graph of held kinase nominees without a measured mask."""
from pathlib import Path
import sys
from threadpoolctl import threadpool_limits
import numpy as np
import lightgbm as lgb
from scipy.special import expit
import duel22 as d
from duel22 import u,sha,signed,load,note,save,provenance,log,THREADS

PLAN=Path(__file__).with_name('ELITE.md')
START='26e2bbe14fdbbc8018e01b1c34e75ace78c5947532dae689867a14eba8e08df0'
K=48
def prior():
    p=u.OUTPUT/'kDuelRead'
    f=signed(p/'issued.json',START)
    rec=f['per_case']
    assert rec['models']==80 and not rec['held_labels']and not f['labels']
    assert rec['plan']==sha(d.PLAN) and rec['code']['duel22.py']==sha(d.__file__)
    keys=['pool_joint','prior_effect','prior_joined','pool_light','nested__active__gated',
          'aligned__order__strong','projected__active__gated','nested__mixed','aligned__mixed','projected__mixed']
    return load(p/'forecasts.npz',rec['output'],keys),rec['inputs']
def grid(data,rel,ids,model):
    i,j=np.triu_indices(K,1)
    n=len(ids)
    value=np.zeros((n,K,K),'f')
    assert len(i)==1128
    for a in range(0,n,23):
        b=min(a+23,n)
        r=np.repeat(np.arange(a,b),len(i))
        left=ids[a:b,i].ravel();right=ids[a:b,j].ravel()
        def evaluate(x,y):
            f=d.pair(data,rel,r,x,y)
            return model.predict(f,raw_score=True,num_threads=THREADS).reshape(b-a,len(i))
        margin=.5*(evaluate(left,right)-evaluate(right,left))
        value[a:b,i,j]=margin;value[a:b,j,i]=-margin
    assert np.isfinite(value).all()and np.max(abs(value+value.transpose(0,2,1)))==0.
    return value
def options(x,near):
    m=expit(x)-.5
    yield 'margin',x.mean(-1)
    yield 'all',m.mean(-1)
    yield 'head',m[:,:,:12].mean(-1)
    yield 'lead',m[:,:,:4].mean(-1)
    # Favour comparisons against the strongest candidates, with soft membership.
    w=expit(2.*x.mean(-1))
    yield 'quality',(m*w[:,None,:]).sum(-1)/w.sum(1,keepdims=True).clip(1.e-4)
    yield 'pocket',(m*near).sum(-1)/near.sum(-1).clip(.001)
    # Geometric mean chance of beating each of the ten best alternatives.
    a=np.logaddexp(0.,-x[:,:,:10]).sum(-1)
    yield 'survive',-a*.1
def run(unit,slot):
    fold=u.b.FOLDS[int(slot)-1]
    archive,stamps=prior();data=u.inputs(fold)
    info=signed(u.OUTPUT/'kDuelA'/fold/'issued.json',stamps[fold])
    assert info['fold']==fold and not info['test_mask'] and not info['held_labels']
    assert info['code']['duel22.py']==sha(d.__file__)
    t=data.te
    head=np.argsort(-archive['pool_joint'][t],1,kind='stable')[:,:K]
    assert (np.diff(np.sort(head,1),axis=1)>0).all()
    pocket=u.graph(data.reg,'pocket')[head[:,:,None],head[:,None,:]]
    near=np.exp(4.*(pocket-pocket.max(2,keepdims=True)))
    near[:,np.arange(K),np.arange(K)]=0
    dest=u.OUTPUT/unit
    h=d.history()
    result={}
    for a in d.ARMS:
        _,features,rel=d.features(data,h,a)
        for b in d.OBJECTIVES:
            votes=[]
            for seed in d.SEEDS:
                name=f'{a}__{b}__{seed}.txt'
                path=u.MODEL/'kDuelA'/fold/name
                assert info['models'][name]==sha(path)
                model=lgb.Booster(model_file=str(path))
                votes.append(grid(features,rel,head,model))
            mean=.5*(votes[0]+votes[1])
            for k,v in options(mean,near):
                assert np.isfinite(v).all()
                result[f'{a}__{b}__{k}']=v
            result[f'{a}__{b}__confidence']=np.abs(votes[0]-votes[1]).mean(-1)
            log('SCORED',fold,a,b,len(t))
    assert len(result)==80
    dig=save(dest/(fold+'.npz'),idx=t,ids=head,**result)
    log('ISSUED',note(dest/(fold+'.json'),dict(**provenance(__file__),plan=sha(PLAN),fold=fold,
            inputs=stamps[fold],prior=START,models=len(info['models']),labels=False,forecast=dig)))
if __name__=='__main__':
    with threadpool_limits(1,user_api='blas'):run(*sys.argv[1:])
