"""Conditional discovery fit. No receiving-year outcome enters this module."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,sys,time
import numpy as np
import lightgbm as lgb
from threadpoolctl import threadpool_limits
import forward22 as source
from forward22 import bank,clock,move,SET,EVENT,HOME,ROOT,SCR,WIDTH,THREADS,stamp,receipt,save,log,pin,sha

PLAN=Path(__file__).with_name('WITHIN.md')
DESIGN='299acbe51d6941090a8a6f4878c10664ad8b32e18eb6110e2d5558ead01d8d01'
SEEDS=(4712,9903,50361)
ARMS=('rank','specific','permuted')
LOSSES=('target','ligand','both')
def index(v):
    _,x=np.unique(v,return_inverse=True)
    return x.ravel()
def conditional(key,y):
    g=index(key)
    n=np.bincount(g)
    successes=np.bincount(g,weights=y)
    valid=(successes>0)&(successes<n)
    assert valid.sum()>=1
    use=valid[g]
    obs=y/np.maximum(1,successes[g])
    # Equal mass per informative stratum. All positive labels share the
    # stratum's unit mass, and the expected terms also sum to one.
    weight=500.*use/valid.sum()
    def newton(v):
        e=np.exp(np.clip(v,-30.,30.))
        p=e/np.bincount(g,weights=e)[g]
        grad=(p-obs)*weight
        hess=np.maximum(1.e-9,p*(1.-p)*weight)
        return grad,hess
    check,h=newton(np.zeros(len(y)))
    assert np.isfinite(h).all() and np.max(np.abs(np.bincount(g,weights=check)))<1.e-7
    return newton,int(valid.sum())
def model(task,data,eval_x,fn,info,folder):
    arm,loss,seed=task
    x,y,moved=data
    if arm=='permuted':x=moved
    if arm=='rank':x=x[:,:24]
    ab=fn[0] if loss=='target' else fn[1]
    def objective(values,unused):
        g,h=ab(values)
        if loss=='both':
            g1,h1=fn[0](values)
            g=.5*(g+g1);h=.5*(h+h1)
        return g,h
    label=f'{arm}_{loss}_{seed}'
    params=dict(learning_rate=.046,max_depth=3,num_leaves=6,min_data_in_leaf=27,
                min_sum_hessian_in_leaf=.18,lambda_l2=8.,max_bin=55,seed=seed,
                feature_fraction=.60,deterministic=True,force_col_wise=True,
                verbosity=-1,num_threads=2,metric='None')
    meta=dict(arm=arm,loss=loss,seed=seed,labels=stamp(y),x=stamp(x),train=info,
              version=lgb.__version__,params=params,rounds=97)
    path=folder/(label+'.txt');card=path.with_suffix('.json')
    if card.exists():
        rec=pin(card,sha(card));assert rec['setup']==meta and rec['weight']==sha(path)
    else:
        fit=lgb.train(dict(**params,objective=objective),lgb.Dataset(x,label=y),num_boost_round=97)
        tmp=path.with_suffix('.new');fit.save_model(str(tmp));tmp.replace(path)
        assert fit.current_iteration()>0
        compare=lgb.Booster(model_file=str(path))
        np.testing.assert_array_equal(fit.predict(x[:50],raw_score=True,num_threads=1),
                                      compare.predict(x[:50],raw_score=True,num_threads=1))
        receipt(card,dict(setup=meta,weight=sha(path),trees=fit.current_iteration()))
    tree=lgb.Booster(model_file=str(path))
    # The same aligned receiving matrix is used on both sides. The
    # intervention removes the historical ligand-to-feature alignment.
    out=np.empty(len(eval_x),'f')
    for i in range(0,len(out),50000):
        sl=slice(i,i+50000)
        out[sl]=tree.predict(eval_x[sl,:x.shape[1]],raw_score=True,num_threads=2)
    assert np.isfinite(out).all()
    return label,out,dict(card=sha(card),weights=sha(path),trees=tree.current_iteration())
def run(unit,base,year):
    assert year in (2022,2023) and sha(source.__file__)==DESIGN
    dest=ROOT/unit/f'{year}.json';scores=SCR/unit/f'{year}.npz'
    home=HOME/'models/discovery'/unit/str(year);home.mkdir(parents=True,exist_ok=True)
    test,hh=bank(base,year)
    blocked=np.zeros(WIDTH,bool);blocked[test.risk]=True
    seq=[];sources={str(year):hh};checks=[]
    for prev in range(2021,year):
        h,sources[str(prev)]=bank(base,prev)
        use,y,summary=clock(year,prev,h,test,blocked)
        checks.append(summary)
        x=h.x[use].astype('f')
        shift=move(h.ids,use,4304+prev)
        g=h.ids[use].astype('i8')
        assert not np.isin(g,test.risk).any()
        seq.append((x,(y>0).astype('f'),x[shift],g+WIDTH*(prev-2021),
                   np.nonzero(use)[0].astype('i8')+1000000*(prev-2021)))
        del h
    x,y,moved,target,ligand=[np.concatenate(t)for t in zip(*seq)]
    del seq
    target_fit,nt=conditional(target,y)
    ligand_fit,nl=conditional(ligand,y)
    setup=dict(year=year,plan=sha(PLAN),code=sha(__file__),ancestor=DESIGN,pins=sources,
               history=SET,address=EVENT,calibration=checks,held_labels=False,
               informative_targets=nt,informative_compounds=nl,examples=len(y),actives=int(y.sum()),
               target=stamp(target),ligand=stamp(ligand))
    if dest.exists():
        m=pin(dest,sha(dest));assert m['setup']==setup and m['forecast']==sha(scores);return
    log('SETUP',year,nt,nl,len(y),int(y.sum()))
    eval_x=test.x[test.valid].astype('f')
    tasks=[(arm,loss,seed)for arm in ARMS for loss in LOSSES for seed in SEEDS]
    def worker(task):
        return model(task,(x,y,moved),eval_x,(target_fit,ligand_fit),setup,home)
    models={};fields={}
    with ThreadPoolExecutor(max_workers=min(THREADS//2,9))as pool:
        for key,x0,proof in pool.map(worker,tasks):
            fields[key]=x0;models[key]=proof
            log('MODEL',key,proof['trees'])
    averaged={k+'_'+m:np.mean([fields[f'{k}_{m}_{s}']for s in SEEDS],axis=0)
              for k in ARMS for m in LOSSES}
    pred=save(scores,False,**averaged)
    proof=receipt(dest,dict(setup=setup,models=models,forecast=pred,job=os.environ['PBS_JOBID'],
                 release=os.environ['REL']))
    log('ISSUED',year,proof)
if __name__=='__main__':
    with threadpool_limits(1,user_api='blas'):run(*sys.argv[1:3],2021+int(sys.argv[3]))
