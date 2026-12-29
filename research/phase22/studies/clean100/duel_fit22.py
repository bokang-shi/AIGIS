"""Fit a symmetric pair comparison model on the training slate only."""
from duels22 import *
from argparse import ArgumentParser
PROGRAM=FILES+("duel_fit22.py",)

def design(a,role,head,x,sign):
    assert role in ROLES and head in HEADS
    ix=np.flatnonzero(a.fold!=role)
    assert (role==-1)==(len(ix)==a.n)
    assert not np.intersect1d(a.groups[ix],a.groups[a.fold==role]).size
    t=a.y[ix[:,None],a.order[ix]]
    conflict=t[:,U]!=t[:,V]
    weights=np.ones(conflict.shape)
    broad=np.ones(len(ix))
    if head=="emphasised":
        broad=np.minimum(a.total[ix].astype(float),5.)
        # Weight early comparisons without using the decision subject's outcomes.
        weights*=1./np.sqrt((1.+U)*(1.+V))[None,:]
    weights*=conflict
    weights/=np.maximum(1.e-12,weights.sum(1,keepdims=True))
    weights*=broad[:,None]
    i,j=np.nonzero(conflict)
    selected=ix[i]
    xx=x[selected,j]
    label=t[i,U[j]]
    assert np.all(t[i,V[j]]==1-label)
    wt=weights[i,j]
    assert np.all(wt>0)
    wt=wt/wt.mean()
    training=np.concatenate([xx,xx*sign],axis=0)
    y=np.r_[label,1-label]
    importance=np.r_[wt,wt]
    assert np.isfinite(training).all() and np.array_equal(training[:len(xx)],training[len(xx):]*sign)
    return NS(x=training,t=y,w=importance,used=int(conflict.any(1).sum()),queries=len(ix),
              groups=int(np.unique(a.groups[ix]).size),comparisons=len(xx))

def design_weights(a,role,head):
    assert head=="emphasised"
    ix=np.flatnonzero(a.fold!=role)
    t=a.y[ix[:,None],a.order[ix]]
    conflict=t[:,U]!=t[:,V]
    weights=conflict.astype("d")/np.sqrt((1.+U)*(1.+V))[None,:]
    weights/=np.maximum(1.e-12,weights.sum(1,keepdims=True))
    weights*=np.minimum(a.total[ix].astype(float),5.)[:,None]
    selected=weights[conflict]
    selected/=selected.mean()
    return np.r_[selected,selected]

def predict(booster,sign,x,batch):
    assert len(batch)==len(x)
    votes=np.zeros((len(batch),SIZE),"f")
    for lo in range(0,len(batch),1024):
        sl=slice(lo,lo+1024)
        data=x[sl].reshape(-1,len(sign))
        scores=booster.predict(data,raw_score=True,num_threads=THREADS)
        reversed=booster.predict(data*sign,raw_score=True,num_threads=THREADS)
        out=.5*(scores-reversed)
        votes[sl]=out.reshape(len(batch[sl]),SIZE)
    assert np.isfinite(votes).all()
    np.testing.assert_allclose(expit(votes)+expit(-votes),1.,atol=2.e-7)
    return votes

def fit_one(data,head,variant,seed,role,views,sign,ix,parents):
    stem=f"{variant}_{head}_r{role}_s{seed}"
    card=FITS/(stem+".json")
    model=card.with_suffix(".txt")
    packet=card.with_suffix(".npz")
    spec=dict(variant=variant,role=role,seed=seed,head=head,source=signed(*PROGRAM),
        parents=parents,used=data.used,eligible=data.queries,groups=data.groups,
        comparisons=data.comparisons,dimensions=data.x.shape[1],lightgbm=lg.__version__,iterations=ROUNDS)
    if card.exists():
        rec=get(card)
        assert rec["settings"]==spec and rec["model"]==sha(model)and rec["pred"]==sha(packet)
        return
    clock=time.time()
    options=dict(metric="None",objective="binary",learning_rate=.055,num_leaves=17,
            verbosity=-1,num_threads=THREADS,seed=seed+role+1,max_bin=95,
            feature_fraction=.68,min_data_in_leaf=88,lambda_l2=6.,
            deterministic=True,force_col_wise=True)
    training=lg.Dataset(data.x,label=data.t,weight=data.w)
    tree=lg.train(options,training,num_boost_round=ROUNDS)
    assert tree.current_iteration()==ROUNDS
    tree.save_model(str(model))
    restore=lg.Booster(model_file=str(model))
    check=data.x[:256]
    np.testing.assert_allclose(tree.predict(check,num_threads=1),restore.predict(check,num_threads=1),atol=1.e-8)
    results={name:predict(restore,sign,x,ix)for name,x in views.items()}
    assert tuple(results.keys())==PANELS
    save(packet,query=ix,**results)
    clock=time.time()-clock
    js(card,dict(settings=spec,model=sha(model),pred=sha(packet),trains_on="original",
        predicts=["original","diagonal"],uses_application_outcomes=False,seconds=clock))
    log("saved",stem,len(ix),round(clock,2),data.used,data.comparisons)

def run(seeds,variants):
    assert set(seeds)<=set(SEEDS)and set(variants)<=set(SETTINGS)
    FITS.mkdir(exist_ok=True,parents=True)
    full_source=source(FIT)
    a=NS(**{field:getattr(full_source,field) for field in ("n","groups","fold","ids","y","order","diag","total")})
    del full_source
    full_source=source(APPLY)
    b=NS(**{field:getattr(full_source,field)for field in ("n","order","diag","ids")})
    del full_source
    gc.collect()
    parents={k.name:sha(k)for k in FIELDS.glob("*.json")};assert len(parents)==4
    for variant in variants:
        for role in ROLES:
            stage=APPLY if role==-1 else FIT
            src=b if role==-1 else a
            ix=np.arange(b.n) if role==-1 else np.flatnonzero(a.fold==role)
            full,sign,ids=matrix(FIT,"original",variant)
            np.testing.assert_array_equal(ids,a.ids[np.arange(a.n)[:,None],a.order])
            # Hold only one training matrix and the evaluated subsets in memory.
            first=design(a,role,HEADS[0],full,sign)
            second_weight=design_weights(a,role,HEADS[1])
            assert len(second_weight)==len(first.w)
            del full
            views={}
            for name in PANELS:
                x,verify,ids=matrix(stage,name,variant,index=ix)
                slots=src.order if name=="original"else src.diag
                np.testing.assert_array_equal(ids,src.ids[ix[:,None],slots[ix]])
                np.testing.assert_array_equal(sign,verify)
                views[name]=x
            for head in HEADS:
                if head==HEADS[1]:
                    first.w=second_weight
                for seed in seeds:
                    fit_one(first,head,variant,seed,role,views,sign,ix,parents)
            del views,x,first
            gc.collect()
if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    parser.add_argument("--variants",nargs="+",default=SETTINGS)
    config=parser.parse_args()
    with threadpool_limits(1,user_api="blas"):
        run(config.seeds,config.variants)
