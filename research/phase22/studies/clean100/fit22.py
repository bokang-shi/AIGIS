"""Query-balanced development estimators. The fit code cannot read application outcomes."""
from core22 import *
from local22 import PATCH
from argparse import ArgumentParser

FEATURES=("core","ligand","projected","reassigned")
LOSSES=("record","rank","first")
NOM=20
ROOT=N/"learn"
DESIGN=("local22.py","fit22.py")
STEPS=dict(record=120,rank=96,first=120)
SEEDS=(18061,35911,75553)
ROLES=(0,1,2,3,-1)
def cohort(a):
    row=np.arange(a.n)[:,None]
    protected=np.zeros_like(a.ids,dtype=bool)
    protected[row,a.order]=1
    tail=np.where(protected,-np.inf,a.gate)
    extra=np.argsort(-tail,kind="stable",axis=1)[:,:NOM-10]
    order=np.concatenate([a.order,extra],1)
    assert order.shape==(a.n,NOM) and np.all(np.diff(np.sort(order,1),1,1)>0)
    return order

def matrix(a,case):
    assert case in FEATURES
    card=get(PATCH/(a.stage+".json"))
    assert card["program"]==signed("local22.py")
    assert all(card["inputs"][k]==v for k,v in a.paths.items())
    path=PATCH/(a.stage+".npz")
    assert card["packet"]==sha(path)
    features=[prior.basic(a)]
    count=np.bincount(a.ref[np.diff(a.ref.indptr)>=5].indices,minlength=len(a.axis))
    features.append(np.log((count[a.ids]+.5)/(a.freq[a.ids]+1.)).astype("f")[:,:,None])
    with np.load(path) as z:
        np.testing.assert_array_equal(z["ids"],a.ids)
        if case!="core":
            features.append(z["ligand"])
        if case not in ("core","ligand"):
            features.append(z[case])
    x=np.concatenate(features,2)
    assert x.dtype==np.float32 and np.isfinite(x).all()
    return x

def first_objective(scores,y,w):
    z=scores.reshape(y.shape)
    complete=np.all(y,1,keepdims=True)
    valid=(~complete)&np.any(y,1,keepdims=True)
    # Empty and fully positive groups contribute neither gradient nor Hessian.
    active=np.where(y|(~valid),z,-np.inf)
    p=softmax(z,axis=1)
    q=softmax(active,axis=1)
    grad=(p-q)*w*valid
    curvature=(p*(1-p)+q*(1-q))*w*valid
    return grad.ravel(),curvature.ravel()

def check_objective():
    from scipy.special import logsumexp
    x=np.random.default_rng(817).standard_normal((6,5))
    y=np.array([[1,0,1,1,0],[0,0,0,0,0],[1,1,1,1,1],
        [0,0,1,0,0],[0,1,1,1,1],[1,0,0,0,0]],bool)
    w=(1+np.arange(len(x))*.1)[:,None]
    def risk(z):
        score=z.reshape(y.shape)
        a=logsumexp(score,1)
        b=logsumexp(np.where(y,score,-np.inf),1)
        return np.dot((a-np.where(y.any(1),b,a)),w.ravel())
    g,hess=first_objective(x.ravel(),y,w)
    eps=1e-5
    numeric=np.array([(risk(x.ravel()+eps*d)-risk(x.ravel()-eps*d))/(2*eps)for d in np.eye(x.size)])
    np.testing.assert_allclose(g,numeric,atol=1e-8)
    assert np.all(hess>=0)
    assert np.all(hess.reshape(y.shape)[[1,2]]==0)
    np.testing.assert_allclose(g.reshape(x.shape).sum(1),0,atol=2e-14)
    np.testing.assert_allclose(risk(x),risk(x+np.arange(len(x))[:,None]),atol=2e-14)
    assert risk(x-.01*g.reshape(x.shape))<risk(x)

def context(a,x,b,xb,role):
    assert role in ROLES
    ref=a.fold!=role
    ix=np.flatnonzero(ref)
    assert (a.n==len(ix))==(role==-1)
    assert not np.intersect1d(a.groups[ix],a.groups[~ref]).size
    ev=np.flatnonzero(~ref) if role>=0 else np.arange(b.n)
    choices=cohort(a)[ix]
    target=a.y[ix[:,None],choices].astype(bool)
    weight=np.minimum(np.sqrt(a.total[ix]),4.)
    weight/=weight.mean()
    train=x[ix[:,None],choices].reshape(-1,x.shape[2])
    test=(x[ev]if role>=0 else xb).reshape(-1,x.shape[2])
    return NS(train=train,score=test,query=ev,t=target,w=weight,
        groups=int(len(np.unique(a.groups[ix]))),eligible=int(np.sum(target.any(1)&(~target.all(1)))))

def train(data,loss,case,role,seed,output,dependencies):
    label=f"{case}_{loss}_s{seed}_r{role}"
    directory=output/label
    receipt=directory.with_suffix(".json")
    model=directory.with_suffix(".txt")
    product=directory.with_suffix(".npz")
    what=dict(feature=case,loss=loss,role=role,seed=seed,trees=STEPS[loss],width=data.train.shape[1],
          fit_queries=len(data.t),fit_groups=data.groups,relevant_first=data.eligible,
          scored_queries=len(data.query),inputs=dependencies,program=signed(*DESIGN),lightgbm=lg.__version__)
    if receipt.exists():
        meta=get(receipt)
        assert meta["settings"]==what and meta["model"]==sha(model) and meta["output"]==sha(product)
        return
    clock=time.time()
    t=data.t
    wt=np.repeat(data.w,NOM)
    group=np.full(len(t),NOM,np.int32)
    seed_value=seed+role+1
    args=dict(metric="None",objective="binary",learning_rate=.056,num_leaves=18,
         verbosity=-1,num_threads=THREADS,seed=seed_value,max_bin=95,feature_fraction=.75,
         min_data_in_leaf=54,lambda_l2=5.5,deterministic=True,force_col_wise=True)
    if loss=="rank":
        args.update(objective="lambdarank",lambdarank_truncation_level=2)
    if loss=="first":
        def objective(raw,pack):
            return first_objective(raw,t,data.w[:,None])
        args.update(objective=objective)
    dataset=lg.Dataset(data.train,label=t.astype("f").ravel(),
        group=group if loss!="record" else None,weight=None if loss=="first" else wt)
    fit=lg.train(args,dataset,num_boost_round=STEPS[loss])
    assert fit.current_iteration()==STEPS[loss]
    fit.save_model(str(model))
    reload=lg.Booster(model_file=str(model))
    target=reload.predict(data.score,raw_score=True,num_threads=THREADS)
    expected=fit.predict(data.score[:128],raw_score=True,num_threads=1)
    np.testing.assert_allclose(expected,target[:128],atol=1.e-7)
    forecast=target.reshape(len(data.query),64).astype("f")
    assert np.isfinite(forecast).all()
    save(product,index=data.query,pred=forecast)
    elapsed=time.time()-clock
    js(receipt,dict(settings=what,model=sha(model),output=sha(product),seconds=elapsed,
        application_outcomes_read=False,raw_hash=h(forecast),full_trees=int(fit.current_iteration())))
    log("saved",label,round(elapsed,2),forecast.shape)

def run(seeds,cases,roles,losses):
    assert set(seeds)<=set(SEEDS)
    assert set(cases)<=set(FEATURES)
    assert set(roles)<=set(ROLES)
    assert set(losses)<=set(LOSSES)
    check_objective()
    clock=time.time()
    ROOT.mkdir(exist_ok=True,parents=True)
    a=source(FIT)
    b=source(APPLY)
    checks={stage:sha(PATCH/(stage+".json"))for stage in (FIT,APPLY)}
    for case in cases:
        x=matrix(a,case);xb=matrix(b,case)
        assert x.shape[2]==xb.shape[2]
        log("features",case,x.shape)
        for role in roles:
            data=context(a,x,b,xb,role)
            for seed in seeds:
                for loss in losses:
                    train(data,loss,case,role,seed,ROOT,checks)
            del data
        del x,xb
        gc.collect()
    log("finished",round(time.time()-clock,1))

if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--seeds",nargs="+",type=int,default=SEEDS[:1])
    p.add_argument("--cases",nargs="+",default=FEATURES)
    p.add_argument("--roles",nargs="+",type=int,default=ROLES)
    p.add_argument("--losses",nargs="+",default=LOSSES)
    args=p.parse_args()
    with threadpool_limits(1,user_api="blas"):
        run(args.seeds,args.cases,args.roles,args.losses)
