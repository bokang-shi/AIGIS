"""Calibrated pointwise, coverage, response and expected-AP rankers.

The custom tree objective weights positive-versus-rival swaps by the exact
difference in truncated average precision under the current order. Zero
credit pairs receive a small exploration weight. Signed variants additionally
penalize promotion of a measured weak rival. Only other outer roles train,
and early stopping never consults the receiving role.
"""
from corroborate_material22 import *
import gzip
import lightgbm as gb
from scipy.special import expit
CORE=('active','assay','sign','mass','ordinal','ap','preference','weak')
def verified(name,mode,k):
    home,temp=folder(name);path=home/'material.json'
    receipt=json.loads(path.read_bytes())
    assert receipt['input']==ARCHIVE and receipt['design']==stamp()
    key=mode+str(k)
    note=home/(key+'.json')
    assert sha(note)==receipt['issued'][key]
    meta=json.loads(note.read_bytes())
    assert meta['design']['mode']==mode and meta['design']['k']==k and meta['design']['files']==stamp()
    raw=data(temp/(key+'.npz'),meta['values'],meta['properties'])
    for v,h in meta['properties'].items():assert digest(raw[v])==h
    assert raw['x'].shape==(N,COUNT,len(meta['names']))and np.isfinite(raw['x']).all()
    assert digest(raw['role'])==receipt['folds']and digest(raw['q'])==receipt['roster']
    assert digest(raw['axis'])==receipt['axis']
    assert np.isin(raw['ids'],raw['axis']).all()
    assert (np.diff(np.sort(raw['ids'],axis=1),axis=1)>0).all()
    return NS(**raw,source=sha(path),pins=sha(note),columns=meta['names'],role_id=k,mode=mode)
def truth(z):
    p=Path(os.environ['BEN'])/'inputs/bank_later.npz'
    b=data(p,LATER,['q','fold','groups','pos','neg','ok'])
    EQ(b['q'][z.q],z.q);EQ(z.role,b['fold'][z.q]);EQ(z.axis,np.flatnonzero(b['ok']))
    held=z.role==z.role_id
    fit=~held
    group=b['groups'][z.q]
    assert not np.intersect1d(group[held],group[fit]).size
    allowed=np.zeros(len(b['q']),bool)
    allowed[z.q[fit]]=True
    indices=z.q[fit,None].astype('i8')*2637+z.ids[fit]
    y=np.zeros_like(indices,'i1');references={}
    total=np.zeros(len(b['q']),int)
    for tag,v in [('pos',1),('neg',-1)]:
        addr=b[tag]
        addr=addr[allowed[addr//2637]]
        assert np.isin(addr//2637,z.q[fit]).all()and not np.isin(addr//2637,z.q[held]).any()
        references[tag]=digest(addr)
        flag=np.isin(indices,addr);assert not y[flag].any()
        y[flag]=v
        if v>0:total=np.bincount(addr//2637,minlength=len(b['q']))
    assert not total[z.q[held]].any()and not allowed[15874]
    _,inv,num=np.unique(group[fit],return_counts=True,return_inverse=True)
    return NS(fit=fit,test=held,truth=y,total=total[z.q[fit]],size=num[inv.ravel()],proof=references)
def build(z,rows,recipe):
    # Direct target correspondence uses the same candidates and inputs.
    # This is a conditional test of these fields and the older polarity
    # matrices. The frozen historical experts retain their own evidence.
    if recipe=='swap':drop=('related_',)
    elif recipe=='without':drop=('related_','reassigned_')
    elif recipe=='nostudy':drop=('reassigned_','previous_','annual_a1','annual_b1')
    elif recipe=='local':drop=('reassigned_','route_','library_','previous_','history_')
    elif recipe=='abstract':drop=('reassigned_','xgraph','graph_','contrast_')
    elif recipe in ('full','rare','sharp','stable'):drop=('reassigned_',)
    else:raise ValueError(recipe)
    head=[k for k,col in enumerate(z.columns)if not col.startswith(drop)]
    features=[z.columns[k]for k in head]
    assert len(features)==len(set(features))
    assert not any(s in features for s in ('id','group','target','fold','role','ligand','paper'))
    train=z.x[rows.fit][:,:,head].astype('f')
    test=z.x[rows.test][:,:,head].astype('f')
    return NS(train=np.ascontiguousarray(train),test=np.ascontiguousarray(test),names=features)
def transpositions(actual,negative=False,extra=1.):
    """Return a callable loss over rows with at least one active nominee."""
    width=actual.shape[1]
    yes=actual>0
    query,positive=np.nonzero(yes)
    r,j=np.nonzero(~yes[query]);q=query[r];i=positive[r]
    left=q*width+i;right=q*width+j
    assert (actual[q,i]>0).all()and (actual[q,j]<=0).all()
    mult=np.where(actual[q,j]<0,extra,1.)if negative else np.ones(len(q))
    return q,i,j,left,right,mult
def weight_at_current_order(values,label,slots,budget=10):
    q,i,j,left,right,mult=slots
    width=label.shape[1]
    order=np.argsort(-values,axis=1,kind='stable')
    rank=np.argsort(order,axis=1,kind='stable')
    a=rank[q,i];b=rank[q,j]
    yes=cast(label>0,order)
    c=yes.cumsum(1)
    weight=np.where(np.arange(width)<budget,1./(1.+np.arange(width)),0.)
    sums=np.cumsum(yes*weight,axis=1)
    # Removing the earlier rank changes all intervening active precisions.
    down=(c[q,a]*weight[a]-c[q,b]*weight[b]+sums[q,b]-sums[q,a])
    up=(c[q,b]+1)*weight[b]-c[q,a]*weight[a]+sums[q,a]-sums[q,b]-weight[a]
    gain=np.where(a<b,down,up)
    assert np.min(gain)>-1.e-8
    return gain.clip(min=0.)*mult
def expected_ap(label,total,weights,charged,extra,regularization):
    pair=transpositions(label,charged,extra)
    q,i,j,left,right,mult=pair
    fixed=weights[q]/total[q].clip(min=1)
    def criterion(raw,train):
        x=raw.reshape(label.shape)
        weight=(weight_at_current_order(x,label,pair)+regularization*mult)*fixed
        p=expit(raw[right]-raw[left])
        force=p*weight
        curvature=force*(1.-p)
        g=np.bincount(right,weights=force,minlength=len(raw))-np.bincount(left,weights=force,minlength=len(raw))
        h=np.bincount(right,weights=curvature,minlength=len(raw))+np.bincount(left,weights=curvature,minlength=len(raw))
        return g,h.clip(min=.00001)
    return criterion
def controls():
    # Check exact swap arithmetic independently on multi-active examples,
    # including positives beyond K and slots entirely outside the budget.
    rng=np.random.default_rng(820145)
    for n in (5,16,26):
        label=rng.choice([-1,0,1],size=(21,n));label[:,0]=1;label[:,1]=-1
        data=rng.standard_normal((21,n))
        idx=transpositions(label)
        values=weight_at_current_order(data,label,idx)
        order=np.argsort(-data,axis=1,kind='stable')
        def raw(labels):
            a=labels[:10]>0
            return (a*a.cumsum()/np.arange(1,len(a)+1)).sum()
        for expected,q,i,j in zip(values,*idx[:3]):
            alternative=label[q].copy();alternative[i],alternative[j]=alternative[j],alternative[i]
            truth=abs(raw(label[q,order[q]])-raw(alternative[order[q]]))
            if abs(truth-expected)>1.e-8:raise AssertionError((n,q,i,j,truth,expected))
def setup(recipe,z,rows,task,threads,setting):
    y=rows.truth;yes=y>0;known=y!=0
    size=rows.size.astype('f')
    weight=size**(-.65 if recipe=='rare'else-.27)
    weight/=weight.mean()
    cfg=dict(objective='binary',num_threads=threads,metric='None',learning_rate=.057,
          num_leaves=21,max_bin=95,min_data_in_leaf=89,lambda_l2=4.,feature_fraction=.68,
          bagging_fraction=.92,bagging_freq=2,seed=29871+z.role_id,
          force_col_wise=True,deterministic=True,verbosity=-1)
    if recipe=='stable':cfg.update(num_leaves=11,learning_rate=.07,min_data_in_leaf=136,lambda_l2=6.,seed=5009+z.role_id)
    if recipe=='sharp':cfg.update(num_leaves=36,learning_rate=.049,min_data_in_leaf=52,lambda_l2=2.,seed=966+z.role_id)
    count=170 if recipe!='stable'else 138
    subset=np.ones(len(y),bool)
    groups=None;objective=None
    w=np.broadcast_to(weight[:,None],y.shape).copy()
    label=yes.astype('f')
    if task=='assay':label=known.astype('f')
    elif task=='weak':label=(y<0).astype('f')
    elif task=='mass':
        label=(yes/rows.total[:,None].clip(min=1)).astype('f')
        cfg['objective']='xentropy'
    elif task=='sign':
        subset=known
        w/=known.sum(1,keepdims=True).clip(min=1)**.32
        cfg.update(min_data_in_leaf=44,num_leaves=13,max_bin=87)
        count=127
    elif task in ('ap','preference','ordinal'):
        subset=yes.any(1)&(~yes).any(1)
        groups=np.full(int(subset.sum()),y.shape[1],dtype='i4')
        cfg.update(num_leaves=15,bagging_fraction=1.,bagging_freq=0,min_data_in_leaf=77)
        if task=='ordinal':
            cfg.update(objective='lambdarank',lambdarank_truncation_level=10,lambdarank_norm=True)
        else:
            cfg.update(objective='average_precision_pairs',max_delta_step=1.8,learning_rate=.054)
            objective=expected_ap(y[subset],rows.total[subset],weight[subset],
                                 task=='preference',2.5 if recipe=='sharp'else 1.75,.016)
        count=154
    elif task!='active':raise ValueError(task)
    return NS(cfg=cfg,objective=objective,sample=subset,groups=groups,label=label[subset].ravel(),
              weight=w[subset].ravel().copy(),steps=count)
def fit_one(z,rows,design,recipe,task,path,threads,proof):
    stem=path/(task+'.txt.gz');memo=path/(task+'.json')
    t0=time.time()
    if memo.is_file():
        receipt=json.loads(memo.read_bytes())
        assert receipt['input']==proof and receipt['model']==sha(stem)
        model=gb.Booster(model_str=gzip.decompress(stem.read_bytes()).decode())
    else:
        s=setup(recipe,z,rows,task,threads,None)
        datax=design.train[s.sample].reshape(-1,len(design.names))
        weight=s.weight/s.weight.mean()
        assert len(datax)==len(s.label)==len(weight)
        dataset=gb.Dataset(datax,label=s.label,group=s.groups,weight=weight,
                     feature_name=design.names,free_raw_data=True)
        config=s.cfg.copy()
        if s.objective is not None:config['objective']=s.objective
        model=gb.train(config,dataset,num_boost_round=s.steps)
        assert model.current_iteration()==s.steps
        payload=gzip.compress(model.model_to_string().encode(),compresslevel=5,mtime=0)
        atomic(stem,lambda f:f.write(payload))
        receipt=dict(input=proof,rows=len(datax),units=digest(s.sample),labels=digest(s.label),
            mass=float(s.label.sum()),steps=s.steps,coefficients=s.cfg,model=sha(stem),
            version=gb.__version__,weights=digest(s.weight))
        record(memo,receipt)
        del dataset,datax,s
    value=model.predict(design.test.reshape(-1,len(design.names)),num_threads=threads,raw_score=True)
    assert np.isfinite(value).all()
    log(z.role_id,z.mode,recipe,task,len(value),round(time.time()-t0,2))
    return value.reshape(design.test.shape[:2]).astype('f'),sha(memo)
def grade(source,mode,k,recipe,taskset,home,threads):
    z=verified(source,mode,k)
    rows=truth(z)
    design=build(z,rows,recipe)
    path=home/(mode+str(k)+'_'+recipe);path.mkdir(exist_ok=True)
    conditions=dict(k=k,mode=mode,algorithm=recipe,origin=z.source,features=z.pins,truth=rows.proof,labels=LATER,
           source=sha(Path(__file__)),basis=stamp(),held=digest(z.q[rows.test]),train=digest(z.q[rows.fit]),
           parameters=design.names,tasks=list(taskset),held_labels=0)
    p=path/'inputs.json'
    if p.exists():assert json.loads(p.read_bytes())==conditions
    else:record(p,conditions)
    proof=sha(p)
    cards={};result=dict(q=z.q[rows.test],axis=z.axis,ids=z.ids[rows.test])
    for task in taskset:
        result[task],cards[task]=fit_one(z,rows,design,recipe,task,path,threads,proof)
        gc.collect()
    saved=path/'predictions.npz';atomic(saved,lambda f:np.savez_compressed(f,**result))
    receipt=dict(inputs=proof,files=cards,forecast=sha(saved),digests={key:digest(v)for key,v in result.items()})
    record(path/'scores.json',receipt)
    return sha(path/'scores.json')
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('material');parser.add_argument('mode',choices=['ind','joint'])
    parser.add_argument('recipe');parser.add_argument('roles',nargs='+',type=int)
    parser.add_argument('--tasks',nargs='+',default=list(CORE),choices=CORE)
    parser.add_argument('--workers',type=int,default=2)
    cfg=parser.parse_args()
    controls()
    home,_=folder(os.environ['UNIT']);home.mkdir(exist_ok=True,parents=True)
    workers=min(len(cfg.roles),cfg.workers)
    threads=int(os.environ['THREADS'])//workers
    assert 0<threads and workers>0 and set(cfg.roles)<=set(range(4))
    with threadpool_limits(limits=1,user_api='blas'),ThreadPoolExecutor(max_workers=workers)as pool:
        pending={k:pool.submit(grade,cfg.material,cfg.mode,k,cfg.recipe,cfg.tasks,home,threads)for k in cfg.roles}
        scores={str(k):future.result()for k,future in pending.items()}
    out=home/'run.json'
    record(out,dict(source=sha(Path(__file__)),basis=stamp(),parameters=vars(cfg),database=LATER,
              input=ARCHIVE,scores=scores,job=os.environ['PBS_JOBID'],release=os.environ['REL']))
    log('forecast',sha(out),out.stat().st_size)
if __name__=='__main__':main()
