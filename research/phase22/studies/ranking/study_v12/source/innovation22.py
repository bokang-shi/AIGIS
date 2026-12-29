"""Role-safe fusion of native ranking signals and the new historical chemistry bank.

Only independent per-molecule features enter. For each outer role, the four
native feature packets use the original nested exclusions. Omit the outer
role again from the new response labels. Three inner fits create training
proposals for the subsequent pair competition. The fourth scores the outer
role. Historical models were trained before the receiver period. Their
36 unrestricted proposals are the only columns used here.
"""
from vault import *
from types import SimpleNamespace as NS
from scipy.special import expit,log_expit
import lightgbm as gb
import argparse
DIR=OUT/'innovation'
ARCH=OUT/'chemical_memory'
NATIVE=np.r_[0:34,37:61,63:81,84:94,94:132,143:159,160:171,173:181,183:190,192:204]
EXTRA=np.r_[13:17,19:42,46:52,59:61]
SUMMARY=('memory','global_only','no_bio')
STRIDE=72
def align(ids,target):
    # Align observed candidate supports without materialising n x q x p.
    mapping=np.full((len(ids),P+1),-1,'i2')
    j=np.arange(len(ids))[:,None]
    mapping[j,ids]=np.arange(ids.shape[1],dtype='i2')
    mapping[:,P]=-1
    return mapping[j,target]
def issues(ids,z):
    feature=[];receipts={}
    # Top 36 independent historical proposals. Archive-menu columns are
    # deliberately omitted to avoid exposing another outer role's features.
    for name in SUMMARY:
        p=ARCH/f'models/{name}/complete.json'
        stages=file(p)
        assert stages['experiment']['input']['episode']==EPISODES
        receipts[name]=sha(p)
        v=read(check(p.parent/'e3.npz',stages['files']['e3.npz']))
        eq(v['q'],np.flatnonzero(z['safe']))
        proto=np.full((N,36),P,'i2');proto[v['q']]=v['ids'][:,60:]
        scores=np.zeros((N,36,3),'f');scores[v['q']]=v['logit'][:,60:]
        position=align(proto,ids)
        ok=position>=0
        j=np.arange(N)[:,None]
        report,sign,direct=scores[j,position.clip(min=0)].transpose(2,0,1)
        likelihood=np.logaddexp(log_expit(direct),log_expit(report)+log_expit(sign))-.693147
        selected=[position,np.where(ok,report,-16.),np.where(ok,sign,0.),
                  np.where(ok,direct,-16.),np.where(ok,likelihood,-16.)]
        feature.extend([a.astype('f2')for a in selected])
    return np.stack(feature,-1),receipts
def observations(ids,z):
    path=ARCH/'assays/role4.npz';card=file(path.with_suffix('.json'))
    data=read(check(path,card['forecast']))
    q=data['q'];eq(q,np.flatnonzero(z['safe']))
    axis=np.r_[z['eligible'],P]
    inputs=np.full((N,48),P,'i2');inputs[q]=axis[data['ids']]
    indices=align(inputs,ids)
    x=data['observations']
    # Local peak and rank in five fingerprint views, then distinct molecules,
    # documents, scaffolds, potency and panel concentration by sign.
    block=np.r_[0:40:8,2:40:8,40:54]
    keep=np.r_[block,54+block]
    output=np.zeros((*ids.shape,len(keep)),'u1')
    for i in range(0,len(q),1024):
        r=q[i:i+1024];m=indices[r];rows=np.arange(i,i+len(r))[:,None]
        subset=x[rows,m.clip(min=0)]
        output[r]=np.where((m>=0)[:,:,None],subset[:,:,keep],0)
    return output,card['forecast']
def target_prior():
    from proof22 import dated
    from exposure22 import episodes
    d=dated();safe=~episodes()['disjoint'][d.i]
    yes=(d.label>0)&safe;weak=(d.label<0)&safe
    def count(mask):return np.bincount(d.target[mask],minlength=P+1)
    pos=count(yes);neg=count(weak)
    ligand=np.bincount(d.i)
    mixed=np.bincount(d.i[yes],minlength=len(ligand))>0
    mixed&=np.bincount(d.i[weak],minlength=len(ligand))>0
    def docs(mask):
        key=d.target[mask].astype('i8')*100000+d.doc[mask]
        assert d.doc.max()<100000
        return np.bincount(np.unique(key)//100000,minlength=P+1)
    def ratio(mask):return (count(mask)+.5)/(pos+neg+1.)
    return np.column_stack([np.log(pos+.5),np.log(neg+.5),np.log((pos+1.)/(neg+1.)),
        np.log1p(docs(yes)),np.log1p(docs(weak)),ratio(yes&(ligand[d.i]<=2)),
        ratio(weak&(ligand[d.i]<=2)),ratio(safe&mixed[d.i]),ratio(safe&(d.year>=2020)),
        ratio(yes&np.isfinite(d.px)&(d.px>=7.))]).astype('f2')
def inputs(k):
    z=roster()
    stamp=file(OUT/'cache/ready.json')
    def known(f):return check(f,stamp['inputs'][f.relative_to(ROOT).as_posix()])
    bp=known(EARLY/f'base_{k}.npz')
    base=known(EARLY/f'cache/base_{k}.npy')
    ids=read(bp,'ids')['ids'][:,:STRIDE].copy()
    train,y,total=train_only(k,z,ids)
    ids[ids<0]=P
    fpath=f'role{k}.npy'
    native=check(OUT/'cache'/fpath,stamp['outputs'][fpath])
    historical=target_prior()
    ext,model=issues(ids,z)
    local,organic=observations(ids,z)
    a=np.load(native,mmap_mode='r')
    b=np.load(base,mmap_mode='r')
    assert a.shape==(*ids.shape,204)and b.shape[0]==N
    q=np.arange(N)[:,None]
    valid=(ids<P)&z['safe'][:,None]
    leader=np.where(valid,a[:,:,47].astype("f"),-1.e7)
    leader_gap=leader-leader.max(1,keepdims=True)
    order=np.argsort(np.argsort(-leader,axis=1),axis=1)
    analog=np.maximum(ext[:,:,4],ext[:,:,9])
    analog=np.maximum(analog,ext[:,:,14]).astype('f')
    hetero=np.abs(ext[:,:,4]-ext[:,:,9])
    historical_gap=analog-analog.max(1,keepdims=True)
    frequency=historical[ids,0]
    local_active=local[:,:,:5].max(2).astype('f')/255.
    local_weak=local[:,:,24:29].max(2).astype('f')/255.
    utility=leader_gap-historical_gap
    residual=np.stack([leader_gap.clip(-80,80),order,analog,hetero,historical_gap,
            utility.clip(-80,80),local_active,local_weak,local_active-local_weak,
            analog-.45*frequency,analog+.5*frequency,local_active+.06*analog],axis=2).astype('f2')
    inputs=dict(features=sha(OUT/'cache/ready.json'),historical=model,local=organic,
        response=OBS,eligible=sig(z['eligible']),role=k,train=sig(train),ids=sig(ids),packet=EPISODES)
    return NS(valid=valid,native=a,prior=historical,external=ext,local=local,role=k,
        base=b,ids=ids,truth=y,total=total,training=train,residual=residual,roster=z,
        weights=np.bincount(z['groups'])[z['groups']].astype('f')**-.18,
        recipe=inputs,leader=leader,order=order)
def fields(d,q,j):
    # Design blocks are explicitly separated for reproducible ablations.
    n=len(q);p=len(NATIVE)+len(EXTRA)+d.prior.shape[1]+d.external.shape[2]+d.local.shape[2]+d.residual.shape[2]
    x=np.empty((n,p),'f')
    def place(offset,col,scale=1.):
        x[:,offset:offset+col.shape[1]]=col
        if scale!=1.:x[:,offset:offset+col.shape[1]]*=scale
        return offset+col.shape[1]
    c=place(0,d.native[q,j][:,NATIVE])
    c=place(c,d.base[q,j][:,EXTRA])
    c=place(c,d.prior[d.ids[q,j]])
    c=place(c,d.external[q,j])
    c=place(c,d.local[q,j],1./255.)
    c=place(c,d.residual[q,j])
    assert c==p and np.isfinite(x).all()
    return x
def fit(pairs,d,train,objective,k,threads):
    q,j=pairs;labels=d.truth[q,j]
    assert train[q].all()
    if objective=='sign':
        assert np.all(labels!=0)
    if objective=='report':y=labels!=0
    else:y=labels>0
    weight=d.weights[q].copy()
    if objective!='sign':
        tail=(d.order[q,j]>=12)&(labels==0)&(d.external[q,j,0]<0)&(d.external[q,j,5]<0)
        # The sampled ordinary tail remains slightly discounted.
        weight[tail]*=5.
    if objective=='sign':weight/=np.maximum(1.,(d.truth!=0).sum(1)[q])**.35
    weight/=weight.mean()
    cfg=dict(objective='binary',metric='None',learning_rate=.066,num_leaves=14,
       max_bin=95,min_data_in_leaf=55 if objective=='sign'else 110,
       min_sum_hessian_in_leaf=2.,lambda_l2=3.,feature_fraction=.68,bagging_fraction=.84,
       bagging_freq=1,force_col_wise=True,deterministic=True,num_threads=threads,verbosity=-1,seed=59011+k)
    x=fields(d,q,j)
    dataset=gb.Dataset(x,label=y.astype('f'),weight=weight,free_raw_data=True)
    rounds={'sign':95,'active':137,'report':123}[objective]
    model=gb.train(cfg,dataset,num_boost_round=rounds)
    return model,dict(params=cfg,iterations=rounds,rows=len(q),positive=int(y.sum()),sample=sig(np.column_stack([q,j])))
def competition(d,g,threads):
    k=d.role
    dest=DIR/f'role{k}'/f'score{g}'
    done=dest/'manifest.json'
    body=dict(inputs=d.recipe,hold=g,code=sha(Path(__file__)),lgb=gb.__version__)
    if done.exists():
        rec=file(done);assert rec['configuration']==body
        for key,h in rec['files'].items():check(dest/key,h)
        return
    start=time.time()
    hold=d.roster['fold']==g
    train=d.training&~hold
    assert not np.intersect1d(d.roster['groups'][train],d.roster['groups'][hold]).size
    masks=d.valid&train[:,None]
    exposed=(d.truth!=0)&masks
    rng=np.random.default_rng(140008+10*k+g)
    ordinary=(d.order<12)|(d.external[:,:,0]>=0)|(d.external[:,:,5]>=0)|(rng.random(d.valid.shape)<.105)
    sample=np.where(masks&(exposed|ordinary))
    q=np.flatnonzero(hold&d.roster['safe'])
    records={};files={};pred=[]
    ix,j=np.where(d.valid[q])
    for name in ('active','report','sign'):
        cases=np.where(exposed)if name=='sign'else sample
        model,rec=fit(cases,d,train,name,k*10+g,threads)
        if k==g:
            p=dest/(name+'.txt')
            atomic(p,lambda f:f.write(model.model_to_string().encode('utf8')))
            files[p.name]=sha(p)
        records[name]=rec
        row=np.zeros((len(q),STRIDE),'f')
        for start_at in range(0,len(ix),40000):
            r=ix[start_at:start_at+40000];t=j[start_at:start_at+40000]
            row[r,t]=model.predict(fields(d,q[r],t),raw_score=True,num_threads=threads)
        assert np.isfinite(row).all()
        pred.append(row)
        del model,row
        gc.collect()
        log('role',k,g,name,'n',len(cases[0]),'sec',round(time.time()-start,1))
    p=dest/'predictions.npz'
    npz(p,q=q,ids=d.ids[q],logits=np.stack(pred,-1))
    files[p.name]=sha(p)
    report(done,dict(configuration=body,fields=records,files=files,elapsed=round(time.time()-start,1)))
def main():
    p=argparse.ArgumentParser();p.add_argument('--role',nargs='+',type=int,default=[0,1,2,3])
    p.add_argument('--threads',type=int,default=4)
    args=p.parse_args()
    for k in args.role:
        assert k in range(4)
        d=inputs(k)
        for g in [k,*[j for j in range(4)if j!=k]]:competition(d,g,args.threads)
        del d;gc.collect()
if __name__=='__main__':main()
