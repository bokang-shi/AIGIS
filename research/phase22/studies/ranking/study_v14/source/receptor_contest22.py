"""A direct exchange learner for broad held-chemistry retrieval.

Every event offers two distinct nominees to the receiving molecule. The
learner estimates active rescue, weak avoidance and the gain from swapping
the order. Missing assay records do not imply weak evidence. Rescue means
recovering a measured active under this retrieval benchmark.

The slate used for generating challenges is issued without benchmark
outcomes. The complete nested 32-candidate slate is scored before importing
the reference results. This avoids an incidental use of a fitted final order
to sample pairs on its own training rows.
"""
from receptor_merge22 import *
from receptor_set22 import interactions
from concurrent.futures import ThreadPoolExecutor
WIDTH=32
KIND=('gain','displace','avoid')
def features(z):
    common=[];anchor=[]
    for j,key in enumerate(z.columns):
        if key.endswith(('_anchor','_margin','_ref','_max','_top')):continue
        if key in ('base','consensus','proposal','aggregate','retriever','assay_effect','earlier_effect','retained'):
            anchor.append(j)
        elif key.startswith(('native_','annual_a0_','annual_b0_','graph_common_','graph_documented_')):
            if key.endswith(('_prob','_report','_weak','_sign','_position','_weight')):anchor.append(j)
            elif key.endswith(('_difference','_testgap','_pressure','_opposition','_level','_conflict','_confidence','_threat','_leading','_exposure','_shared','_wide')):common.append(j)
        elif key.startswith(('graph_chemical_','graph_core_','graph_reassigned_','graph_plus_w_','graph_transfer_','annual_a1_','annual_b1_')):
            if key.endswith(('_position','_prob','_weak','_sign','_weight')):common.append(j)
        elif key.startswith('scan_'):
            if key[5:]in('active','ordinal','weak','ranking','similarity','broad','mixed','exact','earlier'):anchor.append(j)
            elif key[5:]in('hit_20','weak_20','hit_26','weak_26','hit_31','weak_31','hit_43','weak_43','index','contact','survey','rescue','propensity'):common.append(j)
        elif key.startswith(('route_','previous_','related_'))and key.endswith(('_lead','_dominant','_personal','_weak','_compatible','_specific','_reported','_odds','_molecular','_information','_majority','_local')):
            common.append(j)
        elif key.startswith(('contrast_','xannual_','xgraph_','history_')):common.append(j)
    select=anchor+common
    assert len(set(select))==len(select)>100 and len(anchor)>20
    names=[z.columns[i]for i in select]
    view=np.ascontiguousarray(z.x[:,:,select],dtype='f')
    course=z.x[:,:,z.columns.index('proposal')].astype('f')
    secondary=z.x[:,:,z.columns.index('scan_ranking')].astype('f')
    local=z.x[:,:,z.columns.index('native_position')].astype('f')
    def rank(v):
        return np.argsort(np.argsort(-v,kind='stable',axis=1),kind='stable',axis=1)
    top=rank(course)
    nearest=np.where(local>=32,32,local)
    ranks=rank(secondary)
    voters=np.maximum(1/(1.+top),np.maximum(.83/(1.+nearest),.56/(1.+ranks)))
    position=rank(voters)
    group=[names.index(k)for k in ('base','proposal','native_prob','annual_a0_prob','graph_common_prob','scan_broad','scan_mixed')]
    work=view[:,:,group].astype('f')
    context=np.column_stack([work.max(1),work.std(1),np.sort(work,axis=1)[:,-2],np.median(work,1)]).astype('f')
    assert np.isfinite(context).all()and np.isfinite(voters).all()
    return NS(mask=position,features=view,fields=names,absolute=len(anchor),voters=voters.astype('f'),context=context)
def inputs(z,d,rows,links):
    ids=np.searchsorted(z.axis,z.ids)
    EQ(z.axis[ids],z.ids)
    x=features(z)
    matrix=links.matrix.numpy()
    def slice_rows(select):
        return NS(t=ids[select],x=x.features[select],context=x.context[select],voters=x.voters[select],
          position=x.mask[select],a=x.absolute,banks=matrix)
    return NS(train=slice_rows(rows.fit),test=slice_rows(rows.test),names=x.fields,anchor=x.absolute)
def stamp_x(data,i,a,b):
    x=data.x[i,a];y=data.x[i,b];m=data.a
    left=x[:,:m];right=y[:,:m]
    t=data.t[i,a];u=data.t[i,b]
    s=data.banks[t,u];r=data.banks[u,t]
    assert not np.any(t==u)
    ha=data.voters[i,a];hb=data.voters[i,b]
    offset=data.context[i]
    x0=np.column_stack([x-y,left,right,(left-right)/(np.abs(left)+np.abs(right)+.01),
        s,r,s-r,ha,hb,ha-hb,np.sqrt(ha*hb),offset]).astype('f',copy=False)
    assert np.isfinite(x0).all()
    return x0
def sample(rows,d,policy,seed):
    y=rows.truth
    # Retrieve an observed active over all others, avoid a measured weak
    # over all others, or estimate the signed value including true ties.
    i,a=np.triu_indices(WIDTH,1)
    rng=np.random.default_rng(seed)
    left=y[:,i];right=y[:,a]
    if policy=='displace':
        value=(y>0).astype('f')
        valid=(left>0)!=(right>0)
    elif policy=='avoid':
        value=-(y<0).astype('f')
        valid=(left<0)!=(right<0)
    else:
        value=(y>0).astype('f')-.23*(y<0)
        # Keep all decisive and measured tie pairs, plus all hard ties
        # in the first six positions and an unbiased sample of the rest.
        hard=(d.position[:,i]<6)&(d.position[:,a]<6)
        certain=(left!=0)|(right!=0)
        chance=.045
        valid=certain|hard|(rng.random(left.shape,dtype=np.float32)<chance)
    q,j=np.nonzero(valid)
    swap=rng.random(len(q))<.5
    a0=np.where(swap,i[j],a[j]);b0=np.where(swap,a[j],i[j])
    v=value[q,a0]-value[q,b0]
    bound=d.voters[q,a0]+d.voters[q,b0]
    similarity=np.abs(d.voters[q,a0]-d.voters[q,b0])
    size=rows.size[q].astype('f')**-.27
    overlap=1.+.65*((y[q,a0]!=0)&(y[q,b0]!=0))
    if policy=='gain':
        p=(hard|certain)[q,j]
        w=size*(.055+bound)*overlap/np.where(p,1.,chance)
    else:
        assert np.all(np.abs(v)==1)
        count=np.bincount(q,minlength=len(y))[q]
        w=size*(.075+bound+.18*np.exp(-similarity*7.))*overlap/count**.55
        v=(v>0).astype('f')
    weight=w/w.mean()
    return NS(q=q,a=a0,b=b0,v=v.astype('f'),w=weight.astype('f'))
def fit_model(z,rows,panels,policy,home,manifest,threads):
    note=home/(policy+'.json')
    path=note.with_suffix('.txt.gz')
    seed=81330+z.role_id*31+KIND.index(policy)
    if note.exists():
        card=json.loads(note.read_bytes())
        assert sha(path)==card['model']and card['design']==manifest
        model=gb.Booster(model_str=gzip.decompress(path.read_bytes()).decode())
        return model,sha(note)
    t=time.monotonic()
    s=sample(rows,panels.train,policy,seed)
    count=len(s.q)
    assert count==len(s.w)==len(s.a)==len(s.v)
    for first in range(0,count,18000):
        p=slice(first,first+18000)
        x=stamp_x(panels.train,s.q[p],s.a[p],s.b[p])
        if not first:
            result=np.empty((count,x.shape[1]),'f')
        result[p]=x
    log('learning',z.mode,z.role_id,policy,result.shape,float(s.v.mean()))
    config=dict(objective='regression'if policy=='gain'else'binary',num_threads=threads,
        max_bin=95,num_leaves=24 if policy=='gain'else 18,
        learning_rate=.059,force_col_wise=True,deterministic=True,verbosity=-1,
        feature_fraction=.59,lambda_l2=4.,min_data_in_leaf=150,metric='None',
        seed=seed,feature_pre_filter=False)
    steps=162 if policy=='gain'else 154
    loader=gb.Dataset(result,label=s.v,weight=s.w)
    model=gb.train(config,loader,num_boost_round=steps)
    assert model.current_iteration()==steps
    atomic(path,lambda f:f.write(gzip.compress(model.model_to_string().encode(),mtime=0)))
    record(note,dict(design=manifest,model=sha(path),settings=config,steps=steps,events=count,
        sources=digest(s.q),first=digest(s.a),second=digest(s.b),targets=digest(s.v),weights=digest(s.w),
        samples=len(np.unique(s.q)),width=result.shape[1]))
    log('held',z.mode,z.role_id,policy,round(time.monotonic()-t,2))
    return model,sha(note)
def classify(panels,models,threads):
    d=panels.test
    first,second=np.triu_indices(WIDTH,1)
    n=len(d.t)
    count=len(first)
    value={key:np.empty((n,count),'f2')for key in models}
    step=32
    for j in range(0,n,step):
        rows=np.arange(j,min(n,j+step))
        q=np.repeat(rows,count)
        a=np.tile(first,len(rows));b=np.tile(second,len(rows))
        # Symmetric inference enforces f(i,j)=-f(j,i). No nomination-order
        # field enters the antisymmetry operation.
        x=stamp_x(d,np.r_[q,q],np.r_[a,b],np.r_[b,a])
        for key,m in models.items():
            raw=m.predict(x,raw_score=True,num_threads=threads)
            f,r=np.split(raw,2)
            margin=(.5*(f-r)).reshape(len(rows),count)
            assert np.isfinite(margin).all()
            value[key][rows]=margin
    return value
def issue_role(role,control,bank,d,links,root,threads):
    source=verified('rkPanelA',control.mode,role)
    z=assemble(source,bank,EXTRA,'none')
    del source
    rows=truth(z)
    panels=inputs(z,d,rows,links)
    folder0=root/(control.mode+str(role));folder0.mkdir(exist_ok=True)
    metadata=folder0/'protocol.json'
    fields=dict(mode=z.mode,hold=role,train=digest(z.q[rows.fit]),held=digest(z.q[rows.test]),omitted_signs=0,
        evidence=digest(z.x),indexes=digest(z.ids),stamp=stamp(),source=z.source,features=z.pins,
        columns=panels.names,absolute=panels.anchor,bank=bank.references,truth=rows.proof,
        graph=links.anchor,link_fields=links.sources,program=sha(Path(__file__)),tuning=vars(control))
    if metadata.exists():assert json.loads(metadata.read_bytes())==fields
    else:record(metadata,fields)
    certificate=sha(metadata)
    del z.x
    models={};evidence={}
    for key in KIND:
        models[key],evidence[key]=fit_model(z,rows,panels,key,folder0,certificate,threads)
        gc.collect()
    del panels.train
    results=classify(panels,models,threads)
    results.update(q=z.q[rows.test],ids=z.ids[rows.test],axis=z.axis,voters=panels.test.voters)
    for t in results.values():assert np.isfinite(t).all()
    output=folder0/'paired.npz';atomic(output,lambda f:np.savez_compressed(f,**results))
    manifest=folder0/'paired.json';record(manifest,dict(protocol=certificate,models=evidence,forecast=sha(output),
        keys={key:digest(a)for key,a in results.items()}))
    log('exchanges',role,sha(manifest),output.stat().st_size)
    return sha(manifest)
def run():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['ind','joint'])
    p.add_argument('--ind',default='rkReachB');p.add_argument('--joint',default='rkReachD')
    p.add_argument('--relations',choices=['real','shuffled','neutral'],default='real')
    p.add_argument('--workers',type=int,default=2)
    cfg=p.parse_args()
    root,temp=folder(os.environ['UNIT']);root.mkdir(exist_ok=True,parents=True)
    threads=int(os.environ['THREADS'])
    torch.set_num_threads(1)
    d=registered()
    bank=archive(d,getattr(cfg,cfg.mode),threads)
    links=interactions(d,cfg.relations)
    workers=cfg.workers;assert workers in(1,2,4)and threads>=workers
    with threadpool_limits(limits=1,user_api='blas'),ThreadPoolExecutor(max_workers=workers)as pool:
        jobs={str(k):pool.submit(issue_role,k,cfg,bank,d,links,root,threads//workers)for k in range(4)}
        certificates={key:r.result()for key,r in jobs.items()}
    final=root/'ledger.json'
    record(final,dict(steps=certificates,parameters=vars(cfg),job=os.environ['PBS_JOBID'],release=os.environ['REL'],
      database=LATER,origin=ARCHIVE,registration=bank.references,predecessors=proof(),source=sha(Path(__file__)),
      algorithm=sha(Path(__file__).with_name('receptor_set22.py'))))
    log('sealed',sha(final))
if __name__=='__main__':run()
