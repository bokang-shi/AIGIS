"""Role-held AP optimization with weak-exposure costs and opposing histories.

The older archive records document, endpoint class and source. The strongest
available panel condition below requires those three fields, year and a single
historical identity to match, with opposite measured signs. It does not assert
a common assay identifier. A second condition accepts the same signed donor
across separate reports. No new query provides history.
"""
from corroborate_fit22 import *
from scipy.sparse import csr_matrix
def observations(d):
    assert (d.year<=2023).all()
    fields=dict(shared=(d.i,),study=(d.i,d.document),panel=(d.i,d.year,d.document,d.source,d.endpoint))
    result={};summary={}
    for mode,attributes in fields.items():
        _,index=np.unique(np.column_stack(attributes),axis=0,return_inverse=True)
        index=index.ravel()
        def sparse(active):
            m=csr_matrix((np.ones(int(active.sum()),'i4'),(index[active],d.t[active])),shape=(index.max()+1,S))
            m.data.fill(1)
            return m
        a=sparse(d.y>0);w=sparse(d.y<0)
        cross=(a.T@w).toarray()
        np.fill_diagonal(cross,0)
        result[mode]=cross.astype('i4')
        summary[mode]=dict(total=int(cross.sum()),directed=int((cross>0).sum()),maximum=int(cross.max()),digest=digest(cross))
    assert np.all(result['shared']>=result['study'])and np.all(result['study']>=result['panel'])
    return result,summary
def exposure_gradient(y,total,weight,gamma):
    """Partial derivatives for active AP and discounted weak exposure.

    Scale the weak penalty using only the training roles. Compare weak
    nominations to every other target, with an extra charge against moving
    a confirmed weak above a measured active. The risk term includes a
    discontinuity at three and a smooth tail to discourage displacement.
    """
    width=y.shape[1];n=y.size
    pos=transpositions(y)
    qa,ia,ja,xa,ya,_=pos
    scale=weight[qa]/np.maximum(total[qa],1)
    row,neg=np.nonzero(y<0)
    r,alternative=np.nonzero(y[row]>=0)
    q=row[r];weak=neg[r]
    source=q*width+alternative;target=q*width+weak
    relative=np.where(y[q,alternative]>0,1.,.20)
    nweak=(y<0).sum(1).clip(min=1)
    raw=weight[q]*relative/nweak[q]
    ranking=np.arange(width)
    price=(ranking<10)/np.log2(ranking+2.)+.52*(ranking<3)+.3*(ranking==0)
    begin=np.zeros(y.shape)
    pressure=weight_at_current_order(begin,y,pos)
    initial=np.abs(price[weak]-price[alternative])
    coef=((pressure+.01)*scale).sum()/np.sum(raw*(initial+.014))
    coef=float(np.clip(coef,.05,60.))
    scalar=coef*gamma*raw
    def loss(x,dataset):
        values=x.reshape(y.shape)
        a=weight_at_current_order(values,y,pos)
        ranks=np.argsort(np.argsort(-values,axis=1,kind='stable'),axis=1,kind='stable')
        change=np.abs(price[ranks[q,weak]]-price[ranks[q,alternative]])
        def gradient(a,b,importance):
            z=expit(x[b]-x[a]);g=z*importance;h=g*(1.-z)
            return (np.bincount(b,weights=g,minlength=n)-np.bincount(a,weights=g,minlength=n),
                np.bincount(a,weights=h,minlength=n)+np.bincount(b,weights=h,minlength=n))
        active,ac=gradient(xa,ya,(a+.012)*scale)
        low,lo=gradient(source,target,(change+.014)*scalar)
        return active+low,(ac+lo).clip(min=1.e-5)
    receipt=dict(n_active=len(qa),n_weak=len(q),computed=coef,charge=gamma,weights=digest(weight),
          labels=digest(y),query_total=digest(total),discount=digest(price))
    return loss,receipt
def risk(z,rows,design,tag,penalty,cache,threads):
    measured=(rows.truth!=0).any(1)
    labels=rows.truth[measured]
    total=rows.total[measured];size=rows.size[measured]
    weight=size.astype('f8')**-.35
    weight/=weight.mean()
    objective,notes=exposure_gradient(labels,total,weight,penalty)
    train=design.train[measured].reshape(-1,len(design.names))
    hyper=dict(num_threads=threads,num_leaves=18,max_bin=111,learning_rate=.056,force_col_wise=True,
         deterministic=True,seed=71250+z.role_id,max_delta_step=1.7,feature_fraction=.74,
         verbosity=-1,min_data_in_leaf=105,metric='None',lambda_l2=3.4)
    loader=gb.Dataset(train,label=(labels>0).ravel().astype('f'),feature_name=design.names)
    model=gb.train(dict(**hyper,objective=objective),loader,num_boost_round=163)
    path=cache/(tag+'.txt.gz')
    atomic(path,lambda f:f.write(gzip.compress(model.model_to_string().encode(),mtime=0)))
    z0=model.predict(design.test.reshape(-1,len(design.names)),raw_score=True,num_threads=threads)
    assert model.current_iteration()==163 and np.isfinite(z0).all()
    notes.update(model=sha(path),hyper=hyper,steps=163)
    return z0.reshape(design.test.shape[:2]).astype('f'),notes
def inputs(z,design,banks,rows):
    raw=design.names
    use=[i for i,k in enumerate(raw)if (k.startswith(('native_','annual_a0_','annual_b0_','history_','graph_common_',
             'graph_documented_','aggregate_','consensus_','previous_','related_','contrast_'))or
             (k.startswith('route_')and k.endswith(('_specific','_reported','_weak','_odds'))))]
    selected=[raw[j]for j in use]
    assert len(use)>100
    def create(valid,x):
        t=np.searchsorted(z.axis,z.ids[valid]);EQ(z.axis[t],z.ids[valid])
        return NS(t=t,x=x[:,:,use])
    return NS(train=create(rows.fit,design.train),test=create(rows.test,design.test),names=selected,banks=banks)
def paired_fields(context,d,q,left,right):
    a=d.t[q,left];b=d.t[q,right]
    assert not np.any(a==b)
    x=d.x[q,left];y=d.x[q,right]
    positions=[i for i,key in enumerate(context.names)if key.startswith(('native_','annual_a0_','annual_b0_','graph_common_'))
                  and key.endswith(('prob','report','weak','sign','weight','rank','position','pressure','threat'))]
    extra=[]
    for m in context.banks.values():
        u=m[a,b].astype('f');v=m[b,a].astype('f')
        extra.extend([np.log1p(u),np.log1p(v),np.log((u+1.)/(v+1.)),(u-v)/(u+v+2.)])
    return np.column_stack([x-y,x[:,positions],y[:,positions],*extra]).astype('f')
def signed_model(z,rows,d,cache,threads):
    ref=rows.truth
    i,a=np.nonzero(ref>0);r,b=np.nonzero(ref[i]<0)
    q=i[r];a=a[r]
    assert (ref[q,a]>0).all()and (ref[q,b]<0).all()
    rng=np.random.default_rng(1134+z.role_id)
    flip=rng.random(len(q))<.5
    left=np.where(flip,a,b);right=np.where(flip,b,a)
    table=paired_fields(d,d.train,q,left,right)
    total=np.bincount(q,minlength=len(ref))
    weight=(rows.size[q].astype('f')**-.28)/(total[q]**.72)
    settings=dict(objective='binary',num_threads=threads,num_leaves=9,max_bin=47,learning_rate=.057,
          force_col_wise=True,deterministic=True,seed=7395+z.role_id,feature_fraction=.70,lambda_l2=4.,
          min_data_in_leaf=44,verbosity=-1,metric='None')
    loader=gb.Dataset(table,label=flip.astype('f'),weight=weight/weight.mean())
    model=gb.train(settings,loader,num_boost_round=130)
    path=cache/'specific.txt.gz'
    atomic(path,lambda f:f.write(gzip.compress(model.model_to_string().encode(),mtime=0)))
    upper=np.triu_indices(COUNT,1);t=d.test.t
    c,e=t[:,upper[0]],t[:,upper[1]]
    covered=np.zeros_like(c,dtype='i1')
    for j,m in enumerate(d.banks.values()):
        both=m[c,e]+m[e,c]
        covered[both>0]=j+1
    scores=np.zeros(c.shape,'f2')
    active,slot=np.nonzero(covered)
    for first in range(0,len(active),30000):
        block=slice(first,first+30000);r=active[block];k=slot[block]
        source,dest=upper[0][k],upper[1][k]
        x=paired_fields(d,d.test,np.r_[r,r],np.r_[source,dest],np.r_[dest,source])
        forward,reverse=np.split(model.predict(x,raw_score=True,num_threads=threads),2)
        scores[r,k]=.5*(forward-reverse)
    assert model.current_iteration()==130 and np.isfinite(scores).all()
    counts={str(j):int((covered>=j).sum())for j in range(1,4)}
    notes=dict(model=sha(path),pairs=len(q),molecules=len(np.unique(q)),rows=digest(q),inputs=digest(table),
      hyper=settings,steps=130,columns=d.names,candidates=counts)
    return scores,covered,notes

def operate(k,mode,banks,reference,home,threads):
    z=verified('rkPanelA',mode,k);rows=truth(z)
    EQ(z.axis,reference.axis)
    design=build(z,rows,'full')
    path=home/(mode+str(k));path.mkdir(exist_ok=True)
    result=dict(q=z.q[rows.test],ids=z.ids[rows.test],role=z.role[rows.test])
    state=dict(k=k,mode=mode,features=z.pins,truth=rows.proof,held=digest(z.q[rows.test]),
               training=digest(z.q[rows.fit]),parameters=design.names,held_signs=0,models={})
    for tag,penalty in [('mild',.14),('medium',.5),('hard',1.25)]:
        result[tag],state['models'][tag]=risk(z,rows,design,tag,penalty,path,threads)
        log('risk',mode,k,tag,state['models'][tag]['computed'])
        gc.collect()
    x=inputs(z,design,banks,rows)
    value,eligibility,proof=signed_model(z,rows,x,path,threads)
    result.update(specific=value,coverage=eligibility)
    state['models']['specific']=proof
    state['results']={k:digest(v)for k,v in result.items()}
    record(path/'models.json',state)
    log('paired',mode,k,proof['candidates'])
    return result,sha(path/'models.json')
def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['ind','joint'])
    cfg=parser.parse_args()
    controls()
    d=registered();banks,counts=observations(d)
    log('observations',counts)
    home,_=folder(os.environ['UNIT']);home.mkdir(parents=True,exist_ok=True)
    threads=int(os.environ['THREADS'])//4;assert threads>=1
    with threadpool_limits(limits=1,user_api='blas'),ThreadPoolExecutor(max_workers=4)as pool:
        jobs=[pool.submit(operate,k,cfg.mode,banks,d,home,threads)for k in range(4)]
        entries=[j.result()for j in jobs]
    payload={k:np.concatenate([s[0][k]for s in entries],axis=0)for k in entries[0][0]}
    sort=np.argsort(payload['q'])
    payload={k:x[sort]for k,x in payload.items()}
    EQ(payload['q'],d.q);payload['axis']=d.axis
    path=home/'pressure.npz'
    atomic(path,lambda f:np.savez_compressed(f,**payload))
    manifest=home/'run.json'
    record(manifest,dict(coder=sha(Path(__file__)),fit=sha(Path(__file__).with_name('corroborate_fit22.py')),
       basis=stamp(),mode=cfg.mode,historical=d.pin,labels=LATER,archive=ARCHIVE,history=counts,
       version=gb.__version__,job=os.environ['PBS_JOBID'],release=os.environ['REL'],models=[v[1]for v in entries],
       results={k:digest(v)for k,v in payload.items()},values=sha(path),length=path.stat().st_size))
    log('pressure',sha(manifest),path.stat().st_size)
if __name__=='__main__':run()
