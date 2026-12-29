"""Fit and apply absolute observation and active-event retrieval models.

Every labelled event predates the issue clock. Unreported targets are
sampled within the same receiver, with known non-zero probabilities.
Unreported is a negative for retrieval, never a measured weak response.
Oversampling of positive events in fitting has an explicit correction
on the log-odds scale. The correction does not imply clinical calibration.
"""
from receptor_cohort22 import *
import lightgbm as gb
import gzip,time,gc
COHORT='6cb528b7941adb46fa157e92d9b5e3eab8a1cf0834478b26028e16ecf994cd15'
OFFSET=80.
def study(d,year):
    root,temp=folder('rkCohortU')
    p=root/'cohort.json';assert sha(p)==COHORT
    b=json.loads(p.read_bytes());protocol=root/'sampling.json'
    assert sha(protocol)==b['procedure']
    settings=json.loads(protocol.read_bytes());assert settings['algorithm']==specification()
    assert settings['donor']==d.pin and settings['source']==PIN
    assert settings['strata']==[list(x)for x in CUTS]and settings['seed']==SEED
    blocks=[];valid={}
    for prior in range(START,year):
        h=root/(str(prior)+'.json');assert sha(h)==b['receipts'][str(prior)]
        m=json.loads(h.read_bytes())
        assert m['year']==prior and m['frame']==frame(d,prior).control
        assert m['protocol']==sha(protocol)
        assert m['earlier']['receiver']==m['frame']
        valid[str(prior)]=sha(h)
        blocks.append((temp/(str(prior)+'.npz'),m))
    n=sum(m['sample']for p,m in blocks)
    width=blocks[0][1]['shape'][1]
    x=np.empty((n,width),'f')
    weights=np.empty(n,'f');y=np.empty(n,'i1');s=np.empty(n,'i1')
    first=0
    for p,m in blocks:
        z=data(p,m['packet'],m['fields'])
        for k,v in z.items():assert digest(v)==m['fields'][k]
        w=z['weight'];u=z['sign'];i=z['receiver'];t=z['target']
        f=frame(d,m['year'])
        EQ(f.index[i[u!=0]],d.i[f.observed]);EQ(t[u!=0],d.t[f.observed])
        EQ(u[u!=0],d.y[f.observed]);assert np.all(np.diff(i.astype('i8')*S+t)>0)
        np.testing.assert_allclose(np.bincount(i,weights=w),S,rtol=0.,atol=.0001)
        sl=slice(first,first+len(w));x[sl]=z['x'];weights[sl]=w;y[sl]=u;s[sl]=z['position']
        first+=len(w)
    assert first==len(x)and np.isfinite(x).all()and np.all(weights>=1.)
    return NS(x=x,y=y,w=weights,position=s,cards=valid)
def train_case(z,name,home,threads,protocol):
    start=time.monotonic()
    choice={'reported':z.y!=0,'active':z.y>0,'weak':z.y<0}[name]
    weight=(z.w*np.where(choice,1.,1./OFFSET)).astype('f')
    weight/=weight.mean()
    cfg=dict(objective='binary',metric='None',num_threads=threads,learning_rate=.078,num_leaves=38,
      max_bin=95,feature_fraction=.71,max_delta_step=1.8,deterministic=True,force_col_wise=True,
      min_data_in_leaf=112,verbosity=-1,lambda_l2=5.,bagging_fraction=.77,bagging_freq=2,seed=825353)
    steps=199
    output=home/(name+'.txt.gz')
    doc=home/(name+'.json')
    if doc.exists():
        h=json.loads(doc.read_bytes());assert h['experiment']==protocol and h['model']==sha(output)
        m=gb.Booster(model_str=gzip.decompress(output.read_bytes()).decode())
    else:
        dataset=gb.Dataset(z.x,label=choice.astype('f'),weight=weight)
        log('fit',name,z.x.shape,int(choice.sum()),float(choice.sum()/z.w.sum(dtype='f8')))
        m=gb.train(cfg,dataset,num_boost_round=steps)
        atomic(output,lambda f:f.write(gzip.compress(m.model_to_string().encode(),mtime=0)))
        record(doc,dict(experiment=protocol,config=cfg,iterations=steps,positive=int(choice.sum()),negative=int((~choice).sum()),
           complete_mass=float(z.w.sum(dtype='f8')),labels=digest(choice),weights=digest(weight),model=sha(output)))
        del dataset
    assert m.current_iteration()==steps
    log('trained',name,sha(doc),round(time.monotonic()-start,1))
    return m,sha(doc)
def expose(d,year,names,models,home,temp,batch,threads,spec):
    f=frame(d,year);n=len(f.index)
    engine=prepare(d,temp,threads)
    h=historical(d,f)
    refs,pins=frames(d);r=source(d,refs[year],year)
    compressed=summary(r.measurements)
    xx=np.arange(S,dtype='i4')
    result=np.empty((n,S,len(names)),'f')
    start=time.monotonic();transcript={}
    for left in range(0,n,batch):
        n0=min(batch,n-left)
        sl=slice(left,left+n0)
        t=np.tile(xx,n0)
        idx=np.repeat(f.index[sl],S).astype('i4')
        raw=bridge(engine,h,NS(t=t,idx=idx))
        matrix=np.full((n0,S),32,'i1')
        matrix[np.arange(n0)[:,None],r.ids[sl]]=np.arange(32,dtype='i1')
        rank=matrix.ravel()
        samples=np.repeat(compressed[sl],S,axis=0)
        x=design(raw,r.prior[t],rank,samples).astype('f')
        del raw,samples
        for j,name in enumerate(names):
            estimate=models[name].predict(x,raw_score=True,num_threads=threads)
            result[sl,:,j]=estimate.reshape(n0,S)-np.log(OFFSET)
        if left==0 or left%(batch*8)==0:
            transcript[str(left)]=dict(n=n0,rows=digest(x),values=digest(result[sl]))
            log('projected',year,left,n,round(time.monotonic()-start,1))
        del x
    assert np.isfinite(result).all()
    body=dict(index=f.index,axis=d.axis,scores=result)
    out=temp/'catalogue.npz';atomic(out,lambda f:np.savez(f,**body))
    header=home/'projected.json'
    record(header,dict(fit=spec,settings=h.proof,engine=engine.proof,sample=transcript,
       rows=n,receptors=S,clock=year,screen=refs[year].receipt,labels=0,fields=names,arrays={k:digest(a)for k,a in body.items()},
       storage=sha(out),size=out.stat().st_size,elapsed=time.monotonic()-start))
    log('complete',year,sha(header))
def run():
    p=argparse.ArgumentParser()
    p.add_argument('year',type=int,choices=[END,FUTURE])
    p.add_argument('--models',nargs='+',default=['reported','active','weak'])
    p.add_argument('--batch',type=int,default=152)
    c=p.parse_args()
    torch.set_num_threads(1)
    root,temp=folder(os.environ['UNIT'])
    for path in (root,temp):path.mkdir(exist_ok=True,parents=True)
    d=registered();threads=int(os.environ['THREADS'])
    z=study(d,c.year)
    doc=root/'inputs.json'
    record(doc,dict(training=z.cards,year=c.year,cohort=COHORT,basis=specification(),
        source=sha(Path(__file__)),evidence=digest(z.x),impact=OFFSET,frame=frame(d,c.year).control,
        configuration=vars(c),supervision=0,parameters=list(z.x.shape),job=os.environ['PBS_JOBID'],release=os.environ['REL']))
    protocol=sha(doc)
    models={};evidence={}
    with threadpool_limits(limits=1,user_api='blas'):
        for name in c.models:
            model,certificate=train_case(z,name,root,threads,protocol)
            models[name]=model;evidence[name]=certificate
        del z;gc.collect()
        sealed=root/'trained.json';record(sealed,dict(plan=protocol,trained=evidence))
        log('fit-finished',sha(sealed))
        expose(d,c.year,c.models,models,root,temp,c.batch,threads,sha(sealed))
if __name__=='__main__':run()
