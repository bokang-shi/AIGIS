"""Fit measured-contact likelihood and paired preference from exact receptor scans.

Point estimates compare every supplied target with its own previous active
and weak donors. Antisymmetric preferences also include opposing histories
on a common prior ligand. The final contact addresses are queried only after
all historical training, in a separate call from unlabelled ranking panels.
"""
from receptor_scan22 import *
import lightgbm as gb
import gzip
PIN='24c1b581088f6198daeb122af8230216c6c827a8a8bbb2eac8af4f246d5e6d9b'
TASKS=('broad','mixed','paired','coverage','specific')
def universe(d):
    home,temp=folder('rkExactA')
    s=home/'sealed.json';assert sha(s)==PIN
    c=json.loads(s.read_bytes())
    assert c['inputs']==d.pin and c['study']==sources()
    return NS(home=home,temp=temp,atoms=c['fields'])
def snapshot(bank,d,year,topic):
    key=f'{year}_{topic}';p=bank.home/(key+'.json')
    assert sha(p)==bank.atoms[key]
    note=json.loads(p.read_bytes());s=note['proof']
    f=frame(d,year)
    assert s['calendar']['receiver']==f.control and s['code']==sources()and s['eligible']==d.pin
    raw=data(bank.temp/(key+'.npz'),note['data'],note['fields'])
    for a,h in note['fields'].items():assert digest(raw[a])==h
    if year<FUTURE:
        EQ(f.index[raw['rows']],d.i[f.observed])
        EQ(raw['target'],d.t[f.observed])
    else:assert s['query']['source']==(REGISTRATION if topic=='ranking'else PACK)
    return NS(q=raw['rows'],t=raw['target'],x=raw['feature'].astype('f'),source=sha(p),f=f,date=year,kind=topic)
def basis(x,prior,setting):
    active,weak=x[:,0],x[:,1]
    indices=np.arange(46)
    if setting=='contacts':indices=np.arange(25)
    x0=active[:,indices];x1=weak[:,indices]
    selected=[x0,x1,x0-x1,np.maximum(x0,x1)]
    if setting!='contacts':selected.append(prior)
    u=np.column_stack(selected).astype('f')
    assert np.isfinite(u).all()
    return u
def pair_terms(x,t,ix,swap,history,biology,recipe):
    i=ix[np.arange(len(ix)),swap.astype('i4')]
    j=ix[np.arange(len(ix)),1-swap.astype('i4')]
    a=x[i];b=x[j]
    selected=np.array([0,1,2,3,4,10,11,12,13,14,20,21,22,23,24])
    step=25 if recipe=='contacts'else 46
    if step==46:selected=np.r_[selected,[25,27,30,31,32,33,34,37,38,43,44]]
    view=np.r_[selected,selected+step]
    fields=[a-b,a[:,view],b[:,view]]
    if recipe not in ('contacts','chemistry'):
        fields.append(pressure(history,t[i],t[j]))
    if recipe=='full' or recipe=='restricted':
        fields.extend([m[t[i],t[j],None]for m in biology.values()])
    return np.column_stack(fields).astype('f')
def materials(z,d,mask,relation,policy):
    assert z.date<FUTURE and z.kind=='measure'
    prior=census(d,z.f)
    graph=molecule_pressure(d,z.date)
    y=d.y[z.f.observed]
    q=z.q;t=z.t;eligible=mask[z.f.index[q]]
    good=np.flatnonzero(eligible)
    active=np.bincount(q,weights=y>0);weak=np.bincount(q,weights=y<0)
    size=(active+weak)[q];multiple=(active[q]*weak[q])>0
    x=basis(z.x,prior.prior[t],policy)
    one=NS(data=x[good],response=(y[good]>0).astype('f'),
        weight=dict(broad=(1./size**.45)[good],mixed=(np.where(multiple,2.4,.34)/size**.84)[good]))
    ab=links((q,t));i,j=ab.T
    use=(y[i]!=y[j])&eligible[i]&eligible[j]
    rows=ab[use];a,b=rows.T
    flip=np.random.default_rng(712254+z.date).random(len(rows))<.5
    n=np.bincount(q[a])[q[a]]
    xpair=pair_terms(x,t,rows,flip,graph,relation,policy)
    ta,tb=t[a],t[b]
    shared=graph.contest[ta,tb]+graph.contest[tb,ta]
    rare=np.maximum(z.x[a,:,20].max(1),z.x[b,:,20].max(1))<.47
    label=np.where(flip,y[b]>0,y[a]>0).astype('f')
    two=NS(data=xpair,response=label,
        weight=dict(paired=n**-.37,coverage=(1.+rare*2.)/n**.92,specific=(1.+np.log1p(shared))/n**.72))
    return NS(one=one,two=two,state=dict(card=z.source,cohort=z.f.control,selected=digest(good),
          above=digest(one.response),paired=digest(two.response),opposites=digest(rows),orientation=digest(flip),
          n=len(good),size=len(rows),features=digest(one.data),matching=digest(two.data)))
def train(sequence,task,threads,folder0):
    point=task in TASKS[:2]
    fields=[x.one if point else x.two for x in sequence]
    x=np.vstack([a.data for a in fields])
    y=np.concatenate([a.response for a in fields])
    w=np.concatenate([a.weight[task]for a in fields]).astype('f')
    w/=w.mean()
    j=TASKS.index(task)
    cfg=dict(objective='binary',metric='None',num_threads=threads,learning_rate=.067,
             num_leaves=[29,21,17,13,24][j],max_bin=127,feature_fraction=.78,
             bagging_fraction=.88,bagging_freq=1,min_data_in_leaf=72 if point else 44,
             deterministic=True,force_col_wise=True,verbosity=-1,lambda_l2=3.,seed=8467+j*37)
    dataset=gb.Dataset(x,label=y,weight=w)
    boost=gb.train(cfg,dataset,num_boost_round=183)
    assert boost.current_iteration()==183
    model=folder0/(task+'.txt.gz')
    atomic(model,lambda f:f.write(gzip.compress(boost.model_to_string().encode(),mtime=0)))
    note=folder0/(task+'.json')
    record(note,dict(model=sha(model),settings=cfg,features=digest(x),shape=list(x.shape),n=len(y),
         positive=int(y.sum()),truth=digest(y),weight=digest(w),iterations=183))
    log('trained',task,x.shape)
    return boost,sha(note)
def issue(z,d,models,threads,biology,policy,folder0,scope):
    def predict(key,x):
        return models[key][0].predict(x,raw_score=True,num_threads=threads).astype('f')
    context=census(d,z.f);summary=molecule_pressure(d,z.date)
    x=basis(z.x,context.prior[z.t],policy)
    values=np.column_stack([predict(k,x)for k in TASKS[:2]])
    q,t=z.q,z.t
    if scope=='ranking':
        assert z.kind=='ranking'
        raw=dict(rows=q,target=t,point=values)
    else:
        if scope in ('ind','joint'):
            assert z.kind=='ranking'
            q,t=contacts(d,NS(date=FUTURE),scope)
            idx=np.searchsorted(z.q.astype('i8')*S+z.t,q.astype('i8')*S+t)
            EQ(z.q[idx],q);EQ(z.t[idx],t)
            x=x[idx];values=values[idx]
        else:assert z.kind==scope=='measure'
        ab=links((q,t))
        digits=np.empty((len(ab),3),'f')
        for begin in range(0,len(ab),18000):
            block=ab[begin:begin+18000]
            side=np.repeat([False,True],len(block))
            features=pair_terms(x,t,np.tile(block,(2,1)),side,summary,biology,policy)
            for j,key in enumerate(TASKS[2:]):
                u,v=np.split(predict(key,features),2)
                digits[begin:begin+len(block),j]=.5*(u-v)
        raw=dict(rows=q,target=t,point=values,ab=ab,votes=digits)
    assert all(np.isfinite(v).all()for v in raw.values())
    p=folder0/(scope+'.npz')
    atomic(p,lambda f:np.savez_compressed(f,**raw))
    card=folder0/(scope+'.json')
    record(card,dict(clock=z.date,scope=scope,history=z.source,contacts=len(q),features=digest(x),models={k:v[1]for k,v in models.items()},
          output=sha(p),size=p.stat().st_size,design=sha(folder0/'study.json'),fields={k:digest(v)for k,v in raw.items()}))
    log('scores',z.date,scope,sha(card),p.stat().st_size)
    return sha(card)
def go():
    parser=argparse.ArgumentParser()
    parser.add_argument('policy',choices=['full','contacts','chemistry','restricted','history'])
    parser.add_argument('--orders',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    d=registered();bank=universe(d)
    mask=series(d)if args.policy=='restricted'else np.ones(d.n,bool)
    home,_=folder(os.environ['UNIT']);home.mkdir(exist_ok=True,parents=True)
    stamps={};training=[];frames={};threads=int(os.environ['THREADS'])
    recipe=dict(program=sha(Path(__file__)),evidence=sources(),source=PIN,roster=d.pin,
       heading=list(TASKS),version=gb.__version__,mask=digest(mask),parameters=vars(args),
       job=os.environ['PBS_JOBID'],release=os.environ['REL'])
    with threadpool_limits(limits=1,user_api='blas'):
        biology=graph(d,NS(transfer='real'))
        for year in range(START,FUTURE+1):
            z=snapshot(bank,d,year,'measure')
            if year>=END:
                folder0=home/str(year);folder0.mkdir(exist_ok=True)
                assert sorted(map(int,frames))==list(range(START,year))
                record(folder0/'study.json',dict(settings=recipe,past=frames,cut=year-1,estimate=year,query_signs=0))
                with ThreadPoolExecutor(max_workers=5)as pool:
                    refs={k:pool.submit(train,training,k,max(1,threads//5),folder0)for k in TASKS}
                    models={k:v.result()for k,v in refs.items()}
                stamp=issue(z,d,models,threads,biology,args.policy,folder0,'measure')
                stamps[str(year)+'_measure']=stamp
                if args.orders and year==FUTURE:
                    t=snapshot(bank,d,year,'ranking')
                    for key in ['ranking','ind','joint']:
                        stamps[str(year)+'_'+key]=issue(t,d,models,threads,biology,args.policy,folder0,key)
            if year<FUTURE:
                block=materials(z,d,mask,biology,args.policy)
                frames[str(year)]=block.state;training.append(block)
                log('period',year,block.state['n'],block.state['size'])
    p=home/'forecast.json'
    record(p,dict(studies=stamps,inputs=recipe))
    log('complete',sha(p))
if __name__=='__main__':go()
