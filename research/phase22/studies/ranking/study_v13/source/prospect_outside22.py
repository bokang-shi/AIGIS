"""Chronological preference refits on first-study measured contacts.

Each historical example sees only earlier assay observations. Models of a
single queried target and antisymmetric models of a target pair are trained
on every measured contact or mixed measured pair, regardless of whether
the original sixteen-slot panel contains either target. The measurement
protocol is not an input. The first-study year and group weights affect
training only. No final signs are loaded by this program.
"""
from prospect_unseen22 import *
import lightgbm as gb
import gzip
from types import SimpleNamespace as NS
TASKS=('marginal','burden','opposed','balanced','potency')
def verify(source,d):
    table,scratch=folder(source);path=table/'universe.json';c=json.loads(path.read_bytes())
    assert c['graph']==AGG and c['calendar']==d.pin and c['source']==recipe()
    assert c['role']==INCUMBENT and c['addresses']==PACK
    return NS(name=source,frames=c['frames'],root=table,temp=scratch,proof=sha(path))
def snapshot(panel,d,mode,year,topic='measure'):
    name=f'{year}_{mode}_{topic}'
    card=panel.root/(name+'.json');assert sha(card)==panel.frames[name]
    c=json.loads(card.read_bytes());settings=c['settings']
    assert settings['clock']==year and settings['level']==topic and settings['mode']==mode
    assert settings['registration']==PINS['rkDuel'+('A'if mode=='ind'else'B')]
    assert settings['evidence']==recipe()
    f=frame(d,year);assert settings['group']==f.control
    z=data(panel.temp/(name+'.npz'),c['raw'],c['outputs'])
    for k,h in c['outputs'].items():assert digest(z[k])==h
    assert z['raw'].shape==(c['n'],155 if mode=='ind'else 215)
    assert z['extra'].shape==(c['n'],len(c['columns']))
    q=z['rows'];t=z['target']
    if year==FUTURE:
        req=contacts(d,NS(date=year),topic)
        EQ(req[0],q);EQ(req[1],t)
    else:
        EQ(f.index[q],d.i[f.observed]);EQ(d.t[f.observed],t)
    EQ(links((q,t)),z['ab'])
    return NS(**z,clock=year,style=mode,table=c['columns'],card=sha(card),f=f)
def design(z,policy):
    cols=np.arange(z.raw.shape[1]);start=112 if z.style=='joint'else 64
    extra=np.arange(len(z.table))
    if policy=='blind':
        cols=cols[(cols<start+34)|(cols>=start+58)]
        extra=extra[[not x.startswith('related_')for x in z.table]]
        assert len(cols)==z.raw.shape[1]-24
    if policy=='flat':
        extra=extra[[x.startswith(('nominated','priority','pressure_','has_evidence','related_'))for x in z.table]]
    if policy=='observer':
        # Omit joint proposal features plus all contextual pair and
        # neighbour-summary information. Keep native assay and support.
        cols=np.r_[np.arange(64),np.arange(start,start+34)]
        extra=np.empty(0,'i4')
    v=np.column_stack([z.raw[:,cols],z.extra[:,extra]]).astype('f')
    index=[0,1,2,3,4,5,6,8,10,15,23,25,30,35,37,38,40,42,44,47,49,52,59]
    if policy!='observer'and z.style=='joint':index+=[65,67,68,69,72,73,76,80,84,98,106,108]
    selected=index+[int(np.flatnonzero(cols==start+step)[0])for step in (0,2,6,8,12,16,24,26,29,31)]
    if policy!='observer':selected.extend(len(cols)+i for i,t in enumerate(extra)if z.table[t].endswith(('anchor','max','peak')))
    assert len(selected)==len(set(selected))
    z.unit=NS(value=v,columns=cols,extra=extra,index=selected,with_paper=policy not in ('flat','observer'),
              biology=policy not in ('blind','observer'))
def difference(z,ix,swap):
    signs=swap.astype('i4')
    i=z.ab[ix,signs];j=z.ab[ix,1-signs]
    sel=z.unit.index
    a=z.unit.value[i];b=z.unit.value[j];diff=a-b
    terms=[diff,a[:,sel],b[:,sel]]
    if z.unit.with_paper:terms.append(z.pair[ix,signs])
    if z.unit.biology:
        link=z.links[ix].astype('f')
        terms.extend([link,link*diff[:,6:7],link*diff[:,35:36]])
    result=np.column_stack(terms).astype('f')
    assert np.isfinite(result).all()
    return result
def training(z,d,keep,seed):
    assert z.clock<FUTURE
    q=z.rows
    allow=keep[z.f.index][q]
    idx=np.flatnonzero(allow)
    y=d.y[z.f.observed]
    known=d.observed[z.f.observed]
    dose=d.px[z.f.observed]
    assert np.all(np.isin(y,[-1,1]))and np.all(np.isfinite(dose))
    count=np.bincount(q)
    pop=np.bincount(q,weights=y>0)
    mixed=(pop>0)&(pop<count)
    gain=np.where(mixed[q],2.,.42)
    rate=1.+np.where(known,np.abs(dose)*.3,.05)
    # Macro weighting caps the contribution of a large kinase panel.
    mass=count[q].astype('f').clip(min=1.)
    single=NS(value=z.unit.value[idx],label=(y[idx]>0).astype('f'),
         weight=dict(marginal=mass[idx]**-.34,burden=(gain*rate/mass**.79)[idx]))
    opposite=np.flatnonzero((y[z.ab[:,0]]!=y[z.ab[:,1]])&allow[z.ab[:,0]])
    swap=np.random.default_rng(seed+z.clock).random(len(opposite))<.5
    a=z.ab[opposite,swap.astype('i4')];b=z.ab[opposite,1-swap.astype('i4')]
    assert np.all(y[a]!=y[b])and np.all(q[a]==q[b])and allow[b].all()
    freq=np.bincount(q[a])[q[a]].astype('f')
    challenging=~((z.positions[a]>=0)&(z.positions[b]>=0))
    shared=(d.endpoint[z.f.observed[a]]==d.endpoint[z.f.observed[b]])&(d.source[z.f.observed[a]]==d.source[z.f.observed[b]])
    confident=known[a]&known[b]&shared
    margin=np.where(confident,np.abs(dose[a]-dose[b]),.4)
    # Sign is authoritative when concentration values are unavailable
    # or a pair uses different quantitative assays.
    prior=np.where(challenging,1.9,1.)
    pair=NS(value=difference(z,opposite,swap),label=(y[a]>y[b]).astype('f'),
       weight=dict(opposed=freq**-.40,balanced=prior/freq**.88,potency=(1.+.65*margin)/freq**.65))
    summary=dict(single=len(idx),pairs=len(a),outside=int(challenging.sum()),coquantified=int(confident.sum()),
          predicted=digest(z.unit.columns),auxiliary=digest(z.unit.extra),primary=z.unit.index,
          records=digest(z.f.observed[idx]),source=z.card,sign=digest(y[idx]),pairs_input=digest(opposite),
          flip=digest(swap),single_present=digest(single.value),comparison=digest(pair.value))
    return NS(one=single,two=pair,status=summary)
def train_all(values,task,path,threads):
    fields=[m.one if task in ('marginal','burden')else m.two for m in values]
    x=np.concatenate([s.value for s in fields])
    y=np.concatenate([s.label for s in fields])
    weight=np.concatenate([s.weight[task]for s in fields])
    weight=(weight/weight.mean()).astype('f')
    variant=TASKS.index(task);point=variant<2
    options=dict(objective='binary',metric='None',num_threads=threads,num_leaves=[31,21,18,16,29][variant],
        min_data_in_leaf=[95,67,43,32,64][variant],max_bin=111,feature_fraction=.72,
        bagging_fraction=.89,bagging_freq=1,learning_rate=.059,seed=2812+variant*117,
        deterministic=True,force_col_wise=True,verbosity=-1,lambda_l2=3.2)
    turns=192 if point else 171
    assert set(np.unique(y))=={0.,1.}
    data0=gb.Dataset(x,label=y,weight=weight)
    booster=gb.train(options,data0,num_boost_round=turns)
    assert booster.current_iteration()==turns
    target=path/(task+'.txt.gz')
    atomic(target,lambda f:f.write(gzip.compress(booster.model_to_string().encode(),mtime=0)))
    parameters=dict(steps=turns,settings=options,weights=digest(weight),labels=digest(y),fields=digest(x),
        shape=list(x.shape),model=sha(target))
    record(path/(task+'.json'),parameters)
    log('model',task,x.shape)
    return booster,sha(path/(task+'.json'))
def project(z,models,threads):
    def apply(tag,x):
        return models[tag].predict(x,num_threads=threads,raw_score=True)
    point=np.column_stack([apply(k,z.unit.value)for k in TASKS[:2]]).astype('f')
    m=len(z.ab);pairs=np.empty((m,3),'f')
    for first in range(0,m,16384):
        i=np.arange(first,min(first+16384,m));n=len(i)
        x=difference(z,np.tile(i,2),np.repeat([False,True],n))
        for k,task in enumerate(TASKS[2:]):
            left,right=np.split(apply(task,x),2)
            pairs[i,k]=.5*(left-right)
    assert np.isfinite(point).all()and np.isfinite(pairs).all()
    return dict(rows=z.rows,target=z.target,positions=z.positions,point=point,votes=pairs,ab=z.ab)
def run():
    p=argparse.ArgumentParser()
    p.add_argument('source')
    p.add_argument('mode',choices=['ind','joint'])
    p.add_argument('policy',choices=['full','blind','flat','observer','exclude'])
    p.add_argument('--calendars',nargs='+',type=int,choices=[END,FUTURE],default=[END,FUTURE])
    p.add_argument('--all',action='store_true')
    cfg=p.parse_args();torch.set_num_threads(1)
    d=registered();u=verify(cfg.source,d)
    keep=series(d)if cfg.policy=='exclude'else np.ones(d.n,bool)
    folder0,_=folder(os.environ['UNIT']);folder0.mkdir(exist_ok=True,parents=True)
    threads=int(os.environ['THREADS'])
    certificates={};years=[];snapshots={}
    controls=dict(learner=sha(Path(__file__)),panel=u.proof,origin=recipe(),cmd=vars(cfg),eligible=digest(keep),
                  job=os.environ['PBS_JOBID'],release=os.environ['REL'],version=gb.__version__)
    record(folder0/'study.json',controls)
    with threadpool_limits(limits=1,user_api='blas'):
        for year in range(START,max(cfg.calendars)+1):
            z=snapshot(u,d,cfg.mode,year)
            design(z,cfg.policy)
            if year in cfg.calendars:
                key=str(year);out=folder0/key;out.mkdir(exist_ok=True)
                assert len(years)==year-START and max(map(int,snapshots))<year
                spec=out/'train.json'
                record(spec,dict(study=sha(folder0/'study.json'),versions=snapshots,
                        stop=year-1,tasknames=list(TASKS),held_signs=0))
                with ThreadPoolExecutor(max_workers=5)as pool:
                    jobs={t:pool.submit(train_all,years,t,out,max(1,threads//5))for t in TASKS}
                    trained={k:v.result()for k,v in jobs.items()}
                models={k:v[0]for k,v in trained.items()}
                tasks=['measure']
                if cfg.all and year==FUTURE:tasks.append(cfg.mode)
                for topic in tasks:
                    if topic=='measure':bank=z
                    else:
                        bank=snapshot(u,d,cfg.mode,year,topic)
                        design(bank,cfg.policy)
                    new=project(bank,models,threads)
                    path=out/(topic+'.npz')
                    atomic(path,lambda f:np.savez_compressed(f,**new))
                    card=out/(topic+'.json')
                    record(card,dict(year=year,study=sha(spec),exposure=bank.card,
                         trained={k:v[1]for k,v in trained.items()},size=path.stat().st_size,output=sha(path),
                         fields={k:digest(x)for k,x in new.items()},model_inputs=('target history','query representation')))
                    certificates[key+'_'+topic]=sha(card)
                    log('issued',year,topic,sha(card),path.stat().st_size)
                del bank,new,jobs,trained,models
            if year<max(cfg.calendars):
                block=training(z,d,keep,42715)
                years.append(block);snapshots[str(year)]=block.status
                log('records',year,block.status['single'],block.status['pairs'],block.status['outside'])
            del z
            gc.collect()
    end=folder0/'release.json'
    record(end,dict(jobs=certificates,study=sha(folder0/'study.json'),source=u.proof))
    log('release',sha(end),len(certificates))
if __name__=='__main__':run()
