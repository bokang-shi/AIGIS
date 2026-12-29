"""Year-ordered candidate contests with hard negative sampling.

Every example is a pair of nominees for a newly reported historical ligand.
Measurements classify preferences as active versus measured weak, observed
versus unstated, or overall active versus a hard rival. Ordering of a
comparison is randomized independently of its sign. Inference explicitly
antisymmetrizes the two possible presentations.

For sensitivity, the series setting removes training examples from ligand
frameworks shared with either submitted query clock. This controls model
training only. Historical retrieval remains the same in every comparison.
"""
from prospect_duel22 import *
from scipy.sparse import csr_matrix
from scipy.special import logit
from collections import defaultdict
LEAGUE={'single':('rkDuelA','0a73116cc58aa55d569e030fa0f4ada687919fdd3d7021b10537f8f404ac0739'),
 'collective':('rkDuelB','51511b76cd0401cec5c2ab9f74aafe9bb79db61411ec4a0b39ea69f1235f8bb6')}
MASK='ad894c2c8cec1ac903bbf0ea0b24ff92800f92de1f83425e1f99d8b4bd9dc067'
ROWS='a4be95252bebe6bbbc9808998537c9b45ca15fa9ce5f3e36f1a21390bb3ebbed'
HEADS=('signed','observed','active')
SIZE=16
UPPER=np.triu_indices(SIZE,1)
def series(d):
    p=Path(os.environ['XXII'])/'inputs/ranking/framework.npz'
    b=data(p,MASK,['keep','rows','source'])
    assert str(b['rows'])==d.pin['inputs']['rows']and str(b['source'])==d.pin['identity']
    m=np.unpackbits(b['keep'],bitorder='little',count=d.n).astype(bool)
    assert digest(m)==ROWS and m.sum()==426164
    return m
def settings(name):
    mode,*rest=name.split('_')
    assert mode in LEAGUE
    preset=dict(mode=mode,source=LEAGUE[mode][0],script=LEAGUE[mode][1],name=name,joint=(mode=='collective'),
          stop=END,exclude=False,biology=True,prior=True,seed=319422,width=23,
          iterations=170,rate=.10,depth=5,intensity=4,loss=.43,window=14.,fast=False)
    for key in rest:
        choice=dict(series=dict(exclude=True),held=dict(stop=END-1),blind=dict(biology=False,prior=False),
             wide=dict(width=37,iterations=210,rate=.095,intensity=6,depth=6,seed=3512),narrow=dict(intensity=2),
             recent=dict(window=3.,loss=.3),flat=dict(prior=False),pilot=dict(fast=True,iterations=5))
        preset.update(choice[key])
    return NS(**preset)
def material(cfg,d):
    home,temp=folder(cfg.source);p=home/'inputs.json'
    assert sha(p)==cfg.script
    spec=json.loads(p.read_bytes())
    assert spec['input']==AGG and spec['calendar']==d.pin and spec['policy']['name']==cfg.mode
    assert spec['program']==sha(Path(__file__).with_name('prospect_duel22.py'))
    assert spec['engine']==sha(Path(__file__).with_name('prospect_social22.py'))
    return NS(root=home,scratch=temp,spec=spec)
def molecule_pressure(d,year):
    h=d.year<year;t=d.t[h].astype('i8');i=d.i[h];a=d.y[h]>0
    size=(d.n,S);source=d.document[h];m=int(np.max(source))+1
    def matrix(key,columns,flags,n,binary=False):
        x=csr_matrix((np.ones(int(flags.sum()),'f'),(key[flags],columns[flags])),shape=(n,S))
        if binary:x.data.fill(1.)
        else:assert x.max()==1.
        return x
    yes=matrix(i,t,a,d.n)
    no=matrix(i,t,~a,d.n)
    doc=matrix(source,t,np.ones(len(t),bool),m,True)
    da=matrix(source,t,a,m,True)
    same=(yes.T@yes).toarray();oppose=(yes.T@no).toarray()
    paper=(doc.T@doc).toarray();chem=(da.T@da).toarray()
    weak=(no.T@no).toarray()
    same_recent=h&(d.year>=year-4)
    s=matrix(d.i,d.t,same_recent&(d.y>0),d.n)
    w=matrix(d.i,d.t,same_recent&(d.y<0),d.n)
    current=(s.T@w).toarray()
    return NS(positive=same,contest=oppose,papers=paper,both=chem,weak=weak,current=current)
def pressure(matrix,a,b):
    support=matrix.positive[a,b];weak=matrix.weak[a,b]
    yes=matrix.contest[a,b];no=matrix.contest[b,a]
    last=matrix.current[a,b];against=matrix.current[b,a]
    total=support+weak+yes+no
    papers=matrix.papers[a,b]
    active=matrix.both[a,b]
    studyA=matrix.papers[a,a];studyB=matrix.papers[b,b]
    coverA=matrix.positive[a,a];coverB=matrix.positive[b,b]
    shape=np.stack([np.log1p(v)for v in (support,weak,yes,no,last,against,total,papers,active,studyA,studyB)],1)
    rates=np.stack([(yes-no)/(total+3.),(yes-no)/(yes+no+5.),np.log((yes+1.5)/(no+1.5)),
        (last-against)/(last+against+4.),(active+.5)/(papers+2.),(support+.5)/(total+2.),
        (papers+.3)/(studyA+2.),(papers+.3)/(studyB+2.),(support+.5)/(coverA+2.),(support+.5)/(coverB+2.),
        np.log((studyA+2.)/(studyB+2.)),np.log((coverA+2.)/(coverB+2.))],1)
    return np.column_stack((shape,rates))
def features(x,t,rows,a,b,prior,bio,cfg):
    left=x[rows,a].astype('f');right=x[rows,b].astype('f')
    one=t[rows,a];two=t[rows,b]
    good=(one>=0)&(two>=0)&(one!=two)
    if not good.all():raise ValueError('invalid nominee')
    direct=np.array([0,1,2,3,4,5,6,8,9,10,12,14,16,17,18,20,23,25,29,35,37,38,41,42,45,47,49,52,58],int)
    start=64 if not cfg.joint else 112
    fields=np.r_[direct,start+np.array([0,2,6,8,12,16,24,25,28,31])]
    if cfg.joint:fields=np.r_[fields,64+np.array([1,3,4,5,7,9,12,16,22,30,34,42,44])]
    # The blind sensitivity removes both precomputed and direct relation
    # features. All annual analogue evidence and catalogue priors stay put.
    delta=left-right
    if not cfg.biology:delta[:,start+34:start+58]=0.
    values=[delta,left[:,fields],right[:,fields]]
    if cfg.prior:values.append(pressure(prior,one,two))
    if cfg.biology:
        r=np.stack([mat[one,two]for mat in bio.values()],axis=1)
        values.extend([r,r*delta[:,6:7],r*delta[:,35:36]])
    out=np.concatenate(values,axis=1).astype('f')
    assert np.isfinite(out).all()
    return out
def subset(z,d,f,keep,mode,cfg):
    ur=z['ids'];y=z['labels'];x=z['vectors'];width=ur.shape[1]
    assert y.shape==ur.shape and width==SIZE and np.all((y==0)|(ur>=0))
    include=keep[f.index]if cfg.exclude else np.ones(len(y),bool)
    valid=(ur>=0)&include[:,None]
    if mode=='signed':
        positive=valid&(y>0);negative=valid&(y<0)
    elif mode=='observed':
        positive=valid&(y!=0);negative=valid&(y==0)
    else:
        positive=valid&(y>0);negative=valid&(y<=0)
    # Keep early-ranked competitors, plus any explicitly measured rival.
    # Add the strongest alternative contradicting nearest-neighbour mass.
    confidence=x[:,:,6].astype('f')+.7*x[:,:,35].astype('f')+.11*x[:,:,8].astype('f')
    if cfg.joint:confidence+=.48*x[:,:,67].astype('f')
    strongest=np.where(negative,confidence,-1.).argmax(1)
    top=negative.cumsum(1)<=cfg.intensity
    negative&=top|(y<0)|(np.arange(width)[None,:]==strongest[:,None])
    rows,pi=np.nonzero(positive)
    rr,ni=np.nonzero(negative[rows]);pos,loc=pi[rr],rows[rr]
    degree=np.bincount(loc,minlength=len(y))
    rng=np.random.default_rng([cfg.seed,f.year,HEADS.index(mode)])
    flip=rng.random(len(loc))<.5
    a=np.where(flip,ni,pos);b=np.where(flip,pos,ni)
    w=(1./degree[loc]**cfg.loss)*np.exp((f.year-cfg.stop)/cfg.window)
    if mode=='active':w*=np.where(y[loc,ni]<0,1.80,1.)
    # Counteract chemical-series domination through fractional weighting.
    # No group identifier is passed to the classifier.
    group=d.group[f.index].astype('i8')
    invalid=~d.available[f.index];group[invalid]=-1-np.flatnonzero(invalid)
    _,ix,num=np.unique(group,return_inverse=True,return_counts=True)
    w/=num[ix.ravel()[loc]]**.24
    return loc,a,b,(~flip).astype('u1'),w.astype('f')
def annual(d,date,root,keep,cfg,bio,temp):
    archive=temp/(str(date)+'_contrast.npz');note=archive.with_suffix('.json')
    spec=dict(source=sha(Path(__file__)),policy=vars(cfg),annual=root.spec['cohorts'][str(date)]['packet'],mask=MASK)
    if note.is_file():
        rec=json.loads(note.read_bytes())
        assert rec['protocol']==spec and rec['file']==sha(archive)
        return rec
    z=packet(root.scratch,date,root.spec)
    f=frame(d,date)
    assert len(f.index)==len(z['ids'])
    if date==FUTURE:assert 'labels'not in z
    else:
        labels=answers(NS(info=f,date=date),d,z['ids'])
        np.testing.assert_array_equal(labels,z['labels'])
    prior=molecule_pressure(d,date)if cfg.prior else None
    n=len(f.index)
    data0={};trace={}
    if date<=cfg.stop:
        for mode in HEADS:
            r,a,b,y,w=subset(z,d,f,keep,mode,cfg)
            blocks=[]
            for start in range(0,len(r),48000):
                sl=slice(start,start+48000)
                block=features(z['vectors'],z['ids'],r[sl],a[sl],b[sl],prior,bio,cfg)
                blocks.append(block.astype('f2'))
            x=np.vstack(blocks)
            assert np.isfinite(x).all()and x.shape[0]==len(r)
            data0[mode+'_x']=x;data0[mode+'_y']=y;data0[mode+'_w']=w
            trace[mode]=dict(observations=int(len(y)),molecules=int(len(np.unique(r))),
                used=digest(np.unique(f.index[r])),positive=int(y.sum()),features=x.shape[1])
        atomic(archive,lambda f:np.savez(f,**data0))
        rec=dict(protocol=spec,trace=trace,file=sha(archive),calendar=f.control)
        record(note,rec)
        return rec
    raise RuntimeError('unlabelled examples cannot enter training')
def train(head,temp,home,cards,cfg):
    f=home/(head+'.pkl');p=home/(head+'.json')
    if p.is_file():
        m=json.loads(p.read_bytes())
        assert m['source']==sha(home/'training.json') and m['weight']==sha(f)
        with f.open('rb')as handle:return pickle.load(handle),sha(p)
    parts=[]
    for y,r in sorted(cards.items(),key=lambda x:int(x[0])):
        assert int(y)<=cfg.stop
        with np.load(temp/(str(y)+'_contrast.npz'),allow_pickle=False)as obj:
            trio=[obj[head+'_'+v]for v in ('x','y','w')]
        assert len(trio[1])==r['trace'][head]['observations']
        parts.append(trio)
    x,y,w=[np.concatenate(v)for v in zip(*parts)]
    del parts;gc.collect()
    w/=w.mean()
    m=HGB(max_iter=cfg.iterations,learning_rate=cfg.rate,max_leaf_nodes=cfg.width,
        l2_regularization=2.8,max_bins=100,min_samples_leaf=29 if head=='signed'else 55,
        early_stopping=False,random_state=cfg.seed,max_depth=cfg.depth)
    start=time.time();log('fit',head,len(y),x.shape[1])
    m.fit(x.astype('f8'),y,sample_weight=w)
    assert m.n_iter_==cfg.iterations
    atomic(f,lambda handle:pickle.dump(m,handle,protocol=5))
    result=dict(source=sha(home/'training.json'),weight=sha(f),head=head,n=len(y),positive=int(y.sum()),fields=x.shape[1],
            sklearn=sklearn.__version__,iterations=m.n_iter_,seconds=time.time()-start)
    record(p,result);log('trained',head,round(result['seconds'],1))
    return m,sha(p)
def application(year,d,root,cfg,bio,models,home):
    start=time.time()
    z=packet(root.scratch,year,root.spec)
    assert year>cfg.stop
    x=z['vectors'];t=z['ids']
    f=frame(d,year)
    prior=molecule_pressure(d,year)if cfg.prior else None
    first,second=UPPER
    rows,j=np.nonzero((t[:,first]>=0)&(t[:,second]>=0))
    if cfg.fast:rows=rows[:5000];j=j[:5000]
    result=np.zeros((len(t),len(first),len(HEADS)),'f2')
    step=30000
    for start0 in range(0,len(rows),step):
        sl=slice(start0,start0+step);r=rows[sl];idx=j[sl]
        a,b=first[idx],second[idx]
        # Both presentations use precisely the same current and historical
        # evidence. Enforce opposite contests for reversed target order.
        q=np.r_[r,r];one=np.r_[a,b];two=np.r_[b,a]
        predictors=features(x,t,q,one,two,prior,bio,cfg).astype('f8')
        for k,head in enumerate(HEADS):
            v,w=np.split(models[head].decision_function(predictors),2)
            result[r,idx,k]=.5*(v-w)
        if start0%(step*18)==0:log('predict',year,start0,len(rows),round(time.time()-start,2))
    assert np.isfinite(result).all()
    q=d.q if year==FUTURE else f.index
    arrays=dict(q=q,axis=d.axis,ids=np.where(t>=0,d.axis[t.clip(min=0)],-1).astype('i2'),duels=result)
    path=home/f'issue_{year}.npz'
    atomic(path,lambda h:np.savez_compressed(h,**arrays))
    return dict(fields={k:digest(v)for k,v in arrays.items()},rows=len(t),pairs=len(rows),
            year=year,bytes=path.stat().st_size,file=sha(path))
def run():
    p=argparse.ArgumentParser();p.add_argument('name');cfg=settings(p.parse_args().name)
    torch.set_num_threads(1)
    d=registered();screen=series(d)
    base=material(cfg,d);home,temp=folder(os.environ['UNIT'])
    for z in (home,temp):z.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        relations=graph(d,NS(transfer='real'))if cfg.biology else {}
        dates=list(range(START,cfg.stop+1))
        if cfg.fast:dates=[dates[-1]]
        cards={}
        with ThreadPoolExecutor(max_workers=6)as pool:
            tasks={pool.submit(annual,d,yr,base,screen,cfg,relations,temp):yr for yr in dates}
            for job in as_completed(tasks):
                year=tasks[job];cards[str(year)]=job.result()
                log('annual',year,[v['observations']for v in cards[str(year)]['trace'].values()])
    provenance=dict(source=sha(Path(__file__)),driver=base.spec['program'],graph=AGG,calendar=d.pin,
          staged=MASK,training_only=True,design=vars(cfg),records=cards,relations={k:digest(v)for k,v in relations.items()})
    record(home/'training.json',provenance)
    models={};tickets={};pred={}
    with threadpool_limits(limits=int(os.environ['THREADS']),user_api='openmp'):
        for head in HEADS:models[head],tickets[head]=train(head,temp,home,cards,cfg)
        for year in ([END,FUTURE]if cfg.stop<END else[FUTURE]):
            pred[str(year)]=application(year,d,base,cfg,relations,models,home)
    outputs=dict(procedure=sha(home/'training.json'),source=sha(Path(__file__)),models=tickets,forecasts=pred,
                  heads=list(HEADS),job=os.environ['PBS_JOBID'],release=os.environ['REL'])
    record(home/'estimates.json',outputs)
    log('export',cfg.name,sha(home/'estimates.json'),pred[str(FUTURE)]['bytes'])
if __name__=='__main__':run()
