"""Post-seal ranking comparisons for the exhaustive target searches."""
from receptor_rank22 import *
from contest_late22 import LATER
from contest_metrics_late22 import paired
from prospect_duel22 import packet as legacy_panel,predict as legacy_score,mix as policies
from probe_calendar22 import native
REISSUED='0f464aec13052f278c4b82b67582b22bf89ef44e7a2a2b27c5fb332a5292b90c'
def issued(d,name,year):
    base,_=folder(name)
    ledger=base/'issue.json';stamp=sha(ledger)
    card=json.loads(ledger.read_bytes())
    assert card['projection_signs']==0 and card['cutoff']<year
    train=base/'setup.json';assert sha(train)==card['metadata']
    config=json.loads(train.read_bytes())
    assert config['supervision']==card['cutoff'] and config['source']==sha(Path(__file__).with_name('receptor_rank22.py'))
    assert config['inputs']==code()and config['catalogue']==d.pin
    assert max(map(int,config['periods']))<year
    for task,m in card['learning'].items():
        p=base/(task+'.json');assert sha(p)==m
        assert sha(base/(task+'.txt.gz'))==json.loads(p.read_bytes())['model']
    record=card['scores'][str(year)]
    z=data(base/(str(year)+'.npz'),record['scores'],record['fields'])
    for k,h in record['fields'].items():assert digest(z[k])==h
    EQ(z['axis'],d.axis);EQ(z['index'],frame(d,year).index)
    assert z['ids'].shape==(len(z['index']),WIDTH)
    assert np.all(np.diff(np.sort(z['ids'],axis=1),axis=1)>0)
    return NS(**z,arm=config['settings']['approach'],key=name,proof=stamp,
       reference=dict(manifest=stamp,plan=card['metadata'],scores=record['scores'],
          runs=config['calendar'],method=config['settings'],headers=card['learning'],job=config['job'],release=config['release']))
def historical(d,year,joint,cutoff,threads):
    if year==END or cutoff==2022:label='D'if joint else'C'
    else:label='B'if joint else'A'
    ensemble=retrieve('rkDuel'+label,'base')
    assert ensemble.settings['policy']['stop']==cutoff
    p=legacy_panel(ensemble.storage,year,ensemble.settings)
    x={}
    with threadpool_limits(limits=threads,user_api='openmp'):
        for key,m in ensemble.boosters.items():
            score=legacy_score(m,p,key)
            assert digest(score)==ensemble.proof['outputs'][str(year)][key]
            x[key]=score
    values=policies(x,p['ids'])
    v=values['duel']
    idx=np.argsort(-v,axis=1,kind='stable')
    return take(p['ids'],idx),PINS['rkDuel'+label]
def evaluate_bank(d,year):
    f=frame(d,year);n=len(f.index)
    labels=np.zeros((n,S),'i1')
    if year==END:
        x=f.observed
        q=np.searchsorted(f.index,d.i[x])
        labels[q,d.t[x]]=d.y[x]
        first=d.document[x][np.r_[0,np.flatnonzero(np.diff(q))+1]]
        known=d.available[f.index]
        group=d.group[f.index].astype('i8')
        group[~known]=-1-np.flatnonzero(~known)
        familiar=np.unique(d.group[f.donors][d.available[f.donors]])
        relation=known&~np.isin(group,familiar)
        clusters=dict(document=first,structure=group)
        strata=dict(scaffold_new=relation,scaffold_old=known&~relation)
    else:
        a=data(Path(os.environ['BEN'])/'inputs/bank_later.npz',LATER,['q','pos','neg','groups','fold','sim','ok'])
        EQ(np.flatnonzero(a['ok']),d.axis);EQ(a['q'][d.q],d.q)
        allrows=np.zeros((len(a['q']),2637),'i1')
        allrows.flat[a['pos']]=1;allrows.flat[a['neg']]=-1
        labels=allrows[d.q][:,d.axis]
        assert np.count_nonzero(labels)==np.count_nonzero(allrows[d.q])
        group=a['groups'][d.q];coverage=a['sim'][d.q]
        clusters=dict(chemistry=group,library=a['fold'][d.q])
        strata=dict(distant=coverage<.4,low=coverage<.5,near=coverage>=.6,outside=~np.isin(group,[2,7,27,78]))
    active=(labels>0).sum(1);weak=(labels<0).sum(1)
    eligible=active>0;mixed=eligible&(weak>0)
    assert eligible.sum()==(25379 if year==END else 14631)
    assert mixed.sum()==(2664 if year==END else 6119)
    strata.update(many=active>1,mixed=mixed)
    return NS(labels=labels,active=active,weak=weak,n=n,eligible=eligible,mixed=mixed,
              clusters=clusters,strata=strata)
def score(bank,target):
    assert target.ndim==2 and len(target)==bank.n and target.shape[1]>=10
    assert target.min()>=-1 and target.max()<S
    ids=target[:,:10]
    given=np.where(ids>=0,take(bank.labels,ids.clip(min=0)),0)
    active=given>0;weak=given<0
    h=active.cumsum(1);w=weak.cumsum(1)
    m=bank.active.clip(min=1)
    preference=((active*(bank.weak[:,None]-w)).sum(1)+.5*(bank.active-h[:,-1])*(bank.weak-w[:,-1]))
    return dict(map10=(active*h/np.arange(1,11)).sum(1)/m,
      choice=preference/(bank.active*bank.weak).clip(min=1),recall10=h[:,-1]/m,hit1=active[:,0].astype('f'),
      hit10=(h[:,-1]>0).astype('f'),a1=h[:,0],w1=w[:,0],a3=h[:,2],w3=w[:,2],a10=h[:,9],w10=w[:,9])
def applies(bank,k):
    if k=='choice':return bank.mixed
    if k[0]in ('a','w'):return np.ones(bank.n,bool)
    return bank.eligible
def values(bank,p):
    result={k:float(x[applies(bank,k)].mean())if k[0]not in('a','w')else int(x.sum())for k,x in p.items()}
    return dict(n=bank.n,positive=int(bank.eligible.sum()),mixed=int(bank.mixed.sum()),**result)
def difference(bank,p,q,detailed=True):
    table={}
    first=next(iter(bank.clusters))
    strata=dict(all=np.ones(bank.n,bool))
    if detailed:strata.update(bank.strata)
    for name,scope in strata.items():
        table[name]={}
        for metric in (list(p)if name=='all'else ['map10','recall10','choice','a10','w10']):
            keep=applies(bank,metric)&scope
            if not keep.any():continue
            table[name][metric]={label:paired(p[metric][keep],q[metric][keep],group[keep])
                 for label,group in bank.clusters.items()if name=='all'or label==first}
    return table
def nominate(bank,candidates):
    wins=(take(bank.labels,candidates.clip(min=0))>0)&(candidates>=0)
    hits=wins.sum(1);mass=hits.clip(max=10)/bank.active.clip(min=1)
    return dict(width=candidates.shape[1],found=int(hits.sum()),total=int(bank.active.sum()),
           any=int((hits>0).sum()),missed=int((bank.active>hits).sum()),upper=float(mass[bank.eligible].mean()))
def proposals(z):
    results=dict(active=z.active,rank=z.rank,affinity=z.prior,
                 blend=.55*z.rank+.45*z.active)
    if hasattr(z,'weak'):results.update(protected=.57*z.rank+.43*z.active-1.7*expit(z.weak))
    return {k:take(z.ids,np.argsort(-v,axis=1,kind='stable'))for k,v in results.items()}

def deployed(d):
    p=Path(os.environ['XXII'])/'inputs/ranking/orders_v12.npz'
    z=data(p,REISSUED,['q','axis','target','fold'])
    EQ(z['q'],d.q);EQ(z['axis'],d.axis)
    x=z['target'];assert x.shape[:3]==(len(d.q),2,10)
    result=np.searchsorted(d.axis,x)
    EQ(d.axis[result],x)
    assert(np.diff(np.sort(result,axis=2),axis=2)>0).all()
    return dict(ind=result[:,0],joint=result[:,1])
def reform(reference,z,v,mode):
    # Preserve the order of the receiver's prefix. New nominees can
    # replace only its final entries, under a fixed admission threshold.
    pos=np.argsort(-v,axis=1,kind='stable')
    ids=take(z.ids,pos)
    active=take(z.active,pos)
    if mode=='duel':
        # Local ordering swaps adjacent positions only if both have
        # independent supporting directional evidence from the new model.
        ranked=reference.copy()
        bins=np.full((len(z.ids),S),-1,'i2')
        rows=np.arange(len(z.ids))[:,None]
        bins[rows,z.ids]=np.arange(z.ids.shape[1])
        given=take(bins,ranked)
        support=given>=0
        points=take(v,given.clip(min=0))
        for a in (1,2,1):
            for j in range(a,9,2):
                swap=support[:,j]&support[:,j+1]&(points[:,j+1]>points[:,j]+1.)
                for item in (ranked,support,points):
                    item[swap,j],item[swap,j+1]=item[swap,j+1],item[swap,j]
        return ranked
    width,lo={'one':(1,-1.4),'two':(2,-2.3),'broad':(2,-3.6)}[mode]
    conflict=(ids[:,:,None]==reference[:,None,:]).any(2)
    enter=(~conflict)&(active>lo)&(np.arange(ids.shape[1])[None,:]<8)
    enter&=enter.cumsum(1)<=width
    changed=reference.copy()
    i,j=np.nonzero(enter)
    dst=10-enter.sum(1)[i]+enter.cumsum(1)[i,j]-1
    changed[i,dst]=ids[i,j]
    assert (np.diff(np.sort(changed,axis=1),axis=1)>0).all()
    return changed
def compute(d,names,year,threads,result):
    estimates={}
    for key in names:
        x=issued(d,key,year)
        assert x.arm not in estimates
        estimates[x.arm]=x
    controls=list(estimates.values())
    z0=controls[0]
    for z in controls:
        EQ(z0.ids,z.ids);EQ(z0.prior,z.prior)
        assert z.reference['runs']==z0.reference['runs']
        assert z.reference['method']['last']==z0.reference['method']['last']
    last=z0.reference['method']['last']
    receipts={}
    past={}
    for label in ('ind','joint'):
        v,pin=historical(d,year,label=='joint',last,threads)
        past[label]=v;receipts[label]=pin
    baseline=deployed(d)if year==FUTURE else {}
    # Initialise every issuance from immutable forecasts and addresses.
    guesses={'legacy_'+k:v for k,v in past.items()}
    guesses.update({'anchor_'+k:v for k,v in baseline.items()})
    focus={}
    for name,z in estimates.items():
        for k,v in proposals(z).items():guesses[name+'_'+k]=v
        mode='joint'if name.startswith('joint')else'ind'
        focus[name]=mode
        if baseline and name in ('joint','full','history','joint_chemistry'):
            for kind in ('one','two','broad','duel'):
                guesses[name+'_'+kind]=reform(baseline[mode],z,.55*z.rank+.45*z.active,kind)
    issue={k:digest(v)for k,v in guesses.items()}
    offered=dict(complete=z0.ids,**past)
    for mode,v in baseline.items():
        offer=np.column_stack([v,z0.ids])
        overlap=(z0.ids[:,:,None]==v[:,None,:]).any(2)
        offer[:,10:][overlap]=-1
        offered[mode+'_union']=offer
        offered[mode+'_only']=v
    # Labels are joined for diagnostics only.
    bank=evaluate_bank(d,year)
    ratings={k:score(bank,v)for k,v in guesses.items()}
    orders={k:values(bank,v)for k,v in ratings.items()}
    ceilings={k:nominate(bank,v)for k,v in offered.items()}
    contrasts={}
    def compare(a,b,detail=False):
        if a in ratings and b in ratings and a!=b:
            key=a+'__'+b
            if key not in contrasts:contrasts[key]=difference(bank,ratings[a],ratings[b],detail)
    for name,mode in focus.items():
        for key in ('active','rank','affinity','blend','protected'):
            compare('legacy_'+mode,name+'_'+key,key in ('blend','active'))
            compare('anchor_'+mode,name+'_'+key)
        for key in ('one','two','broad','duel'):
            compare('anchor_'+mode,name+'_'+key,True)
    for a,b in [('history','full'),('shuffled','full'),('similarity','history'),('history','joint_chemistry'),
                ('joint_chemistry','joint'),('joint_shuffle','joint'),('full','joint')]:
        for key in ('active','rank','blend','protected'):
            compare(a+'_'+key,b+'_'+key,True)
    compare('legacy_ind','legacy_joint',True)
    compare('anchor_ind','anchor_joint',True)
    job=result/(str(year)+'_orders.npz')
    atomic(job,lambda s:np.savez_compressed(s,index=z0.index,axis=d.axis,
       **{k:v[:,:10].astype('i2')for k,v in guesses.items()}))
    for name,val in orders.items():
        log(year,name,round(val['map10'],7),round(val['choice'],7),val['a10'],val['w10'])
    return dict(scores=orders,contrasts=contrasts,ceiling=ceilings,digests=issue,orders=sha(job),
            labels=digest(bank.labels),old=receipts,anchors=REISSUED if baseline else None,
            clocks={z.key:z.reference for z in controls},cohort=frame(d,year).control)
def run():
    p=argparse.ArgumentParser()
    p.add_argument('names',nargs='+');p.add_argument('--years',nargs='+',type=int,default=[END,FUTURE])
    cfg=p.parse_args();torch.set_num_threads(1)
    d=registered()
    root,_=folder(os.environ['UNIT']);root.mkdir(exist_ok=True,parents=True)
    results={str(year):compute(d,cfg.names,year,int(os.environ['THREADS']),root)for year in cfg.years}
    ledger=dict(analyses=results,registry=d.pin,current=LATER,
        programs={p:sha(Path(__file__).with_name(p))for p in ('receptor_assess22.py','receptor_rank22.py',
            'contest_metrics_late22.py','prospect_duel22.py','prospect_blindpair22.py')},
        command=vars(cfg),job=os.environ['PBS_JOBID'],version=os.environ['REL'])
    note=root/'contrasts.json.gz'
    atomic(note,lambda f:f.write(gzip.compress(json.dumps(ledger,sort_keys=True,allow_nan=False,default=native).encode(),mtime=0)))
    log('done',sha(note),note.stat().st_size)
if __name__=='__main__':run()
