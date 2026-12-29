"""Create study-year evidence for every measured target or offered rival.

The response learner is allowed to see every historically observed
receptor, including weak targets and targets absent from the 16 nominees.
Estimates at a query target are invariant to the order or composition
of requests. All target-to-target relations use a static bank or assay
history ending before the query year. No calendar test signs are needed
to materialize the feature bank.
"""
from prospect_blindpair22 import *
from concurrent.futures import ThreadPoolExecutor,as_completed
import threading
def recipe():
    return {k:sha(Path(__file__).with_name(k))for k in ('prospect_unseen22.py','prospect_blindpair22.py',
       'prospect_oppose22.py','prospect_duel22.py','prospect_social22.py')}
def candidates(name,d,joint):
    root,scratch=folder(name)
    card=root/'forecast.json';assert sha(card)==PINS[name]
    note=json.loads(card.read_bytes())
    cfg=root/'inputs.json';assert sha(cfg)==note['script']
    plan=json.loads(cfg.read_bytes())
    assert plan['calendar']==d.pin and plan['input']==AGG
    assert plan['policy']['joint']==joint and plan['program']==recipe()['prospect_duel22.py']
    assert plan['engine']==recipe()['prospect_social22.py']
    return NS(base=scratch,source=name,plan=plan,policy=NS(**plan['policy']))
def reopen(offer,date):
    entry=offer.plan['cohorts'][str(date)]
    p=offer.base/f'{date}.npz'
    z=data(p,entry['packet'],['vectors','ids'])
    for key,h in z.items():assert digest(h)==entry['fields'][key]
    return NS(targets=z['ids'],x=z['vectors'],one=offer.policy)
def connections(d,prior,year,static):
    # Counts are censored strictly before each frame, even for historical
    # cross-target panel co-occurrence and signed preference frequencies.
    res={}
    def norm(x):
        n=x.diagonal()
        return x/np.sqrt((n[:,None]+1.)*(n[None,:]+1.))
    res['same']=norm(prior.positive)
    res['weak']=norm(prior.weak)
    res['paper']=norm(prior.papers)
    res['papers_active']=norm(prior.both)
    res['beat']=prior.contest/(prior.contest+prior.contest.T+prior.positive+prior.weak+4.)
    res['lost']=res['beat'].T
    res['direction']=np.log((prior.contest+2.)/(prior.contest.T+2.))
    res['recent']=np.log((prior.current+2.)/(prior.current.T+2.))
    for name,p in static.items():res['related_'+name]=np.maximum(p,0.)
    for v in res.values():np.fill_diagonal(v,0.)
    return res
def adapters(z,b,bindings,q,t,x,pos):
    idx=z.targets[q].astype('i4');where=idx.clip(min=0)
    valid=idx>=0
    assert not (idx>=S).any()
    # Aggregate local measured-vs-weak evidence across the fixed pressure
    # panel. The queried receptor's own vote is removed from the transfer.
    donors=z.x[q].astype('f')
    present=(where!=t[:,None])&valid
    flags=dict(score=np.expm1(donors[:,:,0]),active=np.expm1(donors[:,:,8]),weak=np.expm1(donors[:,:,37]),
               peak=donors[:,:,6],counter=donors[:,:,35])
    if z.one.joint:
        flags.update(cohort=donors[:,:,67],library=donors[:,:,69])
    outputs=[];labels=[]
    def add(label,value):
        assert value.shape==q.shape and np.isfinite(value).all(),label
        outputs.append(value.astype('f'));labels.append(label)
    found=(b.ids[q,:80 if z.one.joint else 64]==t[:,None]).any(1)
    add('nominated',pos>=0);add('has_evidence',found)
    add('priority',np.where(pos<0,17,pos))
    for label,v in flags.items():
        u=v*present
        add('pressure_'+label,np.log1p(u.sum(1)))
        scale=u/(u.sum(1,keepdims=True)+.0001)
        flags[label]=scale
    for key,m in bindings.items():
        links=m[t[:,None],where]*present
        add(key+'_anchor',links[:,0])
        add(key+'_auxiliary',links[:,1])
        add(key+'_max',links.max(1));add(key+'_count',(links>.15).sum(1))
        for tag,weight in flags.items():add(key+'_'+tag,(links*weight).sum(1))
    out=np.column_stack(outputs)
    assert len(set(labels))==len(labels)
    return labels,out
def collect(d,b,offers,static,trial,forms,home,temp):
    year=b.date
    rawframe=b.info
    history=rawframe.history
    assert np.all(d.year[history]<year)
    if year<=END:
        assert np.intersect1d(d.document[history],d.document[rawframe.observed]).size==0
        assert np.intersect1d(d.i[history],rawframe.index).size==0
    prior=molecule_pressure(d,year)
    binding=connections(d,prior,year,static)
    output={}
    for mode in forms:
        offer=offers[mode]
        state=reopen(offer,year)
        destinations=['measure']
        if year==FUTURE and trial=='all':destinations.append(mode)
        for phase in destinations:
            name=f'{year}_{mode}_{phase}'
            target=temp/(name+'.npz');ledger=home/(name+'.json')
            exposure=dict(clock=year,mode=mode,input=offer.plan['cohorts'][str(year)]['packet'],
                 evidence=recipe(),group=rawframe.control,level=phase,registration=PINS[offer.source])
            if ledger.is_file():
                prev=json.loads(ledger.read_bytes());assert prev['settings']==exposure and prev['raw']==sha(target)
                output[name]=sha(ledger);continue
            if year<FUTURE:
                q=np.searchsorted(rawframe.index,d.i[rawframe.observed]).astype("i4")
                t=d.t[rawframe.observed].astype("i4")
            else:q,t=contacts(d,b,phase)
            x,level=gather(b,state,q,t,static)
            ab=links((q,t))
            cards=[];head=None
            for j in range(0,len(q),1024):
                sl=slice(j,j+1024)
                names,fields=adapters(state,b,binding,q[sl],t[sl],x[sl],level[sl])
                if head is None:head=names
                assert head==names
                cards.append(fields)
            new=np.vstack(cards).astype('f2')
            assert np.isfinite(new).all()
            a,b0=ab.T
            extra=pressure(prior,t[a],t[b0]);reverse=pressure(prior,t[b0],t[a])
            same=np.column_stack([v[t[a],t[b0]]for v in static.values()])
            contents=dict(rows=q,target=t,positions=level,raw=x,extra=new,ab=ab,
                pair=np.stack([extra,reverse],axis=1).astype('f2'),links=same.astype('f2'))
            assert all(np.isfinite(v).all()for v in contents.values())
            atomic(target,lambda f:np.savez(f,**contents))
            note=dict(settings=exposure,columns=head,feature_count=x.shape[1],raw=sha(target),
                  n=len(q),captured=int((level>=0).sum()),pairs=len(ab),
                  outputs={k:digest(v)for k,v in contents.items()},size=target.stat().st_size)
            record(ledger,note);output[name]=sha(ledger)
            log('staged',name,len(q),len(ab),len(head),target.stat().st_size)
    return output
def launch():
    parser=argparse.ArgumentParser()
    parser.add_argument('--models',nargs='+',default=['ind','joint'])
    parser.add_argument('--scope',choices=['all','measure'],default='all')
    parser.add_argument('--dates',nargs='+',type=int,default=list(range(2024,2011,-1)))
    a=parser.parse_args()
    torch.set_num_threads(1)
    d=registered();source=readout('rkGraphA',d);assert source.digest==AGG
    offers={mode:candidates('rkDuel'+code,d,mode=='joint')for mode,code in [('ind','A'),('joint','B')]}
    home,temp=folder(os.environ['UNIT'])
    for p in (home,temp):p.mkdir(exist_ok=True,parents=True)
    completed={}
    with threadpool_limits(limits=1):
        matrix=graph(d,NS(transfer='real'))
        def process(year):
            packet=unpack_annual(year,source,d)
            return collect(d,packet,offers,matrix,a.scope,a.models,home,temp)
        with ThreadPoolExecutor(max_workers=6)as pool:
            pending={pool.submit(process,year):year for year in a.dates}
            for future in as_completed(pending):completed.update(future.result())
    path=home/'universe.json'
    record(path,dict(graph=AGG,source=recipe(),calendar=d.pin,parameters=vars(a),frames=completed,
           role=INCUMBENT,addresses=PACK,job=os.environ['PBS_JOBID'],release=os.environ['REL']))
    log('ready',sha(path),len(completed))
if __name__=='__main__':launch()
