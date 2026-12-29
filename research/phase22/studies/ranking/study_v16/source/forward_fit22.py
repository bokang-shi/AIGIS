"""Fit 2022-frozen incidence and sign modules for both evaluation clocks."""
from receptor_forward22 import *
from receptor_selection22 import train_case,OFFSET
import lightgbm as gb
import gc
MARK={'dated':'Dated','isolated':'Guard'}
def studies(d,b,allow,mask):
    packets={};seals={}
    for letter,years in TIMELINE.items():
        name='rk'+MARK[mask['setting']]+'W'+letter
        parent,temp=folder(name)
        ledger=parent/'snapshot.json';certificate=json.loads(ledger.read_bytes())
        p=parent/'plan.json';assert sha(p)==certificate['condition']
        settings=json.loads(p.read_bytes())
        assert settings['operator']==basis_info()and settings['scope']==mask
        assert settings['config']['group']==letter and settings['config']['policy']==mask['setting']
        assert settings['sampling']==[list(x)for x in CUTS]and settings['seed']==SEED
        assert sorted(map(int,certificate['years']))==list(years)
        seals[name]=dict(seal=sha(ledger),plan=sha(p),release=settings['release'],job=settings['job'])
        for year in years:
            h=parent/f'{year}.json';assert sha(h)==certificate['years'][str(year)]
            z=json.loads(h.read_bytes())
            assert z['study']==sha(p)and z['calendar']==year<CUTOFF
            assert z['timeline']['last']<year and z['timeline']['train']
            packets[year]=NS(parent=temp,details=z,seal=sha(h))
    assert sorted(packets)==list(range(START,CUTOFF))
    n=sum(x.details['sample']for x in packets.values())
    x=np.empty((n,202),'f')
    weights=np.empty(n,'f');y=np.empty(n,'i1')
    direct={};registered={};start=0
    for year,case in sorted(packets.items()):
        f,h,p=year_basis(d,b,allow,year)
        meta=case.details
        assert meta['timeline']==f.control and meta['cutoff']==h.proof and meta['census']==p.info
        file0=case.parent/f'{year}.npz'
        z=data(file0,meta['output'],meta['fields'])
        for k,a in z.items():assert digest(a)==meta['fields'][k]
        q=z['receiver'];t=z['target'];sign=z['sign']
        selected=sign!=0
        EQ(f.index[q[selected]],b.i[f.observed]);EQ(t[selected],b.t[f.observed]);EQ(sign[selected],b.y[f.observed])
        assert (np.diff(q.astype('i8')*S+t)>0).all()
        np.testing.assert_allclose(np.bincount(q,weights=z['weight']),S,rtol=0.,atol=.0001)
        assert np.all(z['weight'][selected]==1.)
        r=slice(start,start+len(q));start+=len(q)
        x[r]=z['x'];weights[r]=z['weight'];y[r]=sign
        # Match the earlier fitted sign basis. The case-only classes use
        # no sampled unreported contact as a negative response.
        observed=z['x'][selected,:92].reshape(-1,2,46).astype('f')
        norm=np.bincount(q[selected])[q[selected]]
        prior=p.prior[t[selected]]
        forms=dict(broad=basis(observed,prior,'full'),contacts=basis(observed,prior,'contacts'),prior=prior)
        direct[year]={k:NS(one=NS(data=a,response=(sign[selected]>0).astype('f'),
                   weight={'broad':1./norm**.45}))for k,a in forms.items()}
        registered[str(year)]=dict(header=case.seal,raw=meta['output'],records=meta['cases'],sample=meta['sample'],
             last=f.control['last'],outside=meta['outside'],identities=f.control['size'],donors=f.control['sources'])
    assert start==n and np.isfinite(x).all()
    return NS(x=x,y=y,w=weights,records=registered,references=seals,calendar=direct)
def sign(table,key,root,threads):
    lists=[table.calendar[yr][key]for yr in sorted(table.calendar)]
    target=root/key;target.mkdir(exist_ok=True)
    m,header=train(lists,'broad',threads,target)
    return header
def single(table,task,root,threads,protocol):
    x=table.x
    if task=='proximity':
        # First 25 descriptors per sign. Neither support-count priors
        # nor nomination position nor assay values enter this refit.
        sample=np.array([*range(25),*range(46,71)])
        x=x[:,sample].copy()
        sub=root/task;sub.mkdir(exist_ok=True)
        _,receipt=train_case(NS(x=x,w=table.w,y=table.y),'active',sub,threads,protocol)
    else:_,receipt=train_case(table,task,root,threads,protocol)
    return receipt
def run():
    p=argparse.ArgumentParser()
    p.add_argument('policy',choices=list(MARK))
    c=p.parse_args()
    torch.set_num_threads(1)
    home,_=folder(os.environ['UNIT']);home.mkdir(exist_ok=True,parents=True)
    d=registered();b=reopen_rows(d);allow,mask=choose(d,b,c.policy)
    threads=int(os.environ['THREADS'])
    table=studies(d,b,allow,mask)
    assert not np.intersect1d(np.flatnonzero(allow),frame(d,END).index).size
    settings=dict(scope=mask,registration=table.references,years=table.records,procedure=basis_info(),
        author=sha(Path(__file__)),learner=sha(Path(__file__).with_name('receptor_selection22.py')),
        signals=digest(table.x),labels=digest(table.y),mass=digest(table.w),correction=OFFSET,rows=len(table.y),
        year_stop=CUTOFF-1,query_labels=0,release=os.environ['REL'],job=os.environ['PBS_JOBID'])
    protocol=home/'design.json';record(protocol,settings)
    tag=sha(protocol)
    log('checked',len(table.y),float(table.w.sum(dtype='f8')),tag)
    with threadpool_limits(limits=1,user_api='blas'),ThreadPoolExecutor(max_workers=3)as pool:
        tasks={key:pool.submit(sign,table,key,home,threads//3)for key in ('broad','contacts','prior')}
        signs={key:job.result()for key,job in tasks.items()}
    record(home/'conditional.json',dict(exposure=tag,models=signs))
    del table.calendar;gc.collect()
    with threadpool_limits(limits=1,user_api='blas'),ThreadPoolExecutor(max_workers=2)as pool:
        learners={k:pool.submit(single,table,k,home,threads//2,tag)for k in ('reported','active','weak','proximity')}
        trained={key:job.result()for key,job in learners.items()}
    seal=home/'sealed.json';record(seal,dict(study=tag,conditional=signs,incidence=trained))
    log('sealed',sha(seal),len(trained))
if __name__=='__main__':run()
