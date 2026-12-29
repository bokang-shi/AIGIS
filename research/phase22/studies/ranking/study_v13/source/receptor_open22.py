"""Issue historical conditional signs on every query and every receptor.

No measured addresses are needed to request these forecasts. Gating by
prior nominations is a downstream comparison. Only aggregate nomination
orders and signatures are retained persistently. All response surfaces
that can be regenerated are stored in scratch.
"""
from receptor_signature22 import *
from receptor_evaluation22 import PINS_EXACT
from receptor_rank22 import frames,source
from prospect_unseen22 import candidates,reopen
from receptor_top22 import features as shortlist
from scipy.special import expit,log_expit
def earlier(d,year):
    name,pin=PINS_EXACT['full']
    home,_=folder(name)
    marker=home/'forecast.json';assert sha(marker)==pin
    doc=json.loads(marker.read_bytes())
    a=doc['inputs']
    assert a['program']==sha(Path(__file__).with_name('receptor_signature22.py'))
    assert a['evidence']==sources()and a['roster']==d.pin and a['source']==PIN
    assert a['parameters']['policy']=='full'
    root=home/str(year)
    note=root/'measure.json';assert sha(note)==doc['studies'][str(year)+'_measure']
    case=json.loads(note.read_bytes())
    setup=root/'study.json';assert sha(setup)==case['design']
    info=json.loads(setup.read_bytes())
    assert info['settings']==a and int(info['cut'])==year-1 and info['query_signs']==0
    assert sorted(map(int,info['past']))==list(range(START,year))
    models={}
    for key in TASKS[:2]:
        study=root/(key+'.json');assert sha(study)==case['models'][key]
        body=json.loads(study.read_bytes());model=root/(key+'.txt.gz')
        assert sha(model)==body['model']
        m=gb.Booster(model_str=gzip.decompress(model.read_bytes()).decode())
        assert m.current_iteration()==body['iterations']==183
        models[key]=m
    stamp=dict(ledger=pin,design=sha(setup),case=sha(note),models=case['models'],cut=year-1)
    return NS(models=models,proof=stamp,prior=root/'measure.npz',header=case)
def panel(d,year):
    form='CD'if year==END else'AB'
    result={};proof={}
    for tag,letter in zip(('ind','joint'),form):
        name='rkDuel'+letter
        base=candidates(name,d,tag=='joint')
        assert base.policy.stop==year-1
        values=reopen(base,year).targets
        assert values.shape==(len(frame(d,year).index),16)
        assert values.min()>=-1 and values.max()<S
        result[tag]=values
        proof[tag]=dict(job=name,pointer=PINS[name],prediction=digest(values))
    return result,proof
def levels(b):
    # Same chemical pressure and ranking features as the pre-existing
    # exhaustive 32-receptor nominator, available here for every target.
    a=b[:,:,0];w=b[:,:,1]
    def nearest(x):
        return .54*x[:,:,20]+.16*x[:,:,:5].max(2)+.10*x[:,:,21]+.10*x[:,:,22]+.10*x[:,:,10:15].mean(2)
    s=nearest(a);v=nearest(w)
    measured=np.maximum(s,v)
    novelty=.45*a[:,:,24]+.25*a[:,:,23]+.30*a[:,:,21]
    contrast=s+.13*novelty-.20*v-.013*a[:,:,25]
    evidence=.60*s+.40*measured+.06*np.maximum(a[:,:,34],w[:,:,34])
    return np.stack([s,v,contrast,evidence],axis=2)
def probabilities(booster,values,history,threads):
    x=basis(values.astype('f2').astype('f'),history,'full')
    return np.column_stack([m.predict(x,raw_score=True,num_threads=threads).astype('f')for m in booster.values()])
def emit(d,year,engine,refs,home,temp,batch,threads):
    f=frame(d,year);n=len(f.index)
    history=historical(d,f);r=source(d,refs[year],year)
    context=census(d,f)
    EQ(context.prior,r.prior)
    old=earlier(d,year)
    menus,controls=panel(d,year)
    signature=dict(software={name:sha(Path(__file__).with_name(name))for name in
        ('receptor_open22.py','receptor_scan22.py','receptor_scan22.cpp','receptor_signature22.py',
        'receptor_top22.py','receptor_rank22.py','prospect_unseen22.py')},
        frame=f.control,learner=old.proof,lists=controls,source=d.pin,
        history=history.proof,raw=refs[year].receipt,compiled=engine.proof,
        year=year,n=n,targets=S,labels=0,measurement_addresses=0,ops=batch)
    header=home/'settings.json';record(header,signature)
    tick=time.monotonic();ix=np.arange(S,dtype='i4')
    result=np.empty((n,S,2),'f')
    evidence=np.empty((n,S,4),'f')
    contacts=0
    for begin in range(0,n,batch):
        sl=slice(begin,min(n,begin+batch))
        q=f.index[sl]
        idx=np.repeat(q,S).astype('i4');t=np.tile(ix,len(q))
        request=NS(idx=idx,t=t)
        x=bridge(engine,history,request)
        b=x.reshape(len(q),S,2,46)
        selected,local,other,names=shortlist(b)
        EQ(selected,r.ids[sl])
        EQ(local.astype('f2'),r.measurements[sl])
        forecasts=probabilities(old.models,x,context.prior[t],threads).reshape(len(q),S,2)
        result[sl]=forecasts;evidence[sl]=levels(b)
        contacts+=len(q)*len(history.perm)
        if begin%(batch*10)==0:log('clock',year,begin,n,round(time.monotonic()-tick,2))
        del b,x,forecasts
    assert np.isfinite(result).all()and np.isfinite(evidence).all()
    body=dict(index=f.index,axis=d.axis,full=result,chemistry=evidence,initial=r.ids,**menus)
    target=temp/'full.npz';atomic(target,lambda f:np.savez(f,**body))
    seal=home/'sealed.json';record(seal,dict(data=sha(target),fields={k:digest(v)for k,v in body.items()},
        labels=0,setup=sha(header),contacts=contacts,seconds=time.monotonic()-tick,year=year,
        job=os.environ['PBS_JOBID'],release=os.environ['REL']))
    log('sealed',year,sha(seal),contacts,round(time.monotonic()-tick,2))
    # Only after evaluating every label-independent address, compare all
    # earlier requested scores to the exhaustive projection byte-for-byte.
    earlier0=data(old.prior,old.header['output'],old.header['fields'])
    for key,v in earlier0.items():assert digest(v)==old.header['fields'][key]
    a=earlier0['rows'];b=earlier0['target']
    EQ(result[a,b],earlier0['point'])
    report=home/'verified.json';record(report,dict(seal=sha(seal),rows=len(a),aligned=digest(result[a,b]),original=old.header['output']))
    log('checked',year,sha(report),len(a))
def run():
    parser=argparse.ArgumentParser();parser.add_argument('year',type=int,choices=[2023,2024])
    parser.add_argument('--batch',type=int,default=192)
    c=parser.parse_args()
    torch.set_num_threads(1)
    home,temp=folder(os.environ['UNIT'])
    for p in (home,temp):p.mkdir(exist_ok=True,parents=True)
    d=registered();refs,_=frames(d)
    threads=int(os.environ['THREADS'])
    engine=prepare(d,temp,threads)
    with threadpool_limits(limits=1,user_api='blas'):
        emit(d,c.year,engine,refs,home,temp,c.batch,threads)
if __name__=='__main__':run()
