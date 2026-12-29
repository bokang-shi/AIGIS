"""Causal analogue features for new-study prediction and final blind ranking.

For a historical ligand debuting in year y, the visible assays, degree
normalization, year bins and potency aggregates stop in y-1. A representative
can be retrieved from several fingerprint views. It contributes only once
to unique assay support, but agreement of views is a separate feature.
"""
from prospect_search22 import *
from concurrent.futures import ThreadPoolExecutor,as_completed
import threading
OBSERVATIONS=64
LABELS=('positive','weak')
VIEWS=5
TIME_SCALE=7.
def local_spec():
    return dict(program=sha(Path(__file__)),search=spec(),capacity=OBSERVATIONS,clock=TIME_SCALE)
def take(a,i):return np.take_along_axis(a,i,axis=1)
def load_search(name,year,d,f):
    base,scratch=folder(name)
    index=json.loads((base/'complete.json').read_bytes())
    assert index['script']==spec()and index['inputs']==d.pin
    key=str(year);p=base/(key+'.json')
    assert sha(p)==index['files'][key]
    m=json.loads(p.read_bytes());cfg=m['protocol']
    assert cfg['controls']==f.control and cfg['proposals']==POLICY
    assert cfg['protocol']==d.pin and cfg['views']==list(range(VIEWS))
    s=scratch/p.with_suffix('.npz').name
    assert sha(s)==m['file']
    with np.load(s,allow_pickle=False)as z:
        np.testing.assert_array_equal(z['index'],f.index)
        b={k:z[k]for k,h in m['fields'].items()}
    for k,h in m['fields'].items():
        assert digest(b[k])==h
        if k.endswith('_score'):assert np.isfinite(b[k]).all()
        else:assert np.all(d.debut[b[k]]<year)
    return b,sha(p)
def census(d,f):
    h=f.history;i=d.i[h];t=d.t[h];yr=d.year[h]
    yes=d.y[h]>0;test=d.observed[h];u=d.px[h]
    actual=np.bincount(i,minlength=d.n)
    np.testing.assert_array_equal(np.flatnonzero(actual),f.donors)
    assert yr.max()<f.year and np.all(np.diff(i)>=0)
    ptr=actual.cumsum()-actual
    age=(f.year-yr).astype('f')
    decay=np.exp(-(age-1.)/TIME_SCALE)
    paper=np.bincount(d.document[h])
    typ=d.source[h]
    fields={};n=len(f.donors)
    def counts(w):
        return np.bincount(t,weights=w,minlength=S)
    def prevalence(x):
        return np.log((x+1.5)/(x.sum()+1.5*S)).astype('f')
    active=counts(yes);all_=counts(np.ones(len(t)));weak=all_-active
    for name,v in [('observed',np.ones(len(i))),('active',yes),('weak',~yes)]:
        b=counts(v)
        fields[name]=np.log1p(b)
        for window in (1,4,10):
            hist=counts(v*(age<=window))
            fields[name+'_volume'+str(window)]=np.log1p(hist)
            fields[name+'_delta'+str(window)]=prevalence(hist)-prevalence(b)
        fields[name+'_decayed']=prevalence(counts(v*decay))-prevalence(b)
    fields['bias']=np.log((active+2.)/(weak+2.))
    fields['bias4']=np.log((counts(yes*(age<=4))+2.)/(counts((~yes)*(age<=4))+2.))
    fields['endpoint']=counts(d.endpoint[h])/(all_+1.)
    fields['source']=counts(typ)/(all_+1.)
    fields['coverage']=counts(test)/(all_+1.)
    fields['potency']=counts(u*test)/(counts(test)+3.)
    fields['size']=counts(np.log1p(paper[d.document[h]]))/(all_+1.)
    fields['breadth']=counts(np.log1p(actual[i]))/(all_+1.)
    fields['unshared']=counts((actual[i]==1)&yes)/(active+1.)
    fields['balanced']=prevalence(counts(yes/np.sqrt(actual[i]))) - prevalence(active)
    context=np.stack(list(fields.values()),1).astype('f')
    assert np.isfinite(context).all()
    spec0=dict(axis=d.pin['eligible'],date=f.year,donors=n,records=len(i),observed=int((all_>0).sum()),
         recent=int((age<=4).sum()),positive=int(active.sum()),features=list(fields),calendar=digest(context))
    return NS(whole=d,i=i,t=t,positive=yes,test=test,concentration=u,scope=f,age=age,source=typ,
          doc=d.document[h],endpoint=d.endpoint[h],mass=decay,number=actual,ptr=ptr,study=paper,
          prior=context,active=active,weak=weak,info=spec0)
def donors(x,sl):
    relevant=[];sim=[];value=[];tags=[];views=[]
    for view in range(VIEWS):
        for mode,(key,amount)in enumerate(POLICY.items()):
            name=f'v{view}_{key}'
            s=x[name+'_score'][sl].astype('f')
            if key=='core':s=s/(2.-s)
            near=np.exp(22.*(s-s[:,:1]))
            w=(.08+.92*near)/np.sqrt(1.+np.arange(amount,dtype='f'))
            w/=w.sum(1,keepdims=True)
            w*=((.08+.92*s[:,:1])**1.4)
            scale=(.57,.16,.27)[mode]/VIEWS
            relevant.append(x[name][sl]);sim.append(s);value.append(w*scale)
            tags.append(np.full(amount,mode,'u1'));views.append(np.full(amount,view,'u1'))
    candidates=np.column_stack(relevant);n=len(candidates)
    # Primary key is molecule. Within a query, evidence for each donor is
    # summed across directions and fingerprint views before splitting assays.
    idx=np.argsort(candidates,axis=1,kind='stable')
    who=take(candidates,idx)
    start=np.ones(who.shape,bool);start[:,1:]=who[:,1:]!=who[:,:-1]
    r,c=np.nonzero(start);positions=np.flatnonzero(start)
    freq=take(np.hstack(value),idx)
    def add(v):return np.add.reduceat(v.ravel(),positions)
    view=np.concatenate(views)[idx]
    scale=np.concatenate(tags)[idx]
    bits=np.bitwise_or.reduceat((np.uint8(1)<<view).ravel(),positions)
    seen=np.unpackbits(bits[:,None],axis=1).sum(1).astype('f')/VIEWS
    best=np.maximum.reduceat(take(np.hstack(sim),idx).ravel(),positions)
    return NS(n=n,row=r,who=who[r,c],score=add(freq),peak=best,agreement=seen,
           remote=add(freq*(scale==1)),broad=add(freq*(scale==2)),
           views=[add(freq*(view==j))for j in range(VIEWS)])
def summarize(d,q):
    n=q.n
    count=d.number[q.who]
    assert count.min()>0
    owner=np.repeat(np.arange(len(count)),count)
    records=np.arange(len(owner))+(d.ptr[q.who]-count.cumsum()+count)[owner]
    donor=q.who[owner]
    np.testing.assert_array_equal(d.i[records],donor)
    rx=q.row[owner]*S+d.t[records]
    yes=d.positive[records]
    w=q.score[owner].astype('f')
    fac=(1./np.sqrt(count[owner])).astype('f')
    cons=q.agreement[owner]
    unit=w*fac
    # Rank first without any protein identity prior and then rescue candidates
    # enriched for the less frequently reported historical receptors.
    def all_scores(v):return np.bincount(rx,weights=v,minlength=n*S).reshape(n,S).astype('f')
    mass=all_scores(unit*(.19+.81*yes)*(.54+.46*cons))
    uncommon=all_scores(w*yes)/(d.active[None]+12.)**.41
    observed=all_scores(unit)
    low=1.e-8
    def norm(x):return x/(x.sum(1,keepdims=True)+low)
    aggregate=.64*norm(mass)+.24*norm(uncommon)+.12*norm(observed)
    order=np.argsort(-aggregate,1,kind='stable')[:,:OBSERVATIONS]
    valid=take(aggregate,order)>0.
    assert valid[:,0].all()
    idx=np.full((n,S),-1,'i2')
    idx[np.arange(n)[:,None],order]=np.arange(OBSERVATIONS)
    local=idx.ravel()[rx]
    ok=local>=0
    owner=owner[ok];records=records[ok];donor=donor[ok]
    addr=q.row[owner]*OBSERVATIONS+local[ok]
    total=n*OBSERVATIONS
    def reduced(key,v):
        return np.bincount(key,weights=v,minlength=total).astype('f').reshape(n,OBSERVATIONS)
    def maximum(key,v):
        z=np.zeros(total,'f');np.maximum.at(z,key,v)
        return z.reshape(n,OBSERVATIONS)
    def transform(x):return np.log1p(500.*x)
    channels={}
    channels['initial']=transform(take(aggregate,order))
    channels['raw']=transform(take(mass,order))
    channels['rare']=transform(take(uncommon,order))
    channels['survey']=transform(take(observed,order))
    channels['concentration']=np.broadcast_to(np.square(aggregate).sum(1,keepdims=True),order.shape)
    channels['rank']=np.broadcast_to(np.log1p(np.arange(OBSERVATIONS)),order.shape)
    for outward,sign in zip(LABELS,[True,False]):
        mask=d.positive[records]==sign
        key=addr[mask];e=records[mask];r=owner[mask]
        who=donor[mask];v=q.score[r]
        subsidy=np.power(d.number[who],-.5).astype('f')
        def add(v):return reduced(key,v)
        def peak(v):return maximum(key,v)
        weighted=v*subsidy;amount=add(weighted)
        raw=add(v)
        support=add(np.ones(len(v),'f'))
        prior=outward+'_'
        values=dict(overlap=peak(q.peak[r]),total=transform(raw),adjusted=transform(amount),
                    nearest=transform(peak(weighted)),documents=np.log1p(support))
        values['mass_log']=np.log1p(support)
        values['specificity']=amount/(raw+.0001)
        values['similarity']=add(q.peak[r]*weighted)/(amount+.0001)
        values['agreement']=add(q.agreement[r]*weighted)/(amount+.0001)
        values['diversity']=1.-add(weighted**2)/(amount+.0001)**2
        values['remote']=transform(add(q.remote[r]*subsidy))
        values['core']=transform(add(q.broad[r]*subsidy))
        values['recency']=add(weighted*d.mass[e])/(amount+.0001)
        values['very_recent']=transform(add(weighted*(d.age[e]<=2)))
        values['source']=add(weighted*d.source[e])/(amount+.0001)
        values['endpoint']=add(weighted*d.endpoint[e])/(amount+.0001)
        values['assay']=add(weighted*d.test[e])/(amount+.0001)
        values['potency']=add(weighted*d.concentration[e])/(add(weighted*d.test[e])+.0001)
        values['breadth']=add(weighted*np.log1p(d.study[d.doc[e]]))/(amount+.0001)
        for j,view in enumerate(q.views):values['view'+str(j)]=transform(add(view[r]*subsidy))
        # The number of different studies and a max-per-paper vote are
        # distinct from the number of tested chemical components.
        joint=key*len(d.study)+d.doc[e]
        levels,rev=np.unique(joint,return_inverse=True)
        tmp=np.zeros(len(levels),'f');np.maximum.at(tmp,rev.ravel(),weighted)
        paper=levels//len(d.study)
        values['documents']=np.log1p(reduced(paper,np.ones(len(paper),'f')))
        values['paper_scale']=transform(reduced(paper,tmp))
        values['paper_largest']=peak(weighted)/(amount+.0001)
        values['independent']=reduced(paper,tmp)/(amount+.0001)
        # Separate the number of historical scaffolds from study count.
        known=d.whole.available[who]
        core=d.whole.group[who[known]].astype('i8')
        assert not (core<0).any()
        scale=int(core.max(initial=0))+1
        classic=key[known]*scale+core
        classes,reverse=np.unique(classic,return_inverse=True)
        votes=np.zeros(len(classes),'f');np.maximum.at(votes,reverse.ravel(),weighted[known])
        units=classes//scale
        values['scaffolds']=np.log1p(reduced(units,np.ones(len(units),'f')))
        values['scaffold_mass']=transform(reduced(units,votes))
        channels.update({prior+k:v for k,v in values.items()})
    features=np.stack(list(channels.values()),2).astype('f2')
    features[~valid]=0.
    assert np.isfinite(features).all()
    return np.where(valid,order,-1).astype('i2'),features,list(channels)
def transform(d,source,output,work,yr,chunk=160):
    t=time.time();f=frame(d,yr)
    packet,pin=load_search(source,yr,d,f)
    storage=work/f'{yr}.npz';card=output/f'{yr}.json'
    request=dict(script=local_spec(),inputs=d.pin,selection=f.control,search=pin,chunk=chunk)
    if storage.is_file()and card.is_file():
        z=json.loads(card.read_bytes())
        assert z['procedure']==request and z['file']==sha(storage)
        return sha(card)
    hist=census(d,f)
    values=None;index=None
    for j in range(0,len(f.index),chunk):
        sl=slice(j,j+chunk);key,items,fields=summarize(hist,donors(packet,sl))
        if values is None:
            values=np.empty((len(f.index),*items.shape[1:]),items.dtype)
            index=np.empty((len(f.index),key.shape[1]),key.dtype)
        values[sl]=items;index[sl]=key
        if j%(chunk*64)==0:log('features',yr,j,values.shape,round(time.time()-t,2))
    arrays=dict(q=f.index,ids=index,features=values,context=hist.prior)
    atomic(storage,lambda fp:np.savez(fp,**arrays))
    spec0=dict(procedure=request,manifest=hist.info,fields=fields,hashes={k:digest(v)for k,v in arrays.items()},
        file=sha(storage),bytes=storage.stat().st_size,seconds=time.time()-t)
    record(card,spec0)
    log('built',yr,len(index),round(spec0['seconds'],1),storage.stat().st_size)
    return sha(card)
def go():
    parser=argparse.ArgumentParser();parser.add_argument('source')
    p=parser.parse_args()
    label=os.environ['UNIT'];output,work=folder(label)
    for x in (output,work):x.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    d=registered();receipts={}
    with ThreadPoolExecutor(max_workers=min(5,int(os.environ.get('THREADS','3'))))as worker:
        futures={worker.submit(transform,d,p.source,output,work,year):year for year in range(FUTURE,START-1,-1)}
        for f in as_completed(futures):receipts[str(futures[f])]=f.result()
    record(output/'complete.json',dict(issuer=local_spec(),search=p.source,packets=receipts,job=os.environ['PBS_JOBID'],
            release=os.environ['REL'],control=d.pin))
if __name__=='__main__':go()
