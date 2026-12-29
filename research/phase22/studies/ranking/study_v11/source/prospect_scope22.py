"""Factor historical paper scope, ligand selectivity and assay intensity.

An analogue can have many active targets. Distinguish targets tested
repeatedly across that chemical study from those present through one broad
screen, and distinguish targets with selective historical responses from
targets with many promiscuous binders. Neither query study IDs nor query
assay membership enter these features.
"""
from prospect_social22 import *
from scipy.special import expit
from prior_full22 import INPUT,IDS
ROOT='35733225af1bd55e0e3426ef9f975dbbbdc706de91362c87db5240e9f6bd99b6'
def paper(d):
    record=d.i.astype('i8')
    item=d.doc.astype('i8')
    area=d.t.astype('i8')
    code,inverse=np.unique(item,return_inverse=True);study=inverse.ravel()
    source,idx=np.unique(study*S+area,return_inverse=True);idx=idx.ravel()
    consumed,unit=np.unique(study*d.whole.n+record,return_inverse=True);unit=unit.ravel()
    q=d.positive
    known=d.test
    def sum0(i,x):return np.bincount(i,weights=x)
    ones=np.ones(len(record),'f')
    docs=source//S
    per_lig=consumed//d.whole.n
    measured=sum0(idx,ones)
    active=sum0(idx,q)
    numeric=sum0(idx,known)
    repeated=np.bincount(per_lig)
    assays=np.bincount(study)
    rivals=np.bincount(docs)
    share=(measured+.5)/(repeated[docs]+.5)
    rate=(active+1.)/(measured+2.)
    lead=(active+.16*measured)
    amount=(active+.16*measured)/(sum0(docs,lead)[docs])
    # A study may report target-specific measurements on many ligands.
    # The study scope is computed only once. The donor under review can
    # contribute no more than one observation for each receptor.
    informative=(active+.45)/(repeated[docs]+1.)
    emphasis=(.15+.85*rate)*np.sqrt(share)
    panel=sum0(unit,ones)[unit]
    depth=sum0(unit,q)[unit]
    global_degree=sum0(record,q)[record]
    test=sum0(unit,known)[unit]
    concentration=d.concentration*known
    center=sum0(unit,concentration)[unit]
    other=(center-concentration)/np.maximum(1.,test-known)
    advantage=np.where(known&(test>=2),d.concentration-other,0.)
    best=np.zeros(len(consumed),'f')
    np.maximum.at(best,unit,np.where(known,d.concentration+3.,0.))
    tied=known&((d.concentration+3.)>=best[unit]-.22)
    enriched=expit(2.1*advantage).astype('f')
    # A less selective result in the same panel is retained as a signed
    # challenge. This deliberately separates qualitative and dose evidence.
    priority=(.2+.8*informative[idx])*(.18+.82*enriched)
    drive=priority/(sum0(unit,priority*q)[unit]+.04)
    strength=dict(volume=np.log1p(repeated)[study],coverage=share[idx],fraction=amount[idx],
        target_intensity=emphasis[idx],positive_rate=rate[idx],view=np.log1p(rivals)[study],
        single=(panel==1),broad=(panel>=12),many=(depth>=4),screen=np.log1p(assays)[study],
        complete=share[idx]>=.92,exclusive=global_degree<=1,rank=tied,beyond=enriched,
        specific=priority,priority=drive,potency=known,margin=advantage,uncommon=1./np.sqrt(1.+global_degree),
        clear=tied&(test>=2),singular=1./np.sqrt(1.+depth))
    for k,v in strength.items():
        assert np.isfinite(v).all()
        strength[k]=v.astype('f')
    return NS(fields=strength,pid=study,documents=len(code),studies=len(source),labels=len(item))
def observations(d,h,q):
    count=d.number[q.who]
    owner=np.repeat(np.arange(len(count)),count)
    event=np.arange(len(owner))+(d.ptr[q.who]-count.cumsum()+count)[owner]
    donor=q.who[owner];row=q.row[owner]
    assert np.array_equal(d.i[event],donor)
    target=d.t[event]
    present=d.positive[event]
    # One donor can be selected by several views. The search packet
    # already coalesced those duplicate votes before this expansion.
    col=row*S+target
    doc=row*h.documents+h.pid[event]
    n=q.n*S
    score=q.score[owner].astype('f')
    signal=score*(.18+.82*q.agreement[owner])*(.25+.75*expit(12.*(q.peak[owner]-.43)))
    signal=signal/np.power(d.number[donor],.35)
    return NS(event=event,row=row,target=target,positive=present,column=col,size=n,doc=doc,
              molecules=donor,owner=owner,n=q.n,score=score,signal=signal.astype('f'))
def summary(d,h,items,slots):
    x=observations(d,h,items)
    q=x.n
    # Aggregate a query-paper pair first. Regions with many analogues in
    # one source contribute a strong nearest-study vote but do not receive
    # one independent vote for every compound.
    pairs,inv=np.unique(x.doc,return_inverse=True);inv=inv.ravel()
    signal=x.signal
    maximum=np.zeros(len(pairs),'f');np.maximum.at(maximum,inv,signal)
    mass=np.bincount(inv,weights=signal)
    bounded=(signal*maximum[inv]/(mass[inv]+1.e-12)).astype('f')
    src=x.doc*S+x.target
    acts,reverse=np.unique(src,return_inverse=True);reverse=reverse.ravel()
    size=np.bincount(reverse,weights=signal)
    active=np.bincount(reverse,weights=signal*x.positive)
    peak=np.zeros(len(acts),'f');np.maximum.at(peak,reverse,signal)
    vote=(signal*peak[reverse]/(size[reverse]+1.e-12)).astype('f')
    # Accumulate only the supplied candidate addresses, including every
    # receptor of both control lists in the separate prospective pass.
    address=x.column
    target=np.arange(q)[:,None]*S+slots.clip(min=0)
    ok=slots>=0
    fields={}
    for tag,test in [('pos',x.positive),('weak',~x.positive)]:
        key=address[test];index=x.event[test]
        def add(v):return np.bincount(key,weights=v,minlength=x.size)[target].astype('f')
        def hi(v):
            a=np.zeros(x.size,'f');np.maximum.at(a,key,v)
            return a[target]
        def logit(v):return np.log1p(1000.*v)
        w=signal[test];r=vote[test];b=bounded[test]
        normal=add(w);units=add(r)
        group=np.bincount(reverse[test],minlength=len(acts))>0
        distinct=np.bincount(acts[group]//(S*h.documents)*S+acts[group]%S,minlength=x.size)[target].astype('f')
        def addfield(label,value):fields[tag+'_'+label]=value
        addfield('papers',np.log1p(distinct));addfield('raw',logit(normal));addfield('max',logit(units))
        addfield('study',logit(add(b)));addfield('advantage',logit(hi(w)))
        addfield('consistent',add(r*(active[reverse[test]]+.0001)/(size[reverse[test]]+.0002))/(units+.0001))
        for label,feature in h.fields.items():
            if tag=='weak'and label not in ('volume','coverage','fraction','positive_rate','single','broad','singular','target_intensity'):continue
            c=feature[index]
            addfield(label,add(r*c)/(units+.00001))
            if label in ('priority','specific','exclusive','singular','fraction','target_intensity','clear','complete'):
                addfield(label+'_mass',logit(add(r*c)))
                if tag=='pos':addfield(label+'_peak',logit(hi(w*c)))
        addfield('current',logit(add(r*d.mass[index])))
    joined=np.stack([v for v in fields.values()],axis=2).astype('f2')
    joined[~ok]=0.;assert np.isfinite(joined).all()
    return joined,list(fields)
def targets(d):
    path=Path(os.environ['XXII'])/'inputs/ranking/lists.npz'
    a=data(path,INPUT,['q','axis','target'])
    assert digest(a['target'])==IDS
    np.testing.assert_array_equal(a['q'],d.q);np.testing.assert_array_equal(a['axis'],d.axis)
    idx=np.searchsorted(d.axis,a['target'])
    np.testing.assert_array_equal(d.axis[idx],a['target'])
    return idx.reshape(len(d.q),20)
def year_packet(d,m,origin,y,home,temp):
    p=home/f'{y}.json';f=temp/f'{y}.npz'
    if p.is_file():
        manifest=json.loads(p.read_bytes())
        assert manifest['code']==sha(Path(__file__))and manifest['file']==sha(f)
        return sha(p)
    start=time.time()
    b=unpack_annual(y,m,d)
    root=b.info
    lookup,pin=load_search(origin,y,d,root)
    hist=census(d,root);h=paper(hist)
    output=None
    n=len(b.q);extra=targets(d)if y==FUTURE else None
    width=64 if y<FUTURE else 80
    payload=None
    for i in range(0,n,178):
        j=min(n,i+178);sl=slice(i,j)
        raw=donors(lookup,sl)
        slots=b.ids[sl,:width]
        if extra is not None:slots=np.column_stack([slots,extra[sl]])
        x,names=summary(hist,h,raw,slots)
        if output is None:output=np.empty((n,*x.shape[1:]),'f2')
        output[sl]=x
    assert len(names)==output.shape[2]
    content=dict(q=b.q,targets=b.ids[:,:width],values=output[:,:width])
    atomic(f,lambda stream:np.savez(stream,**content))
    note=dict(year=y,code=sha(Path(__file__)),graph=ROOT,search=pin,guard=d.pin['guard'],rules=implementation(),
         source=sha(Path(__file__).with_name('prospect_social22.py')),date=root.control,program=m.proof[str(y)],
         n=n,probes=h.labels,papers=h.documents,studies=h.studies,features=names,archive=f.name,file=sha(f),
         fields={k:digest(v)for k,v in content.items()})
    if extra is not None:
        u=home/'current.npz'
        measurements=output[:,width:].reshape(n,2,10,-1)
        atomic(u,lambda stream:np.savez_compressed(stream,q=d.q,axis=d.axis,values=measurements,
            labels=np.asarray(names)))
        note['current']=dict(output=sha(u),size=u.stat().st_size,heads=digest(measurements),roster=INPUT)
    record(p,note)
    log('document',y,h.documents,h.studies,len(names),f.stat().st_size,round(time.time()-start,1))
    return sha(p)
def run():
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('search');args=p.parse_args()
    home,temp=folder(os.environ['UNIT'])
    for root in (home,temp):root.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    d=registered();m=readout(args.source,d);assert m.digest==ROOT
    with ThreadPoolExecutor(max_workers=13)as executor:
        tasks={executor.submit(year_packet,d,m,args.search,yr,home,temp):yr for yr in range(FUTURE,START-1,-1)}
        cards={str(tasks[k]):k.result()for k in as_completed(tasks)}
    record(home/'complete.json',dict(source=sha(Path(__file__)),graph=ROOT,years=cards,job=os.environ['PBS_JOBID'],
         release=os.environ['REL'],guard=d.pin))
if __name__=='__main__':run()
