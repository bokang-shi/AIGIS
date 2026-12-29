"""Audit pre-2023 matched forecasts and all-target assay-aware retrieval.

Projection, neighbourhood construction and forecast registration precede
opening the fixed development labels. Full-pair, censored-pair and retrieval
metrics have different denominators. The 2024 key denotes the established
later development roster, not a claim of assay-year purity.
"""
from receptor_gate22 import *
from receptor_course22 import draws
from receptor_selection22 import OFFSET,specification,COHORT
from forward_issue22 import COLUMNS,load_all,choose,reopen_rows
from scipy.sparse import csr_matrix
import prospect_network22 as graphing
from scipy.special import softmax
import gc,time

def retrospective(d,year,temp):
    tag='A' if year==END else 'B'
    name='rkSurface'+tag
    root,work=folder(name)
    path=root/'projected.json'
    note=json.loads(path.read_bytes())
    evidence=root/'trained.json';assert sha(evidence)==note['fit']
    fit=json.loads(evidence.read_bytes())
    protocol=root/'inputs.json';assert sha(protocol)==fit['plan']
    menu=json.loads(protocol.read_bytes())
    assert menu['basis']==specification()and menu['cohort']==COHORT
    assert menu['source']==sha(Path(__file__).with_name('receptor_selection22.py'))
    assert menu['supervision']==0 and menu['year']==year and menu['impact']==OFFSET
    assert sorted(map(int,menu['training']))==list(range(START,year))
    assert note['clock']==year and note['labels']==0
    assert note['fields']==['reported','active','weak']
    for key in note['fields']:
        block=root/(key+'.json');assert sha(block)==fit['trained'][key]
        cfg=json.loads(block.read_bytes())
        assert cfg['experiment']==fit['plan']and cfg['iterations']==199
        assert sha(root/(key+'.txt.gz'))==cfg['model']
    z=data(work/'catalogue.npz',note['storage'],note['arrays'])
    for k,x in z.items():assert digest(x)==note['arrays'][k]
    EQ(z['index'],frame(d,year).index);EQ(z['axis'],d.axis)
    field,proof=full_field(d,year,'rkComplete'+tag)
    EQ(z['index'],field.index)
    graph=graphing.graph(year,d,graphing.build(temp))
    return NS(raw=dict(zip(note['fields'],np.moveaxis(z['scores'],2,0)),broad=field.full[:,:,0]),
       screen=field.initial,receiver=field.index,graph=graph,proof=dict(info=sha(path),tag=name,
       trained=note['fit'],template=fit['plan'],source=fit['trained'],earlier=proof['checked'],clock=year-1,
       panel=field.initial.shape[1],roster=d.pin,release=menu['release'],job=menu['job'],
       designs=menu['training'],predictions=note['storage'],issue=note['arrays']),unambiguous=None)

def calendar(d,year,mode):
    policies={'Dated':'dated','Guard':'isolated'}
    name='rk'+mode+'M'+str(year-END)
    home,work=folder(name)
    p=home/'receipt.json';v=json.loads(p.read_bytes())
    q=home/'projection.json';assert sha(q)==v['design']
    a=json.loads(q.read_bytes())
    assert a['fields']==list(COLUMNS)and a['year']==year and a['blind']
    assert a['addresses']==a['labels']==0 and a['program']==sha(Path(__file__).with_name('forward_issue22.py'))
    b=reopen_rows(d);allowed,mask=choose(d,b,policies[mode])
    _,fit=load_all(mask);assert fit==a['fit']
    assert a['scope']['last']==2022 and not a['scope']['train']
    index=frame(d,year).index;assert len(index)==v['rows']
    reg=data(home/'nominations.npz',v['registration'],['index','axis','source'])
    EQ(reg['axis'],d.axis);EQ(reg['index'],index)
    table=np.empty((len(index),S,len(COLUMNS)),'f')
    for i in range(0,len(index),v['batch']):
        h=work/f'batch{i}.json';assert sha(h)==v['parts'][str(i)]
        card=json.loads(h.read_bytes())
        j=min(len(index),i+v['batch'])
        assert card['inputs']==sha(q)and card['begin']==i and card['stop']==j
        part=data(h.with_suffix('.npz'),card['stored'],['column','ids'])
        EQ(reg['source'][i:j],part['ids']);table[i:j]=part['column']
    assert np.isfinite(table).all()and digest(table)==v['checksum']
    prepared=a['input']
    assert prepared['operators']==graphing.implementation()
    graph=data(home/'library.npz',prepared['manifest'],prepared['digest'])
    for k,x in graph.items():assert digest(x)==prepared['digest'][k]
    net=NS(neighbor=graph['peer'],weight=graph['weights'],library=graph['library'],representative=graph['owner'],proof=prepared['setup'])
    clear=(b.debut[index]==year)if year==END else np.ones(len(index),bool)
    if year==END:assert not allowed[index].any()
    verified=dict(info=sha(p),tag=name,input=sha(q),registration=v['registration'],projection=v['checksum'],
       model=fit['marker'],weights=fit['receipt'],scope=mask,donors=a['scope'],dates=fit['study']['years'],
       signed=prepared['manifest'],clock=2022,release=a['application'],job=a['job'])
    return NS(raw=dict(zip(COLUMNS,np.moveaxis(table,2,0))),screen=reg['source'],receiver=index,
       graph=net,proof=verified,unambiguous=clear)

def normalized(x):
    return x/np.maximum(1.e-20,x.sum(1,keepdims=True))

def network(graph):
    refs=graph.representative
    peer=graph.neighbor;sim=graph.weight[:,:,0];labels=graph.library
    n,k=peer.shape
    EQ(refs[refs],refs);EQ(refs[peer],peer)
    assert (refs[:,None]!=peer).all()and (labels[peer]==labels[:,None]).all()
    assert (np.diff(np.sort(peer,axis=1),axis=1)>0).all()
    assert np.all(np.diff(sim,axis=1)<=0.)
    rows=np.arange(n);owners=refs==rows
    unique=np.flatnonzero(owners)
    assert np.all(np.isin(peer,unique))
    # Keep each row's complete weight vector but randomise molecular
    # assignments within its own submitted library. A fixed derangement
    # per neighbourhood forbids self-messages and repeated representatives.
    rng=np.random.default_rng(290712)
    strangers=np.empty_like(peer)
    for label in np.unique(labels):
        which=unique[labels[unique]==label]
        for i in which:
            a=rng.choice(len(which)-1,k,replace=False)
            strangers[i]=which[a+(a>=np.searchsorted(which,i))]
    strangers=strangers[refs]
    assert (strangers!=refs[:,None]).all()
    assert (np.diff(np.sort(strangers,axis=1),axis=1)>0).all()
    assert (labels[strangers]==labels[:,None]).all()
    weight=softmax(22.*sim,axis=1)
    def op(edges):
        return csr_matrix((weight.ravel(),edges.ravel(),np.arange(0,(n+1)*k,k)),shape=(n,n))
    return NS(real=op(peer),shuffle=op(strangers),owner=refs,lab=labels,unique=unique,sim=sim[:,0],
         proof=dict(links=digest(peer),raw=digest(graph.weight),formula=digest(weight),
                    control=digest(strangers),representatives=digest(refs),libraries=digest(labels),setup=graph.proof))

def stable(x,k=10):
    # Break ties by ascending candidate position, including ties at K.
    n=len(x);r=np.arange(n)[:,None]
    tmp=np.argpartition(-x,k-1,axis=1)[:,:k]
    tmp.sort(axis=1)
    ordered=tmp[r,np.argsort(-x[r,tmp],axis=1,kind='stable')]
    edge=x[r,ordered[:,-1:]]
    ties=(x>=edge).sum(axis=1)>k
    if ties.any():ordered[ties]=np.argsort(-x[ties],axis=1,kind='stable')[:,:k]
    return ordered.astype('i2')
def suggest(field,net,year,d):
    """Issue exhaustive direct scores, anonymous peer messages and optional
    late-only sensitivity of a fixed pre-existing slate to these signals."""
    raw=field.raw;n=len(field.receiver);row=np.arange(n)[:,None]
    c=field.screen
    assert c.shape==(n,32)and np.all(c>=0)and np.all(c<S)
    orders={};signals={};origins={};slates={}
    def issue(name,a,scope,keep=True):
        assert a.shape==(n,S)and a.dtype==np.float32 and np.isfinite(a).all()
        assert name not in orders
        orders[name]=stable(a);origins[name]=scope
        if keep:signals[name]=a
    def restrict(name,source,menu):
        a=signals[source];order=stable(a[row,menu])
        orders[name]=menu[row,order].astype('i2');origins[name]=origins[source]
    for key in ('contacts','prior','proximity','broad','active','reported'):
        if key in raw:issue(key,raw[key],'ind')
    pr=expit(raw['reported']);pa=expit(raw['active']);pw=expit(raw['weak'])
    sa=expit(raw['broad'])
    p=.45*pa+.55*pr*sa
    risk=.5*(pw+pr*(1.-sa))
    issue('product',pr*sa,'ind')
    issue('expect',p,'ind')
    issue('penalized',p-.24*risk,'ind')
    issue('distinct',p*(sa+.08)**.5,'ind')
    for key in ['broad','active','expect']:
        restrict('narrow_'+key,key,c)
        restrict('thin_'+key,key,c[:,:16])
    rec=normalized(p)
    prior=np.empty_like(rec)
    for label in np.unique(net.lab):
        chosen=net.unique[net.lab[net.unique]==label]
        mark=np.flatnonzero(net.lab==label)
        assert len(chosen)>24
        total=rec[chosen].sum(0,dtype='f8')
        prior[mark]=(total-rec[net.owner[mark]])/(len(chosen)-1)
    assert prior.min()>=-1.e-9
    np.testing.assert_allclose(prior.sum(1),1.,rtol=1.e-5)
    for tag,x in [('wrong',net.shuffle),('real',net.real),('short',net.real)]:
        if tag=='short':
            restricted=np.zeros_like(p)
            restricted[row,c]=p[row,c]
            msg=x@normalized(restricted)
            own=normalized(restricted)
        else:
            msg=x@rec;own=rec
        specific=normalized(msg*((.002+msg)/(.002+prior))**.25)
        combined=.7*specific+.3*normalized(np.sqrt(own*specific))
        blend=.35*own+.65*combined
        issue('message_'+tag,blend,'joint')
        if tag!='real':continue
        issue('peer',msg,'joint',False)
        issue('consensus',.35*own+.65*msg,'joint')
        issue('specific',.35*own+.65*specific,'joint')
        issue('joint_sign',blend*(.16+sa)**.36,'joint')
        trust=(.27+.55*np.clip((net.sim-.21)/.40,0.,1.))[:,None]
        issue('trust',(1.-trust)*own+trust*combined,'joint')
        restrict('narrow_joint','message_real',c)
    # Keep the top-10 deployment question separate from the intrinsic
    # retrieval experiment. The old archived rank is always visible here.
    if year==FUTURE:
        old=deployed(d)
        for arm,key in [('ind','expect'),('joint','message_real')]:
            first=old[arm]
            orders['v12_'+arm]=first.astype('i2');origins['v12_'+arm]=arm
            x=signals[key];strong=stable(x,20)
            eligible=~(strong[:,:,None]==first[:,None,:]).any(2)
            fresh=strong[row,eligible.argmax(1)[:,None]]
            assert not (fresh==first).any()
            union=np.column_stack([first,fresh])
            slates[arm]=union
            def offer(tag,target):
                assert target.shape==first.shape
                assert (np.diff(np.sort(target,axis=1),axis=1)>0).all()
                name=arm+'_'+tag;orders[name]=target.astype('i2');origins[name]=arm
            # The per-row second system has no scale in common with
            # the first. Log ratios measure relative support only.
            real=np.log(x[row,union]+1.e-7)
            propensity=sa[row,union];weak=risk[row,union];activation=p[row,union]
            rel=np.log(1.+np.arange(11,dtype='f'))
            independent=np.log(activation+1.e-7)
            for metric,quality in [
                ('direct',real),('unary',independent),('sign',np.log(.02+propensity)),
                ('weighted',.68*real+.32*independent+np.log(.12+propensity))]:
                if metric=='unary' and arm=='ind':continue
                for anchor in (1,3):
                    base=quality[:,:10]
                    for discount in (.1,.45,1.5):
                        s=base-discount*rel[:10]
                        take=np.argsort(-s[:,anchor:],axis=1,kind='stable')+anchor
                        target=np.column_stack([first[:,:anchor],first[row,take]])
                        offer(metric+'_order_'+str(anchor)+'_'+str(round(100*discount)),target)
                    for gap in (1.,2.5):
                        item=base-.65*rel[:10]
                        slot=anchor+np.argmin(item[:,anchor:],axis=1)[:,None]
                        support=(quality[:,-1:]-base[row,slot])>gap
                        protect=(weak[:,-1:]<weak[row,slot]+.002)&(activation[:,-1:]>.005)
                        admit=(support&protect).ravel()
                        candidate=first.copy()
                        candidate[row[admit],slot[admit]]=fresh[admit]
                        offer(metric+'_replace_'+str(anchor)+'_'+str(round(10*gap)),candidate)
    return NS(orders=orders,signals=signals,origins=origins,offers=slates)

def register(d,year,mode,result,field,net,home):
    doc=home/'orders.npz'
    atomic(doc,lambda f:np.savez_compressed(f,index=field.receiver,axis=d.axis,**result.orders))
    note=home/'sealed.json'
    saved=dict(year=year,procedure=mode,origin=field.proof,net=net.proof,import_labels=0,
        eligibility=REISSUED if year==FUTURE else None,output=sha(doc),orders={k:digest(v)for k,v in result.orders.items()},
        surfaces={k:digest(v)for k,v in result.signals.items()},branches=result.origins,source=sha(Path(__file__)),
        job=os.environ['PBS_JOBID'],release=os.environ['REL'])
    record(note,saved);log('sealed',mode,year,sha(note),doc.stat().st_size)
    return sha(note),saved

def full_pairs(bank,signals):
    # Every observed opposing pair participates. The labels only locate
    # comparisons among registered all-catalogue scores at this point.
    query,idx=np.nonzero(bank.labels>0)
    z=np.nonzero(bank.labels<0)
    offs=np.r_[0,np.cumsum(bank.weak)]
    receiver=np.repeat(query,bank.weak[query])
    active=np.repeat(idx,bank.weak[query])
    at=np.repeat(offs[query]-np.r_[0,np.cumsum(bank.weak[query])[:-1]],bank.weak[query])+np.arange(len(receiver))
    EQ(z[0][at],receiver);weak=z[1][at]
    denom=np.bincount(receiver,minlength=bank.n);EQ(denom,bank.active*bank.weak)
    quality={};lookup={}
    for name,a in signals.items():
        x=a[receiver,active];y=a[receiver,weak]
        correct=(x>y)+.5*(x==y)
        grouped=np.bincount(receiver,weights=correct,minlength=bank.n)/denom.clip(min=1)
        quality[name]=grouped
        lookup[name]=dict(mixed=int(bank.mixed.sum()),pairs=len(correct),micro=correct.mean(),
                          macro=grouped[bank.mixed].mean(),ties=int((x==y).sum()))
    return quality,lookup
def quantify(d,year,field,forecast,threads):
    bank=evaluate_bank(d,year)
    if field.unambiguous is not None and year==END:
        bank.strata['unambiguous']=field.unambiguous
    full,summary=full_pairs(bank,forecast.signals)
    assert summary['broad']['pairs']==(4777 if year==END else 10753)
    values0={};menu={};top={}
    for name,a in forecast.orders.items():
        item=score(bank,a);top[name]=item
        out=values(bank,item)
        for key,k in bank.strata.items():
            use=k&bank.eligible
            if use.any():out[key+'_map']=item['map10'][use].mean()
            use=k&bank.mixed
            if use.any()and name in full:out[key+'_full']=full[name][use].mean()
        values0[name]=out
    if year==FUTURE:
        for branch in ('ind','joint'):
            old='v12_'+branch
            prior=.7795250941 if branch=='ind'else .8245255680
            baseline=values0[old]['map10']
            assert abs(baseline-(.7743240 if branch=='ind'else .8298046))<1.e-6
            for name,arm in forecast.origins.items():
                if arm!=branch:continue
                result=values0[name]
                result['nominal']=prior+(result['map10']-baseline)*bank.eligible.sum()/18164.
                result['changed']=np.any(forecast.orders[old]!=forecast.orders[name],axis=1).sum()
    menu['nomination']=nominate(bank,field.screen)
    for name,candidates in forecast.offers.items():menu[name]=nominate(bank,candidates)
    tests=[
      ('narrow_broad','broad'),('thin_active','active'),('narrow_active','active'),
      ('narrow_expect','expect'),('active','expect'),('reported','expect'),
      ('broad','expect'),('expect','penalized'),('expect','distinct'),('product','expect'),
      ('expect','message_real'),('expect','trust'),('message_wrong','message_real'),
      ('consensus','specific'),('specific','message_real'),('message_short','message_real'),
      ('narrow_joint','message_real'),('message_real','joint_sign'),('proximity','active'),
      ('contacts','broad'),('prior','broad'),('proximity','expect')]
    if year==FUTURE:
        for branch in ('ind','joint'):
            choices=[k for k in values0 if k.startswith(branch+'_')]
            best=max(choices,key=lambda k:values0[k]['map10'])
            old='v12_'+branch
            tests.extend([(old,best),(old,branch+'_weighted_order_1_45'),(old,branch+'_weighted_replace_3_10')])
    contrast={}
    for first,second in tests:
        key=first+'__'+second
        if first not in top or second not in top or key in contrast:continue
        baseline=top[first];treatment=top[second]
        r=difference(bank,baseline,treatment,True)
        if first in full and second in full:
            for tag,scope in [('all',np.ones(bank.n,bool)),*bank.strata.items()]:
                use=scope&bank.mixed
                if use.any():r[tag]['uncensored']=group_paired(full[first],full[second],bank,use)
        contrast[key]=r
    # Combined small-sample clusters can be highly influential, so retain
    # analytic document and library sensitivity alongside the bootstrap.
    keep=['active__expect','expect__message_real','message_wrong__message_real','message_short__message_real']
    if 'proximity'in top:keep+=['proximity__active']
    if year==FUTURE:keep+=[k for k in contrast if k.startswith('v12_')]
    groups=next(iter(bank.clusters.values()))if year==FUTURE else bank.clusters['structure']
    record0=draws(bank,groups,list(dict.fromkeys(keep)),top,min(threads,10),4096)
    return dict(table=values0,preference=summary,comparisons=contrast,nomination=menu,
        bootstrap=record0,counts={k:int(u.sum())for k,u in bank.strata.items()})

def main():
    a=argparse.ArgumentParser()
    a.add_argument('year',type=int,choices=[END,FUTURE])
    a.add_argument('mode',choices=['Surface','Guard','Dated'])
    cfg=a.parse_args()
    torch.set_num_threads(1)
    home,temp=folder(os.environ['UNIT'])
    for p in (home,temp):p.mkdir(exist_ok=True,parents=True)
    d=registered()
    with threadpool_limits(limits=1,user_api='blas'):
        if cfg.mode=='Surface':field=retrospective(d,cfg.year,temp)
        else:field=calendar(d,cfg.year,cfg.mode)
        graph=network(field.graph)
        forecast=suggest(field,graph,cfg.year,d)
        seal,record0=register(d,cfg.year,cfg.mode,forecast,field,graph,home)
        report=quantify(d,cfg.year,field,forecast,int(os.environ['THREADS']))
    receipt=home/'readout.json.gz'
    record1=dict(sealed=seal,proof=record0,readout=report)
    atomic(receipt,lambda f:f.write(gzip.compress(json.dumps(record1,default=native,sort_keys=True,allow_nan=False).encode(),mtime=0)))
    for key in ['broad','active','expect','distinct','message_wrong','message_real','trust','joint_sign']:
        y=report['table'][key]
        log(key,*[round(y[k],6)for k in ('map10','choice','recall10','a1','w1','a10','w10')])
    log('verified',sha(receipt),receipt.stat().st_size)
if __name__=='__main__':main()
