"""Compare the same historical sign learner with and without a slate gate.

Separately tabulate measured pairwise preference for every opposing pair,
preference after censoring at ten, and genuine catalogue retrieval. An
unreported association is never relabelled a measured weak association.
"""
from receptor_assess22 import *
from receptor_open22 import earlier
from receptor_calendar22 import OLD
from probe_calendar22 import open_predictions
from receptor_course22 import batch_random
from concurrent.futures import ThreadPoolExecutor
from scipy.special import log_expit,expit
from types import SimpleNamespace as NS
from threadpoolctl import threadpool_limits
import gzip
ALTERNATE={
 'ind':('rkAskG','d9f262454de84e27c6890a813e4c6675f4cadaf7b5936743cacf4b9476f79a1e'),
 'joint':('rkAskH','9e92f1525edebceb5e0569705d3960bd2b1535064a452a1c54f43a164b6c342c')}
REGISTRATION='6a30424960f158376e4bd13eb3e28d7e6eae9e6803143e6d4275eb9c55741e13'
def full_field(d,year,label):
    home,temp=folder(label)
    verify=home/'verified.json';v=json.loads(verify.read_bytes())
    note=home/'sealed.json';assert sha(note)==v['seal']
    spec=json.loads(note.read_bytes())
    marker=home/'settings.json';assert sha(marker)==spec['setup']
    h=json.loads(marker.read_bytes())
    for k,a in h['software'].items():assert sha(Path(__file__).with_name(k))==a
    assert h['year']==year and h['labels']==0 and h['measurement_addresses']==0
    assert h['source']==d.pin and h['frame']==frame(d,year).control
    assert h['learner']==earlier(d,year).proof
    fields=data(temp/'full.npz',spec['data'],spec['fields'])
    for key,a in fields.items():assert digest(a)==spec['fields'][key]
    EQ(fields['axis'],d.axis);EQ(fields['index'],frame(d,year).index)
    assert fields['full'].shape==(len(fields['index']),S,2)
    return NS(**fields),dict(checked=sha(verify),settings=spec['setup'],record=v['seal'],job=spec['job'],
        release=spec['release'],evidence=h,addresses=v['rows'],calls=spec['contacts'])
def revised(d,year,name):
    home,_=folder(name)
    p=home/'blind.json';s=json.loads(p.read_bytes())
    card=home/'protocol.json';assert sha(card)==s['protocol']
    info=json.loads(card.read_bytes())
    experiment=info['assumptions']
    assert experiment['labels_used']==0 and experiment['cutoff']==year-1 and experiment['register']==d.pin
    assert experiment['supervision']==list(range(START,year))
    for k,a in experiment['code'].items():assert sha(Path(__file__).with_name(k))==a
    for k,j in info['samples'].items():
        assert j['control']['latest']<int(k)
        if int(k)==year:assert j['control']['measured']==0
    for k,a in s['training'].items():
        meta=home/k/'broad.json';assert sha(meta)==a
        assert sha(home/k/'broad.txt.gz')==json.loads(meta.read_bytes())['model']
    x=data(home/'contacts.npz',s['values'],s['signatures'])
    for k,a in x.items():assert digest(a)==s['signatures'][k]
    return x,dict(header=sha(p),protocol=sha(card),training=s['training'],study=experiment,rows=info['samples'][str(year)]['control'])
def annual(year,letter):
    root,_=folder('rkFusedY'+letter)
    ledger=root/'release.json';seal=json.loads(ledger.read_bytes())
    p=root/'study.json';assert sha(p)==seal['study']
    note=json.loads(p.read_bytes())
    assert sha(Path(__file__).with_name('prospect_outside22.py'))==note['learner']
    assert note['panel']==seal['source']==REGISTRATION
    home=root/str(year);plan=home/'train.json';trained=json.loads(plan.read_bytes())
    assert trained['study']==sha(p)and int(trained['stop'])==year-1 and trained['held_signs']==0
    assert sorted(map(int,trained['versions']))==list(range(START,year))
    card=home/'measure.json';assert sha(card)==seal['jobs'][str(year)+'_measure']
    obj=json.loads(card.read_bytes());assert obj['study']==sha(plan)
    for key,h in obj['trained'].items():
        source=home/(key+'.json');assert sha(source)==h
        assert sha(home/(key+'.txt.gz'))==json.loads(source.read_bytes())['model']
    z=data(home/'measure.npz',obj['output'],obj['fields'])
    for k,h in z.items():assert digest(h)==obj['fields'][k]
    label=note['cmd']['mode']+'_'+note['cmd']['policy']
    return label,z,dict(seal=sha(ledger),record=sha(card),year=year,study=note)
def prepare_score(d,year,field,home):
    n=len(field.index);r=np.arange(n)[:,None]
    ids=np.broadcast_to(np.arange(S),(n,S))
    # Equal scores are stably resolved by target index. The measured-pair
    # readout instead gives exact ties one half, including omissions.
    x,v=np.moveaxis(field.full,2,0)
    active,weak,contrast,evidence=np.moveaxis(field.chemistry,2,0)
    values0=dict(full_broad=x,full_mixed=v,strength=evidence,
       balance=contrast,conditional=18.*evidence+log_expit(x),
       adjusted=14.*evidence+6.*contrast+log_expit(x)+.3*log_expit(v))
    slates={};proof={}
    for name,source in [('catalogue',ids),('ind',field.ind),('joint',field.joint),('panel',field.initial)]:
        for tag,a in values0.items():
            if name!='catalogue'and tag not in ('full_broad','conditional','adjusted'):continue
            u=a[r,source.clip(min=0)]
            u[source<0]=-np.inf
            order=np.argsort(-u,axis=1,kind='stable')[:,:10]
            selected=np.take_along_axis(source,order,axis=1).astype('i2')
            if np.any(selected<0):assert name in('ind','joint')
            key=name+'_'+tag
            slates[key]=selected
            proof[key]=digest(selected)
            del u,order
    target=home/'orders.npz'
    atomic(target,lambda f:np.savez_compressed(f,index=field.index,axis=d.axis,**slates))
    certificate=home/'sealed.json'
    record(certificate,dict(year=year,results=proof,record=sha(target),signs=0))
    log('sealed',year,sha(certificate))
    return slates,sha(certificate)
def group_paired(a,b,bank,on):
    return {k:paired(a[on],b[on],v[on])for k,v in bank.clusters.items()}
def uncertainty(bank,matrix,labels,groups,threads):
    dedup=list(dict.fromkeys(labels))
    fields=np.column_stack([matrix[b]-matrix[a]for a,b in dedup])
    use=bank.mixed
    raw=fields[use,:]
    result={}
    for key,group in groups.items():
        cut=group[use];u,g=np.unique(cut,return_inverse=True)
        if len(u)<16:continue
        g=g.ravel();counts=np.bincount(g);n=len(u)
        totals=np.column_stack([np.bincount(g,weights=v)for v in raw.T])
        mass=np.broadcast_to(counts[:,None],totals.shape)
        seq=np.random.SeedSequence(15321+n).spawn(128)
        with threadpool_limits(limits=1,user_api='blas'),ThreadPoolExecutor(max_workers=threads)as pool:
            jobs=[pool.submit(batch_random,s,64,n,totals,mass)for s in seq]
            outcome=np.concatenate([j.result()for j in jobs])
        low,high=np.quantile(outcome,[.025,.975],axis=0)
        result[key]={a+'__'+b:dict(first=a,second=b,units=n,n=int(use.sum()),draws=len(outcome),
           delta=float(raw[:,i].mean()),lower=float(low[i]),upper=float(high[i]))for i,(a,b)in enumerate(dedup)}
    return result
def readout(d,field,orders,year,threads):
    original=OLD if year==END else ALTERNATE
    prior={k:open_predictions(*source)[1]for k,source in original.items()}
    controls={};history={};refs={}
    for key in ('0','1')if year==END else('2',):
        payload,proof=revised(d,year,'rkClockX'+key)
        name=proof['study']['condition']
        history[name]=payload;refs['history_'+name]=proof
    for s in 'ABCDEFGH':
        name,payload,h=annual(year,s)
        controls[name]=payload;refs['model_'+name]=h
    initial=prior['ind']
    q,t,ab=[initial[k]for k in ('rows','target','ab')]
    for fields in [*prior.values(),*history.values(),*controls.values()]:
        EQ(fields['rows'],q);EQ(fields['target'],t)
        if 'ab'in fields:EQ(fields['ab'],ab)
    for key,x in prior.items():
        source=getattr(field,key)
        on=x['positions']>=0
        EQ(source[q[on],x['positions'][on]],t[on])
        assert not np.any(source[q[~on]]==t[~on,None])
    bank=evaluate_bank(d,year)
    y=bank.labels[q,t]
    assert np.isin(y,[-1,1]).all()
    i,j=ab.T;opposite=y[i]!=y[j]
    a=np.where(y[i[opposite]]>0,i[opposite],j[opposite])
    b=np.where(y[i[opposite]]>0,j[opposite],i[opposite])
    active=t[a];weak=t[b];receiver=q[a]
    EQ(q[b],receiver)
    denominator=np.bincount(receiver,minlength=bank.n)
    EQ(denominator,bank.active*bank.weak)
    use=denominator>0
    assert (int(use.sum()),len(receiver))==((2664,4777)if year==END else(6119,10753))
    def difference(v):return v[a].astype('f8')-v[b].astype('f8')
    def signed(x):return x['votes'][opposite].astype('f8').T*y[i[opposite]][None,:]
    gaps={};eligible={}
    for key,p in prior.items():
        unary=difference(p['point'][:,2]);opposed=signed(p)[0]
        gaps[key+'_prior']=.55*opposed+.45*unary
        gaps[key+'_conditional']=unary
        gaps[key+'_opposed']=opposed
    direct=field.full[q,t]
    gaps['broad']=difference(direct[:,0]);gaps['mixed']=difference(direct[:,1])
    for name,p in history.items():
        if 'aligned'in eligible:EQ(eligible['aligned'],p['eligible'])
        eligible['aligned']=p['eligible']
        for k in ('broad','contacts','prior'):
            gaps[name+'_'+k]=difference(p[k])
    for name,p in controls.items():
        marginal,burden=difference(p['point']).T
        opposed,balanced,strength=signed(p)
        for tag,v in [('point',marginal),('burden',burden),('opposed',opposed),('balanced',balanced),('potency',strength),
                 ('committee',.26*marginal+.18*burden+.20*opposed+.18*balanced+.18*strength)]:
            gaps[name+'_'+tag]=v
        gaps[name+'_combined']=.5*marginal+.5*gaps['broad']
    coverage={}
    for name,address in [('ind',field.ind),('joint',field.joint),('panel',field.initial)]:
        here=address[receiver]
        selected=(here==active[:,None]).any(1);rival=(here==weak[:,None]).any(1)
        both=selected&rival
        any0=np.bincount(receiver[both],minlength=bank.n)>0
        eligible[name+'_joined']=use&any0;eligible[name+'_miss']=use&~any0
        flags=selected.astype('i1')-rival.astype('i1')
        gaps[name+'_censored']=np.where(both,gaps['broad'],flags)
        gaps[name+'_abstain']=np.where(both,gaps['broad'],0.)
        gaps[name+'_bound']=np.where(both,1.,flags)
        gaps[name+'_random']=flags
        tallies={}
        for subset,keep in [('both',both),('active_only',selected&~rival),('weak_only',~selected&rival),('neither',~selected&~rival)]:
            count=np.bincount(receiver[keep],minlength=bank.n)
            g=gaps['broad']
            hit=(g>0)+.5*(g==0)
            z=np.bincount(receiver,weights=keep*hit,minlength=bank.n)
            eligible0=count>0;ratio=count.clip(min=1)
            tallies[subset]=dict(queries=int(eligible0.sum()),pairs=int(keep.sum()),
                total_credit=float((z/denominator.clip(min=1))[use].mean()),
                macro=float((z/ratio)[eligible0].mean())if eligible0.any()else None)
        coverage[name]=tallies
    values0={k:np.bincount(receiver,weights=(v>0)+.5*(v==0),minlength=bank.n)/denominator.clip(min=1)for k,v in gaps.items()}
    if year==END:assert abs(values0['broad'][use].mean()-.8856464802645359)<1.e-11
    if year==FUTURE:assert abs(values0['broad'][use].mean()-.830265)<1.e-6
    undirected={name:values(bank,score(bank,m))for name,m in orders.items()}
    for name,m in orders.items():
        if name.endswith('_full_broad'):values0[name+'_ten']=score(bank,m)['choice']
    contrasts=[('ind_prior','broad'),('ind_prior','normal_broad'),('normal_contacts','normal_broad'),
      ('normal_prior','normal_broad'),('broad','normal_broad'),('ind_censored','broad'),('joint_censored','broad'),
      ('ind_abstain','broad'),('panel_censored','broad'),('panel_abstain','broad'),('catalogue_full_broad_ten','broad'),
      ('ind_full_broad_ten','catalogue_full_broad_ten'),('ind_full_broad_ten','panel_full_broad_ten')]
    if year==END:contrasts+=[('ind_prior','framework_broad'),('normal_broad','framework_broad')]
    for mode in ('ind','joint'):
        for tag in ('point','balanced','potency','committee','combined'):
            ref=mode+'_full_'+tag
            contrasts.extend([(mode+'_blind_'+tag,ref),(mode+'_observer_'+tag,ref),(mode+'_exclude_'+tag,ref),('broad',ref)])
    for tag in ('point','balanced','potency','committee','combined'):contrasts.append(('ind_full_'+tag,'joint_full_'+tag))
    valid=dict(all=use,**eligible,**bank.strata)
    tables={};changes={}
    for name,m in valid.items():
        good=m&use
        if not good.any():continue
        table={k:float(v[good].mean())for k,v in values0.items()}
        tables[name]=dict(queries=int(good.sum()),pairs=int(denominator[good].sum()),scores=table)
        tests={}
        for x,y0 in contrasts:
            if name not in ('all','aligned')and x.startswith(('ind_blind','ind_observer','joint_','ind_exclude')):continue
            tests[x+'__'+y0]=group_paired(values0[x],values0[y0],bank,good)
        changes[name]=tests
    bootstrap=uncertainty(bank,values0,contrasts,bank.clusters,threads)
    s=tables['all']['scores']
    for key in ('ind_prior','ind_censored','joint_censored','panel_censored','broad','normal_broad','normal_contacts','normal_prior','ind_full_point','joint_full_point'):
        log('preference',year,key,round(s[key],7))
    for key in ('catalogue_full_broad','ind_full_broad','panel_full_broad','catalogue_conditional'):
        v=undirected[key];log('retrieval',year,key,round(v['map10'],7),v['a10'],v['w10'])
    return dict(original=original,methods=refs,scope=tables,compare=changes,coverage=coverage,
            actual=undirected,bootstrap=bootstrap,labels=digest(bank.labels),units={k:digest(v)for k,v in bank.clusters.items()})
def main():
    p=argparse.ArgumentParser();p.add_argument('year',type=int)
    a=p.parse_args();torch.set_num_threads(1)
    d=registered()
    root,temp=folder(os.environ['UNIT']);root.mkdir(exist_ok=True,parents=True)
    field,proof=full_field(d,a.year,'rkCompleteA'if a.year==END else'rkCompleteB')
    orders,claim=prepare_score(d,a.year,field,root)
    out=readout(d,field,orders,a.year,int(os.environ['THREADS']))
    proof0=dict(catalogue=proof,issued=claim,year=a.year,measure=LATER if a.year==FUTURE else frame(d,a.year).control,
        result=out,script=sha(Path(__file__)),job=os.environ['PBS_JOBID'],release=os.environ['REL'])
    path=root/'gate.json.gz'
    atomic(path,lambda f:f.write(gzip.compress(json.dumps(proof0,default=native,sort_keys=True,allow_nan=False).encode(),mtime=0)))
    log('complete',sha(path),path.stat().st_size)
if __name__=='__main__':main()
