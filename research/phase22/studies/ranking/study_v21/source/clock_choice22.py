"""Subject-family omission and cross-calendar calibration of library policies.

All source receiver fields and chemistry-only neighbourhoods are produced
before this script. Only open 2023 first-role contacts train the optional
gate. For family sensitivity, remove the entire first-year query whenever
any measured receptor belongs to the omitted Pfam family. This omission
applies only to the gate, not to the historic base predictors.
"""
from clock_context22 import *
from scipy.sparse import load_npz
import lightgbm as gb

ACTIONS=('message','solo','strong','conservative','geometry','sharp','signed','bare','weak','attenuate','support')
AXIS='e6c37e9d4c7f170a8a3fed7fbb15290e3703990c23ef0f3f8bf4f40418d8b2ad'
PFAM='b3c025754305ccf6571207cdbce80da0acf2eeebd5cb2b7142f5e146606e47bd'
META='c5e7947075c27ec5b8cfcff4b952ed879d2445f4af6f535ae871bd944ab4b193'
FIT_CONTEXTS=('full','small_1','medium_1')

def families(d):
    root=Path(os.environ['XVIII'])/'inputs/registry/full'
    key=data(root/'axis.npz',AXIS,['legacy_to_row','legacy_ok','axis_sha256'])
    desc=data(root/'pfam_meta.npz',META,['names','axis_sha256'])
    EQ(key['axis_sha256'],desc['axis_sha256']);EQ(d.axis,np.flatnonzero(key['legacy_ok']))
    row=key['legacy_to_row'][d.axis]
    path=root/'pfam.npz';assert sha(path)==PFAM
    x=load_npz(path).tocsr()[row.clip(min=0)].astype('f')
    x.data.fill(1.)
    x=x.multiply((row>=0)[:,None]).tocsc()
    x.eliminate_zeros()
    abundance=np.diff(x.indptr)
    most=np.argsort(-abundance,kind='stable')[:8]
    sets={}
    for j in most:
        flag=x[:,j].toarray().ravel()>0
        assert int(flag.sum())==int(abundance[j])
        sets[str(desc['names'][j])]=flag
    assert len(sets)==8
    return sets
def authenticate(d,a):
    root,_=folder(a.input)
    source=root/'issued.json'
    if a.pin=='sealed':a.pin=sha(source)
    assert sha(source)==a.pin
    receipt=json.loads(source.read_bytes())
    card=root/'input.json';assert sha(card)==receipt['study']
    origin=json.loads(card.read_bytes())
    assert origin['control']==d.pin and not origin['labels']
    assert origin['provenance']==INPUT_RECEIPT
    assert origin['source']==sha(Path(__file__).with_name('clock_context22.py'))
    assert origin['backend']==sha(Path(__file__).with_name('clock_context22.cpp'))
    entries={}
    for year in (END,FUTURE):
        for tag,digest0 in receipt['groups'][str(year)]['contacts'].items():
            p=root/(tag+'.json');assert sha(p)==digest0
            doc=json.loads(p.read_bytes())
            assert doc['source']==origin['source']and doc['clock']==year
            assert not doc['exposure']and doc['history']['fit_clock']==2022
            fields=data(root/(tag+'.npz'),doc['file'],['q','axis','x',*doc['tables']])
            EQ(fields.pop('axis'),d.axis);EQ(fields.pop('q'),frame(d,year).index)
            x=fields.pop('x')
            assert digest(x)==doc['field']
            for k,t in fields.items():
                assert t.min()>=0 and t.max()<S and t.shape==(len(x),10)
                assert np.all(np.diff(np.sort(t,axis=1),axis=1)>0)
                assert digest(t)==doc['tables'][k]
            entries[tag]=NS(x=x,methods=fields,identity=digest0,manifest=doc)
    return entries,origin
def mask(d,prior,groups):
    b=reopen_rows(d)
    q=frame(d,END).index
    eligible=series(d)
    used=np.unique(d.group[d.available&~eligible])
    stable_prior=b.available[q]&d.available[q]&(b.group[q]==d.group[q])
    available=eligible[q]&stable_prior&(b.debut[q]==END)&~np.isin(b.group[q],used)
    assert available.sum()==30900
    assert np.all(b.debut[q[available]]==END)
    options={'all':available}
    docs={}
    for name,members in groups.items():
        flag=(prior.labels[:,members]!=0).any(1)
        keep=available&~flag
        assert not (prior.labels[keep][:,members]!=0).any()
        docs[name]=dict(in_family=int(members.sum()),targets=digest(members),training=int(keep.sum()),
             removed=int((available&flag).sum()),membership=digest(keep))
        options[name]=keep
    return options,dict(groups=docs,clock=END,q=digest(q),rows=len(q),admissible=int(available.sum()),
       unique=int(eligible[q].sum()),dated=int((b.debut[q]==END).sum()),consistent=int(stable_prior.sum()),
       selected=digest(available),blocked=digest(eligible),targets=PFAM,axis=AXIS,metadata=META)
def presentation(packet):
    controls=packet.methods
    alternatives=np.stack([controls[k]for k in ACTIONS],axis=1)
    own=controls['solo'];reference=controls['message']
    n=len(own);v={}
    for k,label in enumerate(('solo','message')):
        baseline=controls[label]
        recurrent=alternatives[:,:,:,None]==baseline[:,None,None,:]
        rank=np.argmax(recurrent,axis=-1)
        valid=recurrent.any(-1)
        v[label+'_head']=rank[:,:,0]+10*(~valid[:,:,0])
        v[label+'_prefix']=valid[:,:,:3].sum(2)
        v[label+'_changed']=(alternatives!=baseline[:,None,:]).sum(2)
        v[label+'_missing']=10-valid.sum(2)
        v[label+'_moves']=(np.abs(rank-np.arange(10))*valid).sum(2)
        v[label+'_discount']=((1./np.log2(rank+2.))*valid/np.arange(1,11)).sum(2)
    v['action']=np.broadcast_to(np.arange(len(ACTIONS)),(n,len(ACTIONS)))
    shared=np.broadcast_to(packet.x[:,None,:],(n,len(ACTIONS),packet.x.shape[1]))
    fields=np.stack([v[k]for k in v],2).astype('f')
    return np.concatenate([shared,fields],2),packet.manifest['columns']+list(v)
def target(bank,packet):
    values0=[score(bank,packet.methods[k])for k in ACTIONS]
    def change(k):
        a=np.column_stack([m[k]for m in values0]).astype('f')
        return a-a[:,:1]
    delta=change('map10')
    return dict(ap=delta,utility=delta+.10*change('a10')-.06*change('w10'))
def choose_action(p,x,predictor,threads):
    n=len(x)
    prediction=predictor.predict(x.reshape(-1,x.shape[-1]),num_threads=threads).reshape(n,len(ACTIONS))
    assert np.isfinite(prediction).all()
    choices=prediction.argmax(1)
    gain=prediction.max(1)-prediction[:,0]
    alternatives=np.stack([p.methods[k]for k in ACTIONS],1)
    selected=alternatives[np.arange(n),choices]
    high=np.where((gain>.003)[:,None],selected,p.methods['message'])
    return NS(choices=choices.astype('i1'),margin=gain.astype('f'),policy=selected,constrained=high)
def calibrate(study,roster,panels,cuts,home,temp,threads):
    base=lambda y,c:panels[f'{study}_{y}_{c}']
    data0=[];times=[];rows=[]
    for s in FIT_CONTEXTS:
        earlier=base(END,s)
        x,names=presentation(earlier)
        data0.append(x)
        if times:assert times[-1]==names
        times.append(names);rows.append(target(roster,earlier))
    train=np.concatenate(data0,axis=0)
    del data0
    peak,names=presentation(base(FUTURE,'full'))
    assert names==times[0]
    slots={};models={};evidence={}
    def infer(group,field,model,tag,context,features):
        result=choose_action(base(FUTURE,context),features,model,threads)
        key=group+'_'+field
        selected=slots.setdefault(context,{})
        selected[key]=result.policy
        if group=='all':
            selected[key+'_margin']=result.constrained
        token=temp/f'{study}_{key}_{context}.npz'
        atomic(token,lambda w:np.savez(w,ids=result.choices,margin=result.margin))
        section=evidence.setdefault(context,{})
        section[key]=dict(registered=base(FUTURE,context).identity,receipt=tag,
            occupancy=np.bincount(result.choices,minlength=len(ACTIONS)).tolist(),
            distribution=sha(token),decisions=digest(result.policy))
    for i,(group,mask0)in enumerate(cuts.items()):
        batch=np.tile(mask0,len(FIT_CONTEXTS))
        X=train[batch].reshape(-1,len(names))
        for field in ('ap','utility'):
            if field=='utility'and i>0:continue
            y=np.concatenate([v[field]for v in rows])[batch].ravel()
            assert len(X)==len(y)
            key=study+'_'+group+'_'+field
            hyper=dict(objective='regression',metric='None',num_threads=threads,max_bin=91,
                 learning_rate=.069,num_leaves=15,feature_fraction=.86,min_data_in_leaf=350,
                 force_col_wise=True,verbosity=-1,seed=955097,deterministic=True,
                 lambda_l1=.18,lambda_l2=6.)
            data0=gb.Dataset(X,label=y,feature_name=names)
            g=gb.train(hyper,data0,num_boost_round=125)
            assert g.current_iteration()==125
            path=home/(key+'.txt.gz')
            atomic(path,lambda w:w.write(gzip.compress(g.model_to_string().encode(),mtime=0)))
            doc=home/(key+'.json')
            record(doc,dict(settings=hyper,clock=END,role=group,observed=int(mask0.sum()),
               supervision=digest(y),model=sha(path),training=digest(mask0),inputs=list(names),
               sample=FIT_CONTEXTS,objective=field,operators=ACTIONS,study=study,steps=125,
               claims=[base(END,c).identity for c in FIT_CONTEXTS]))
            pin=sha(doc)
            models[key]=pin
            log('trained',key,len(y),pin)
            infer(group,field,g,pin,'full',peak)
            if not i:
                for label in CONTEXTS[1:]:
                    z,known=presentation(base(FUTURE,label));assert known==names
                    infer(group,field,g,pin,label,z)
                    del z
            del g,data0
            gc.collect()
        del X
    registrations={}
    for group,methods in slots.items():
        path=home/(study+'_'+group+'.npz')
        atomic(path,lambda f:np.savez_compressed(f,**methods))
        registrations[group]=dict(stored=sha(path),verify={k:digest(v)for k,v in methods.items()},
             source=base(FUTURE,group).identity,evidence=evidence[group])
    return NS(orders=slots,record=dict(training=models,decisions=registrations))
def report_group(bank,cert,scope):
    keep=bank.eligible&scope
    record0={}
    for metric,which in [('map10',keep),('choice',scope&bank.mixed),('recall10',keep),('hit1',keep),('a10',scope),('w10',scope)]:
        if not which.any():continue
        record0[metric]=group_paired(cert[0][metric],cert[1][metric],bank,which)
    return record0
def paired_year(year,study,panels,bank,selected,membership,threads):
    points={};studies={};other={}
    for key in CONTEXTS:
        a=panels[f'{study}_{year}_{key}']
        placements=dict(a.methods)
        if year==FUTURE:placements.update(selected.orders[key])
        scores={k:score(bank,v)for k,v in placements.items()}
        points[key]=scores
        studies[key]=dict(controls=a.manifest['policy'],head=a.identity,orders={k:values(bank,v)for k,v in scores.items()})
        if key!='full':
            for metric,value in scores['solo'].items():EQ(value,points['full']['solo'][metric])
    for name in ('small','medium'):
        members=[points[f'{name}_{i}']for i in (1,2,3)]
        stat={key:{metric:np.mean([t[key][metric]for t in members],axis=0)for metric in value}
                  for key,value in members[0].items()}
        points[name]=stat
    def pick(tag,action):return points[tag][action]
    tests=[];every={}
    def add(ref,key,kind,other):
        a=ref+'_'+key;b=kind+'_'+other
        every[a]=pick(ref,key);every[b]=pick(kind,other)
        tests.append((a,b))
    for label in ('full','far','small','medium'):
        add(label,'solo',label,'message')
        add(label,'unrelated',label,'message')
        if label!='full':add(label,'message','full','message')
        add(label,'message',label,'signed')
        if year==FUTURE:
            for v in ('all_ap','all_utility','all_ap_margin','all_utility_margin'):add(label,'message',label,v)
    for method in ('solo','conservative','geometry','sharp','strong','attenuate','support','weak'):
        if method!='solo':add('full','message','full',method)
    contrasts={}
    for a,b in tests:
        contrast=difference(bank,every[a],every[b],b=='full_message'or b=='full_all_ap')
        contrasts[a+'__'+b]=contrast
    groups=bank.clusters['chemistry'if year==FUTURE else 'structure']
    allpairs=list(contrasts)
    boot=draws(bank,groups,allpairs,every,min(threads,8),4096)
    omitted={}
    for tag,targets in membership.items():
        active=(bank.labels[:,targets]>0).any(1)
        label=(bank.labels[:,targets]!=0).any(1)
        subset=dict(measured=int(label.sum()),active=int(active.sum()),positive=int((bank.eligible&label).sum()),
            mixed=int((bank.mixed&active).sum()),targets=int(targets.sum()),key=digest(targets))
        clean=lambda a,b:report_group(bank,(pick('full',a),pick('full',b)),active)
        evidence=dict(regular=clean('solo','message'))
        if year==FUTURE:
            evidence['all']=clean('message','all_ap')
            evidence['excluded']=clean('message',tag+'_ap')
            evidence['delta']=clean('all_ap',tag+'_ap')
        omitted[tag]=dict(selection=subset,effects=evidence)
    return dict(cohort=year,study=study,raw=studies,combined=contrasts,resampling=boot,omission=omitted)
def main():
    p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('pin')
    args=p.parse_args();threads=int(os.environ['THREADS']);torch.set_num_threads(1)
    d=registered();root,temp=folder(os.environ['UNIT'])
    for path in (root,temp):path.mkdir(exist_ok=True,parents=True)
    receiver,prior=authenticate(d,args)
    family=families(d)
    log('verified',len(receiver),{k:int(v.sum())for k,v in family.items()})
    first=evaluate_bank(d,END)
    selected,eligibility=mask(d,first,family)
    bands=prior['selection']['studies']
    structured={}
    with threadpool_limits(limits=1,user_api='blas'):
        for label in bands:
            structured[label]=calibrate(label,first,receiver,selected,root,temp,threads)
            gc.collect()
        manifest=dict(input=args.input,registry=args.pin,prior=prior,collection=eligibility,
            models={k:v.record for k,v in structured.items()},procedures=sha(Path(__file__)),activities=0,
            commands=dict(choices=ACTIONS,selection=FIT_CONTEXTS,approval=END,assess=FUTURE),
            job=os.environ['PBS_JOBID'],release=os.environ['REL'])
        locked=root/'registered.json'
        seal0=seal(locked.with_suffix('.json.gz'),manifest)
        log('forecasts',seal0)
        articles={};group_info={}
        b=reopen_rows(d)
        for year in (END,FUTURE):
            bank=first if year==END else evaluate_bank(d,year)
            sample=novelty(d,b,year,bank)
            group_info[year]=sample
            for label in bands:
                key=label+str(year)
                out=paired_year(year,label,receiver,bank,structured[label],family,threads)
                out.update(forecast=seal0,scope=sample)
                articles[key]=seal(root/(key+'.json.gz'),out)
                summary=out['raw']['full']['orders']
                log('graded',key,articles[key],*[round(summary[k]['map10'],7)for k in
                    ('solo','message','all_ap','all_utility')if k in summary])
        receipt=root/'receipt.json'
        record(receipt,dict(registered=seal0,readout=articles,condition=args.pin,job=os.environ['PBS_JOBID'],
                            assessment=sha(Path(__file__)),release=os.environ['REL']))
        log('complete',sha(receipt))
if __name__=='__main__':main()
