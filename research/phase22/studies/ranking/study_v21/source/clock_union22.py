"""Transfer near and withheld-nearest chemistry votes across a dated panel.

The 2023 calibration uses full-depth issue controls and no row with a known
framework shared with the later protected list. The scorer takes no receptor
identities as features. Fit one set of trees to nearest-only contacts and
another to the identical records with access to the less similar peers.
The active, weak and unreported categories remain distinct. A separately
signed development order is inspected only in the final projection.
"""
from clock_choice22 import *

FROZEN='0c83c6027919f1c1ac7fd4f03fcdfdbeb6c24dec7f087c925b782ab42f8a7a2c'
ROLE='d303099cf8bd10b7f17cad2c4336629574b62ab5723b293dfb5a9ec32fd2bda9'
FILTERS=('full','far')

def historical(d):
    folder0=Path(os.environ['XXII'])/'inputs/ranking'
    metadata=folder0/'orders_v14.json'
    assert sha(metadata)==ROLE
    m=json.loads(metadata.read_bytes());assert not m['labels']
    prior=data(folder0/'orders_v14.npz',m['packet'],['target','q','axis','fold'])
    for k,v in prior.items():assert digest(v)==m['fields'][k]
    EQ(prior['q'],d.q);EQ(prior['axis'],d.axis)
    old=prior['target'][:,1]
    index=np.searchsorted(d.axis,old)
    EQ(d.axis[index],old)
    assert index.shape==(len(d.q),10)
    return index.astype('i2')

def proposals(entries,study,year):
    return [entries[f'{study}_{year}_{code}']for code in FILTERS]
def groups(entries):
    x=entries[0]
    mask=np.zeros((len(x.x),S),'i1')
    for k,proposal in enumerate(entries):
        for method in ACTIONS:
            row=proposal.methods[method]
            mask[np.arange(len(x.x))[:,None],row]|=1<<k
    return mask
def profile(d,study,year,entries,previous=None):
    p=groups(entries)
    n=len(p)
    assert n==len(frame(d,year).index)
    # Extra rows for the signed role diagnostic cannot enter the candidate
    # masks, change covariate values, or appear in an earlier training batch.
    needed=p>0
    if previous is not None:
        assert year==FUTURE
        needed[np.arange(n)[:,None],previous]=True
    row,col=np.nonzero(needed)
    valid=p[row,col]>0;near=(p[row,col]&1)>0
    assert np.bincount(row[near]).min()>=10
    assert np.bincount(row[valid]).min()>=10
    fields={};shared=[];far=[]
    def add(name,value,extra=False):
        assert value.shape==row.shape and name not in fields
        fields[name]=value.astype('f',copy=False)
        (far if extra else shared).append(name)
    def roles(source,prefix,extra):
        rows=source.methods
        combined=np.full((n,S),11,dtype='u1')
        observed={}
        for k in ACTIONS:
            if extra and k=='solo':continue
            rank=rows[k];combined[np.arange(n)[:,None],rank]=np.arange(1,11)
            here=combined[row,col]
            add(prefix+k,here,extra)
            observed[k]=here
            combined[np.arange(n)[:,None],rank]=11
        matrix=np.stack(list(observed.values()),1)
        for j in (1,3,10):add(prefix+'votes_'+str(j),(matrix<=j).sum(1),extra)
        add(prefix+'mass',(1./matrix).mean(1),extra)
        add(prefix+'range',np.ptp(matrix,1),extra)
        add(prefix+'dispersion',matrix.std(1),extra)
        add(prefix+'best',matrix.min(1),extra)
        for j,key in enumerate(source.manifest['columns']):
            add(prefix+'query_'+key,source.x[row,j],extra)
        return observed
    central=roles(entries[0],'nearest_',False)
    weak=roles(entries[1],'remote_',True)
    for k in weak:
        a=central[k].astype('f');b=weak[k].astype('f')
        add('excess_'+k,1./b-1./a,True)
        add('interaction_'+k,1./(a*b),True)
    raw=calendar(d,year,study)
    assert raw.proof['clock']==2022
    # All slopes and offsets are calculated on the full axis. Projecting a
    # different target has no effect on any previously projected row.
    for key,values0 in raw.raw.items():
        v=values0[row,col];lead=values0.max(1);center=values0.mean(1)
        add('vote_'+key,v);add('gap_'+key,v-lead[row]);add('mean_'+key,v-center[row])
    inputs={'full':np.arange(len(shared)),'union':np.arange(len(shared)+len(far))}
    names=shared+far
    matrix=np.column_stack([fields[k]for k in names])
    assert np.isfinite(matrix).all()
    for arm in entries:
        EQ(arm.methods['solo'],entries[0].methods['solo'])
    assert digest(raw.receiver)==digest(frame(d,year).index)
    pin0=dict(program=sha(Path(__file__)),sources=[k.identity for k in entries],clock=year,
           annual=raw.proof['input'],n=n,origin=raw.proof['model'],keys=names,axis=digest(d.axis),rows=digest(row),
           targets=digest(col),covariates=digest(matrix),first=int(near.sum()),all=int(valid.sum()),extras=int((~valid).sum()),
           primary=digest(near),union=digest(valid),width={k:len(v)for k,v in inputs.items()})
    return NS(row=row,col=col,valid=valid,near=near,n=n,fields=matrix,names=names,inputs=inputs,
        single=entries[0].methods['solo'],early=entries[0].methods['message'],secondary=entries[1].methods['message'],metadata=pin0)

def analysis(root,study,train,obs,selection,method,threads):
    # Both learners get identical rows and responses, including challengers
    # first shown by the remote arm. They differ only by access to that vote.
    ix=np.flatnonzero(selection[train.row]&train.valid)
    i=train.row[ix];j=train.col[ix]
    y=obs.labels[i,j]
    charge=np.bincount(i,minlength=obs.n);assert charge[selection].min()>=10
    labels={'active':(y>0).astype('f'),'weak':(y<0).astype('f')}
    weights={'active':np.ones(len(y),'f'),'weak':np.ones(len(y),'f')}
    # An additional tree estimates expected AP numerator mass with the
    # observed number of positive assays on the complete protein axis.
    labels['mass']=labels['active']/np.maximum(1.,obs.active[i])
    weights['mass']=(charge[i].mean()/charge[i])**.38
    features=train.inputs[method]
    names=[train.names[q]for q in features]
    X=train.fields[ix,:len(names)]
    assert X.shape==(len(i),len(features))
    records={};models={}
    for k,answer in labels.items():
        loss='cross_entropy'if k=='mass'else 'binary'
        key=study+'_'+method+'_'+k
        hyper=dict(objective=loss,metric='None',num_threads=threads,num_leaves=31,max_bin=137,
             learning_rate=.067,feature_fraction=.83,min_data_in_leaf=115,force_col_wise=True,
             seed=274521,verbosity=-1,deterministic=True,lambda_l1=.22,lambda_l2=6.)
        matrix=gb.Dataset(X,label=answer,weight=weights[k],feature_name=names)
        estimator=gb.train(hyper,matrix,num_boost_round=215)
        assert estimator.current_iteration()==215
        model=root/(key+'.txt.gz')
        atomic(model,lambda w:w.write(gzip.compress(estimator.model_to_string().encode(),mtime=0)))
        receipt=dict(issue=train.metadata,kind=k,name=key,rounds=215,settings=hyper,sha256=sha(model),
             labels=digest(answer),charge=digest(weights[k]),contacts=len(i),selected=digest(ix),
             primary=int((y>0).sum()),weak=int((y<0).sum()),count=int(selection.sum()),columns=names)
        out=root/(key+'.json');record(out,receipt);records[k]=sha(out)
        clone=gb.Booster(model_str=gzip.decompress(model.read_bytes()).decode())
        models[k]=clone
        del matrix,estimator
        gc.collect()
        log('trained',key,len(i),records[k])
    return models,records

def issue(root,study,models,x,prior,threads):
    series0={};controls={};records={}
    # Primary rank prior. Changing another diagnostic candidate does not
    # change the score for any exposed target here.
    i=x.row;j=x.col
    for label in ('full','union'):
        fields=x.fields[:,:len(x.inputs[label])]
        projected={k:net.predict(fields,num_threads=threads).astype('f')for k,net in models[label].items()}
        assert all(np.isfinite(m).all()for m in projected.values())
        path=root/(study+'_'+label+'_scores.npz')
        atomic(path,lambda f:np.savez_compressed(f,row=i.astype('i4'),col=j.astype('i2'),**projected))
        records[label]=dict(registration=sha(path),layers={k:digest(v)for k,v in projected.items()})
        active,weak,mass=[projected[k]for k in ('active','weak','mass')]
        conditioned=np.sqrt(mass*active)
        options=dict(ap=mass,active=active,product=conditioned,
            safeguard=conditioned-.12*weak,charge=conditioned-.38*weak)
        for key,proposal in options.items():
            prefix=label+'_'+key
            z=np.full((x.n,S),-1.e10,'f')
            z[i,j]=proposal
            signed=z[np.arange(x.n)[:,None],prior]
            z[i[~x.valid],j[~x.valid]]=-1.e10
            series0[prefix+'_opened']=stable(z)
            z[i[~x.near],j[~x.near]]=-1.e10
            series0[prefix+'_limited']=stable(z)
            if key not in ('product','safeguard'):continue
            # This is the sole use of the v14 roles. The fixed list is
            # scored without supplying even its rank to the fitted trees.
            seat=np.arange(10)
            graded=signed+.15/(seat+1.)**1.55
            order=np.argsort(-graded[:,3:],axis=1,kind='stable')+3
            first=np.concatenate([prior[:,:3],prior[np.arange(x.n)[:,None],order]],1)
            EQ(np.sort(first,axis=1),np.sort(prior,axis=1))
            EQ(first[:,:3],prior[:,:3])
            controls['v14_'+prefix]=first
    entries=dict(direct=x.single,message=x.early,far=x.secondary,registered=prior,**series0,**controls)
    for name,candidate in entries.items():
        assert candidate.shape==(x.n,10)and np.all(np.diff(np.sort(candidate,axis=1),axis=1)>0)
        assert candidate.min()>=0 and candidate.max()<S
    p=root/(study+'_issued.npz')
    atomic(p,lambda f:np.savez_compressed(f,**entries))
    return entries,dict(likelihood=records,tabulation=sha(p),columns={k:digest(v)for k,v in entries.items()})

def report0(z,orders,bank,threads):
    def ceiling(flag):
        recovered=np.bincount(z.row[flag],weights=(bank.labels[z.row[flag],z.col[flag]]>0),
                              minlength=bank.n).astype('i4')
        return dict(shown=int(flag.sum()),active=int(recovered.sum()),
            any=int(np.count_nonzero(recovered)),capacity=int(recovered.clip(max=10).sum()),
            query_fraction=float((np.minimum(recovered,10)[bank.eligible]/bank.active[bank.eligible]).mean()))
    metrics={k:score(bank,v)for k,v in orders.items()}
    reports={k:values(bank,v)for k,v in metrics.items()}
    pairs=[('direct','message'),('message','far')]
    for label in ('full','union'):
        for kind in ('ap','active','product','safeguard','charge'):
            key=label+'_'+kind
            opened=key+'_opened';limited=key+'_limited'
            pairs.extend([('message',opened),(limited,opened)])
            if label=='union':
                for ending in ('_limited','_opened'):
                    pairs.append(('full_'+kind+ending,key+ending))
                for item in ('product','safeguard'):
                    if item==kind:pairs.append(('v14_full_'+kind,'v14_union_'+kind))
            if kind in ('product','safeguard'):pairs.append(('registered','v14_'+key))
    sides={a+'__'+b:difference(bank,metrics[a],metrics[b],b in ('union_product_opened','union_safeguard_opened'))for a,b in pairs}
    boot=draws(bank,bank.clusters['chemistry'],list(sides),metrics,min(threads,10),4096)
    return dict(bounds=dict(full=ceiling(z.near),extended=ceiling(z.valid)),
            table=reports,contrasts=sides,bootstrap=boot)

def campaign(d,root,study,entries,permitted,eligible,threads):
    den=proposals(entries,study,END)
    base=profile(d,study,END,den)
    log('training',study,base.metadata['first'],base.metadata['all'])
    audit=base.metadata
    nets={};seals={}
    for label in ('full','union'):
        nets[label],seals[label]=analysis(root,study,base,eligible,permitted,label,threads)
    del base
    gc.collect()
    probe=proposals(entries,study,FUTURE)
    archived=historical(d)
    out=profile(d,study,FUTURE,probe,archived)
    assert out.metadata['keys']==audit['keys']
    assert out.metadata['origin']==audit['origin']
    orders,record0=issue(root,study,nets,out,archived,threads)
    doc=dict(script=sha(Path(__file__)),training=audit,manifests=seals,receiver=out.metadata,
        configuration=study,networks=FROZEN,prior=ROLE,issuance=record0,measures=0)
    path=root/(study+'_registered.json');record(path,doc)
    log('issued',study,sha(path))
    # Retain indices only for post-registration coverage.
    return NS(row=out.row,col=out.col,valid=out.valid,near=out.near,entries=orders,record=sha(path))

def main():
    threads=int(os.environ['THREADS']);torch.set_num_threads(1)
    root,_=folder(os.environ['UNIT']);root.mkdir(exist_ok=True,parents=True)
    d=registered()
    entries,meta=authenticate(d,NS(input='rkContext',pin=FROZEN))
    early=evaluate_bank(d,END)
    choices,eligibility=mask(d,early,families(d))
    studies=meta['selection']['studies']
    log('inputs',studies,len(entries),eligibility['admissible'])
    with threadpool_limits(limits=1,user_api='blas'):
        devices={}
        for s in studies:
            devices[s]=campaign(d,root,s,entries,choices['all'],early,threads)
            gc.collect()
        marker=root/'registered.json'
        record(marker,dict(design=eligibility,releases={s:x.record for s,x in devices.items()},
               study=sha(Path(__file__)),target=FROZEN,method=ROLE,job=os.environ['PBS_JOBID'],release=os.environ['REL']))
        log('sealed',sha(marker))
        bank=evaluate_bank(d,FUTURE)
        grades={}
        for label,model in devices.items():
            metrics=report0(model,model.entries,bank,threads)
            grades[label]=seal(root/(label+'.json.gz'),dict(metrics=metrics,signatures=sha(marker),study=model.record))
            log('graded',label,grades[label],{k:round(v['map10'],7)for k,v in metrics['table'].items()})
            del metrics
            gc.collect()
    receipt=root/'receipt.json'
    record(receipt,dict(registered=sha(marker),signed=grades,source=sha(Path(__file__)),
             calibration=END,assessment=FUTURE,release=os.environ['REL'],job=os.environ['PBS_JOBID']))
    log('complete',sha(receipt))
if __name__=='__main__':main()
