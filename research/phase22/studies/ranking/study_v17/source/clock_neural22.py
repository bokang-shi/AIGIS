"""Audit calendar-trained raw networks against matched chemical and target controls.

All primary network predictions have already been made for the entire
target catalogue. The same 31,224 unsigned addresses were projected only
after the scored full-tensor digest was sealed. Measured pair assessment
and restricted-list retrieval answer different questions.
"""
from surface_compare22 import *
TRACES={
    'rkFlowC':'3abb381ce9bbcbc7d0c7581154af5693bbf3623ebd0eb0fd2b00cdfd887fb592',
    'rkFlowD':'3db2f4eee4c0a335809e502f5fa557364f9c1014a40d8170c99cae349ee87e3e',
    'rkFlowE':'c885607cdac8da0ae4af8a8c2c47788c9500d4ba95cdfb5033ca7b564773b92a',
    'rkGraphB':'37bb38fa75921f44757ce21edf04ff3d336d4c24959d51329cf0a8a6c61658ba',
    'rkGraphC':'54d3b42a88e05ff86ec5f75258ed777f50f8f15cddf231495d962f4b0ea1edfa',
    'rkGraphD':'443fb2207f205b1deb91508591737ec0535ecacb09b5b93973b6b268caad99ed'}

UNSIGNED='b5e1e08c5644c21125402e85739d178590a2d63880206d7dc9493fce9c675aa1'
INPUT_PRIOR='d140d67d46f4042eec5c113c751155cecd85c74993ec89d6e4975736846972de'
def collect(d):
    records={};arrays={}
    approved=Path(os.environ['XXII'])/'inputs/ranking'
    index=data(approved/'unsigned.npz',UNSIGNED,['gaps'])['gaps'].astype('i8').cumsum()
    x,t=np.divmod(index,2637)
    row=np.searchsorted(d.q,x);col=np.searchsorted(d.axis,t)
    EQ(d.q[row],x);EQ(d.axis[col],t)
    assert len(row)==31224
    prior=data(approved/'lists.npz',INPUT_PRIOR,['q','axis','target'])
    EQ(prior['q'],d.q);EQ(prior['axis'],d.axis)
    base=np.searchsorted(d.axis,prior['target']).astype('i2')
    EQ(d.axis[base],prior['target'])
    for study,h in TRACES.items():
        home,_=folder(study)
        completion=home/'complete.json';assert sha(completion)==h
        history=json.loads(completion.read_bytes())
        for name,signed in history['outputs'].items():
            p=home/name
            m=p/'forecast.json';assert sha(m)==signed
            v=json.loads(m.read_bytes())
            assert v['inputs']==INPUT_PRIOR and v['assay']==UNSIGNED and v['addresses']==digest(index)
            assert v['controls']==digest(prior['target'])
            seal0=p/'sealed.json';assert sha(seal0)==v['model']==history['receipts'][name]
            card=json.loads(seal0.read_bytes())
            assert card['weights']==sha(p/'network.pt')
            training=card['conditions'];policy=training['model']
            for k,h0 in training['files'].items():assert h0==sha(Path(__file__).with_name(k))
            assert card['release']==history['release']
            assert policy['last']<=END and policy['name']==name and policy['epochs']==12
            assert training['choice']=='final epoch EMA'and training['objective']=='first-year outcomes only'
            assert v['issued']['model']==v['model']
            z=data(p/'final.npz',v['archive'],v['tables'])
            for k,a in z.items():assert digest(a)==v['tables'][k]
            EQ(z['q'],d.q);EQ(z['axis'],d.axis)
            order=np.searchsorted(d.axis,z['order']).astype('i2')
            EQ(d.axis[order],z['order'])
            assert digest(order.astype('i4'))==v['issued']['nominees']
            assert np.all(np.diff(np.sort(order,axis=2),axis=2)>0)
            assert z['assays'].shape==(len(row),5)
            assert np.isfinite(z['controls']).all()and np.isfinite(z['assays']).all()
            arrays[name]=NS(assays=z['assays'].astype('f8'),
               controls=z['controls'].astype('f'),orders=dict(zip(v['heads'],np.moveaxis(order,1,0))))
            records[name]=dict(model=card['weights'],header=v['model'],stored=v['archive'],source=history['study'],
                receipt=signed,procedure=policy,steps=training['steps'],colors=training['receptors'],
                layers=card['parameters'],clock=policy['last'],hold=v['diagnostics'],device=card['hardware'],
                application=study,run=card['job'],revision=card['release'],dense=v['issued']['scored'])
    assert len(arrays)==12
    return NS(records=records,arrays=arrays,row=row,col=col,base=base)
def paired_all(bank,data0):
    rows,targets=np.nonzero(bank.labels)
    EQ(rows,data0.row);EQ(targets,data0.col)
    points={};tables={};heads={};ranked={}
    for name,u in data0.arrays.items():
        survey,activity,sign,response,rank=u.assays.T
        forecast=dict(positive=activity,sign=sign,assay=survey,concentration=response,lead=rank,
                  blend=sign+.35*response,emphasis=sign+.60*response,weighted=sign+.28*response+.24*activity)
        trial={}
        for k,v in forecast.items():
            a=np.zeros(bank.labels.shape,'f')
            a[rows,targets]=v
            local,report=full_pairs(bank,{k:a})
            trial[k]=local[k];del a
            heads.setdefault(name,{})[k]=report[k]
        ranked[name]=trial
        slates={k:score(bank,a)for k,a in u.orders.items()}
        points[name]=slates
        tables[name]={k:values(bank,v)for k,v in slates.items()}
    return NS(accuracy=points,raw=ranked,levels=tables,preference=heads)
def contrasts(bank,raw,threads):
    controls=[('off','calendar'),('swap','calendar'),('burden','calendar'),('historical_off','historical'),
       ('historical','calendar'),('network_off','network'),('network_shuffle','network'),('private','network'),
       ('private_held','network_held'),('network_held','network'),('calendar','network')]
    retrieval={};signals={}
    for a,b in controls:
        key=a+'__'+b
        retrieval[key]={}
        for kind in ('combined','active','likelihood','dose'):
            retrieval[key][kind]=difference(bank,raw.accuracy[a][kind],raw.accuracy[b][kind],kind=='combined')
        signals[key]={}
        for scope,mask in [('all',bank.mixed)]+[(k,v&bank.mixed)for k,v in bank.strata.items()if k!='mixed']:
            metrics={}
            for topic in ('sign','concentration','positive','blend'):
                metrics[topic]=group_paired(raw.raw[a][topic],raw.raw[b][topic],bank,mask)
            signals[key][scope]=metrics
    targets=['__'.join(z)for z in controls]
    scores={k:x['combined']for k,x in raw.accuracy.items()}
    bootstrap=draws(bank,bank.clusters['chemistry'],targets,scores,threads,4096)
    substituted={k:dict(v,choice=raw.raw[k]['sign'])for k,v in scores.items()}
    diagnosed=draws(bank,bank.clusters['chemistry'],targets,substituted,threads,4096)
    return dict(retrieval=retrieval,measured=signals,regular=bootstrap,conditional=diagnosed)
def register_network_forecasts(data0,root,d):
    # The historical control orders were supplied as addresses. They
    # may be stronger than any chronological stand-alone model. Test
    # whether new receptor utility nevertheless helps fixed-list tails.
    orders={}
    row=np.arange(len(d.q))[:,None]
    discounts=np.log1p(np.arange(10))[None,:]
    for k,branch in enumerate(('ind','joint')):
        base=data0.base[:,k]
        orders[branch+'_base']=base
        rows=('calendar','off','swap','historical','burden')if k==0 else (
                'network','network_off','network_shuffle','private','network_held')
        for name in rows:
            table=data0.arrays[name].controls[:,k].astype('f8')
            assert table.shape==(len(base),10,5)
            obs,act,signal,dose,rank=np.moveaxis(table,-1,0)
            risk=log_expit(obs)+log_expit(-signal)
            positive=log_expit(obs)+log_expit(signal)
            calibrated=np.logaddexp(positive,log_expit(act))-np.log(2.)
            vectors=dict(rerank=.44*calibrated+.20*rank+.36*log_expit(signal)-.4*expit(risk)-2.0*discounts,
                 dose=.50*log_expit(signal+.40*dose)+.20*act+.30*positive-1.5*discounts)
            for mode,v in vectors.items():
                move=np.argsort(-v[:,3:],axis=1,kind='stable')+3
                orders[branch+'_'+name+'_'+mode]=np.column_stack([base[:,:3],base[row,move]]).astype('i2')
    path=root/'ordered.npz'
    atomic(path,lambda s:np.savez_compressed(s,q=d.q,axis=d.axis,**orders))
    doc=root/'locked.json'
    record(doc,dict(primary=INPUT_PRIOR,orders={k:digest(v)for k,v in orders.items()},applied=data0.records,
        unsigned=UNSIGNED,sources=TRACES,observations=0,output=sha(path),program=sha(Path(__file__))))
    return orders,sha(doc)
def main():
    root,temp=folder(os.environ['UNIT'])
    root.mkdir(exist_ok=True,parents=True)
    threads=int(os.environ['THREADS']);torch.set_num_threads(1)
    d=registered()
    x=collect(d)
    orders,locked=register_network_forecasts(x,root,d)
    log('verified',len(x.records),len(orders),locked)
    bank=evaluate_bank(d,FUTURE)
    b=reopen_rows(d);groups=novelty(d,b,FUTURE,bank)
    del b
    with threadpool_limits(limits=1,user_api='blas'):
        assessed=paired_all(bank,x)
        details=contrasts(bank,assessed,min(12,threads))
        shifts={k:score(bank,v)for k,v in orders.items()}
        select={}
        for key,v in shifts.items():
            control=key.split('_',1)[0]+'_base'
            if key==control:continue
            before=shifts[control]
            for metric in ('hit1','a1','w1','a3','w3','a10','w10','recall10'):
                EQ(v[metric],before[metric])
            select[key]=difference(bank,before,v,False)['all']
        for name,table in assessed.levels.items():
            log('network',name,*[round(table[k]['map10'],6)for k in ('combined','active')],
               round(assessed.preference[name]['sign']['macro'],6),round(assessed.preference[name]['blend']['macro'],6))
    doc=dict(records=x.records,admitted=locked,library=LATER,cohort=groups,tables=assessed.levels,choices=assessed.preference,
        matched=details,conditional={k:values(bank,v)for k,v in shifts.items()},placement=select,implementation=sha(Path(__file__)),
        source=TRACES,release=os.environ['REL'],job=os.environ['PBS_JOBID'])
    path=root/'readout.json.gz';h=seal(path,doc)
    log('complete',h,path.stat().st_size)
if __name__=='__main__':main()
