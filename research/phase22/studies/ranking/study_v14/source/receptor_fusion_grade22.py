"""Fixed-candidate cohort ensembles and risk-aware list updates.

Each change uses the candidate heads trained on the other roles. The
prior orders retain their original development selection. These reports
are exploratory and do not independently validate a selected policy.
"""
from receptor_lab22 import *
from receptor_tournament22 import challenge
def learned(d,mode,prefix,role,ids):
    methods=['active','weak','assay','sign','utility','order','select']
    box={};proof={}
    for k in range(4):
        job=prefix+str(k)
        home,_=folder(job)
        header=home/'assembled.json';card=json.loads(header.read_bytes())
        assert card['hold']==k and card['held_signs']==0
        assert card['code']==sha(Path(__file__).with_name('receptor_fusion22.py'if prefix.startswith('rkFusion')else'receptor_set22.py'))
        proof[job]=sha(header)
        config=card['actions'][mode]
        root=home/mode
        path=root/'protocol.json';assert sha(path)==config['protocol']
        meta=json.loads(path.read_bytes())
        if prefix.startswith('rkFusion'):
            assert meta['base']==sha(Path(__file__).with_name('receptor_set22.py'))
            assert meta['code']==sha(Path(__file__).resolve().with_name('receptor_fusion22.py'))
        assert meta['role']==k and meta['held_signs']==0 and meta['heads']==methods
        assert meta['test']==digest(d.q[role==k].astype('i8'))and meta['training']==digest(d.q[role!=k].astype('i8'))
        for step,h in config['traces'].items():
            card=root/('e'+step+'.json');assert sha(card)==h
            memo=json.loads(card.read_bytes())
            assert memo['procedure']==config['protocol']and memo['permutation']<.001 and memo['singleton']<.001
            assert sha(card.with_suffix('.pt'))==memo['model']
            pred=data(card.with_suffix('.npz'),memo['payload'],memo['fields'])
            for key,v in pred.items():assert digest(v)==memo['fields'][key]
            EQ(pred['q'],d.q[role==k]);EQ(pred['axis'],d.axis);EQ(pred['ids'],d.axis[ids[role==k]])
            if step not in box:box[step]=np.full((*ids.shape,len(methods)),np.nan,'f')
            box[step][role==k]=pred['predictions']
    assert all(np.isfinite(v).all()for v in box.values())
    return {k:NS(**dict(zip(methods,np.moveaxis(v,2,0))))for k,v in box.items()},proof

def towers(d,mode,r,roles):
    data0={};history={}
    for prefix in ('rkSetA','rkFusionA'):
        outputs,proof=learned(d,mode,prefix,roles,r.ids);history.update(proof)
        ordered=[outputs[key]for key in sorted(outputs,key=int)]
        assert len(ordered)>=3
        data0[prefix]=pool(ordered[-2:])
        data0[prefix+'_early']=pool(ordered[:2])
    return data0,history

def confidence(v,entry,pair):
    ids=v.ids
    r=np.arange(len(entry));i=r[:,None]
    scores0,a=merit(v)
    match=entry[:,:,None]==ids[:,None,:]
    present=match.any(2);eligible=~match.any(1)
    loc=match.argmax(2);where=match.argmax(1)
    def assign(z):
        return z[i,loc]
    # A pair-specific term discounts an apparent improvement if the
    # specialist disagrees with displacing the incumbent at this slot.
    marginal=assign(a.utility)
    cost=assign(a.weak)
    missing=(a.sign>.40)&(a.utility>.015)
    for penalty in (.22,.93,2.8):
        net=a.utility-penalty*a.weak
        best=np.where(eligible&missing,net,-np.inf).argmax(1)
        for lock in (1,3):
            score=assign(net)+.001/np.arange(1,11)
            place=np.where(present[:,lock:],score[:,lock:],np.inf).argmin(1)+lock
            old=loc[r,place]
            difference=net[r,best]-net[r,old]
            contrast=a.utility[r,best]-a.utility[r,old]
            risk=a.weak[r,best]-a.weak[r,old]
            relevant=eligible[r,best]&missing[r,best]&present[r,place]
            direct=(pair.adv[r,best,old]>0.)&(pair.rank[r,best,old]>0.)
            strict=direct&(pair.avoid[r,best,old]>0.)
            for method,allowed in [
                ('broad',(contrast>.018)&(risk<.020)),
                ('protected',(contrast>.006)&(risk<=0.)),
                ('expert',direct&(contrast>.005)&(risk<.018)),
                ('deduct',strict&(risk<-.018)&(contrast>-.003))]:
                use=relevant&allowed&(difference>.018)
                out=entry.copy()
                out[r[use],place[use]]=ids[r[use],best[use]]
                yield f'{method}_{round(100*penalty)}_{lock}',out
    # A second adapter for weak-admission control: admitted replacements
    # must have a credible positive signal. Abstention leaves every slot.
    for riskgap in (.012,.055,.16):
        score=(a.utility-.82*a.weak+.00*v.ordinal)
        selected=eligible&(a.utility>.008)&(a.weak<.04)&(a.sign>.60)
        reps=np.argsort(-np.where(selected,score,-np.inf),axis=1,kind='stable')[:,:2]
        risk=cost-marginal
        replace=np.argsort(-np.where(present,risk,-np.inf)[:,3:],axis=1,kind='stable')[:,:2]+3
        for loss in (0.,.005,.02):
            out=entry.copy()
            for j in range(2):
                next0=reps[:,j];slot=replace[:,j]
                ok=selected[r,next0]&present[r,slot]
                ok&=(cost[r,slot]-a.weak[r,next0]>riskgap)
                ok&=(a.utility[r,next0]-marginal[r,slot]>-loss)
                out[r[ok],slot[ok]]=ids[r[ok],next0[ok]]
            yield f'weak_{round(1000*riskgap)}_{round(loss*1000)}',out

def redirect(v,entry,system,rate):
    row=np.arange(len(entry))[:,None]
    join=entry[:,:,None]==v.ids[:,None,:]
    positions=join.any(2);idx=join.argmax(2)
    fields,a=merit(v)
    weights={
        'recovery':np.log(.001+a.utility),
        'order':fields['fused'],
        'select':.55*fields['fused']+.45*fields['contrast']+np.log(.2+a.sign)-.8*a.weak,
        'protected':np.log(.006+a.utility)-2.9*a.weak+.40*np.log(.08+a.sign),
        'exclusion':np.log(.013+a.utility)-8.*a.weak+.32*np.log(.02+a.sign)}
    utility=weights[system]
    value=rate*utility[row,idx]-np.log1p(np.arange(10))
    anchor=1
    order=anchor+np.argsort(-np.where(positions,value,-np.inf)[:,anchor:],axis=1,kind='stable')
    slots=positions[:,anchor:].cumsum(1)-1
    translated=entry[row,np.take_along_axis(order,slots.clip(min=0),axis=1)]
    out=entry.copy()
    out[:,anchor:]=np.where(positions[:,anchor:],translated,entry[:,anchor:])
    return out

def candidates(d,mode,entry,v,roles,pair):
    nets,proof=towers(d,mode,v,roles)
    ensembles=dict(single=integrate(v,nets['rkFusionA'],1.),
       mixture=integrate(v,nets['rkFusionA'],.29),
       mixed=integrate(v,pool([nets['rkSetA'],nets['rkFusionA']]),.35),
       tempered=integrate(v,pool(list(nets.values())),.36),
       prior=integrate(v,nets['rkSetA'],.25))
    outcomes={'initial':entry}
    def remember(name,order):
        assert name not in outcomes and order.shape==entry.shape
        assert np.all((order>=0)&(order<S))and np.all(np.diff(np.sort(order,axis=1),axis=1)>0)
        outcomes[name]=order.astype('i2')
    for name,m in ensembles.items():
        prefix=name+'_'
        admitted={}
        for key,order in policies0(m,entry):
            if key.startswith(('pure_','order_','promote_','several_','admit_','challenge_')):
                remember(prefix+key,order)
            if key in ('promote_100','admit_100_3_45','several_100_4'):admitted[key]=order
        for key,order in confidence(m,entry,pair):
            remember(prefix+key,order)
            if key in ('broad_93_3','expert_93_3','protected_93_3','weak_55_5'):admitted[key]=order
        for key,order in admitted.items():
            for style in ('recovery','order','select','protected','exclusion'):
                remember('compose_'+prefix+key+'_'+style,redirect(m,order,style,.30))
        log('proposed',mode,name,len(outcomes))
    return outcomes,proof
def run():
    p=argparse.ArgumentParser()
    p.add_argument('--ind',default='rkExchangeA');p.add_argument('--joint',default='rkExchangeB')
    cfg=p.parse_args()
    torch.set_num_threads(1)
    d=registered();reference,fold=anchors(d)
    home,temp=folder(os.environ['UNIT'])
    for root in (home,temp):root.mkdir(exist_ok=True,parents=True)
    proofs={};records={};threads=int(os.environ['THREADS'])
    for mode,old in [('ind','rkStitchC'),('joint','rkStitchD')]:
        entry=reference[mode]
        estimates=scores(d,mode,old,fold)
        site=getattr(cfg,mode)
        exchange=challenge(d,site,mode,fold,estimates.ids)
        policies,proof=candidates(d,mode,entry,estimates,fold,exchange)
        file0=temp/(mode+'.npz')
        atomic(file0,lambda f:np.savez_compressed(f,**{k:v.astype('i2')^entry.astype('i2')for k,v in policies.items()}))
        note=home/(mode+'.json')
        record(note,dict(models=proof,ledger=exchange.proof,source=site,unary=estimates.record,baseline=REISSUED,
             targets=sha(file0),labels=0,candidates=digest(estimates.ids),query=digest(d.q),order=digest(entry),
             slates={k:digest(v)for k,v in policies.items()}))
        proofs[mode]=sha(note)
        log('prepared',mode,len(policies),proofs[mode])
        del policies,exchange,estimates
    bank=evaluate_bank(d,FUTURE);EQ(bank.clusters['library'],fold)
    for mode in ('ind','joint'):
        path=home/(mode+'.json');assert sha(path)==proofs[mode]
        meta=json.loads(path.read_bytes());src=meta['slates']
        entry=reference[mode]
        packed=data(temp/(mode+'.npz'),meta['targets'],src)
        policies={k:v^entry.astype('i2')for k,v in packed.items()};del packed
        policies['initial']=entry
        for key,matrix in policies.items():assert digest(matrix)==src[key]
        result=evaluate(d,mode,entry,bank,policies,dict(current=entry),threads)
        picked=set(result['selected'].values())|{'initial'}
        chosen=home/(mode+'_selected.npz')
        atomic(chosen,lambda f:np.savez_compressed(f,**{k:d.axis[policies[k]]for k in picked},axis=d.axis,q=d.q))
        records[mode]=dict(**result,order=proofs[mode],registration=meta,selected_file=sha(chosen))
        del policies
    study=dict(arms=records,leader=REISSUED,label=LATER,release=os.environ['REL'],job=os.environ['PBS_JOBID'],
      modules={k:sha(Path(__file__).with_name(k))for k in ('receptor_contest22.py','receptor_tournament22.py',
        'receptor_lab22.py','receptor_assess22.py','receptor_course22.py','receptor_fusion22.py','receptor_fusion_grade22.py','receptor_set22.py','corroborate_read22.py')})
    out=home/'readout.json.gz'
    atomic(out,lambda f:f.write(gzip.compress(json.dumps(study,default=native,sort_keys=True,allow_nan=False).encode(),mtime=0)))
    log('complete',sha(out),out.stat().st_size)
def evaluate(d,mode,entry,bank,policies,initial,threads):
    ref=score(bank,entry);base=values(bank,ref)
    assert abs(base['map10']-(.7743240 if mode=='ind'else .8298046))<1.e-6
    ceiling={name:nominate(bank,v)for name,v in initial.items()}
    def report(key):
        return compare(bank,entry,ref,policies[key],base,mode)
    with ThreadPoolExecutor(max_workers=min(threads,12))as pool0:
        results=dict(zip(policies,pool0.map(report,list(policies))))
    selected={}
    by=lambda s:results[s]['total']
    pick=lambda s:results[s]['changes']
    for family in ['single','mixture','mixed','tempered','prior','compose']:
        selected0=[k for k in results if k.startswith(family)]
        if not selected0:continue
        for tag,valid in [('headline',lambda x:True),('challenge',lambda x:by(x)['leaders']>0),
            ('admit',lambda x:by(x)['new']>0 and not by(x)['leaders']),
            ('active',lambda x:pick(x)['a10']>0 and pick(x)['w10']<=0 and pick(x)['w1']<=0),
            ('pure',lambda x:'pure_'in x),('balanced',lambda x:pick(x)['a3']>=0 and pick(x)['w3']<=0 and pick(x)['a10']>=0 and pick(x)['w10']<=0 and by(x)['choice']>=base['choice']),('cost',lambda x:pick(x)['w3']<0 and pick(x)['a3']>=0)]:
            choices=[k for k in selected0 if valid(k)]
            if not choices:continue
            best=max(choices,key=lambda k:by(k)['map10'])
            selected[family+'_'+tag]=best
            log(mode,family,tag,best,round(by(best)['all_map10'],7),*[pick(best)[x]for x in ('a1','w1','a10','w10')])
    focus={k:score(bank,policies[k])for k in set(selected.values())}
    focus['initial']=ref
    pairs=['initial__'+key for key in sorted(focus)if key!='initial']
    resample=draws(bank,bank.clusters['chemistry'],pairs,focus,threads,4096)
    return dict(initial=base,universe=ceiling,summary=results,selected=selected,bootstrap=resample)

if __name__=='__main__':run()
