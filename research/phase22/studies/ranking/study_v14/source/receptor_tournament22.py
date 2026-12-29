"""Evaluate pairwise replacement against the previously committed orders.

All pair scores are computed before opening any benchmark order or outcomes.
Unsigned opponents can replace existing nominations only by winning a direct
contest. Uncovered slots are left unchanged. Relative-risk estimates and
Markov aggregation have separate policies, so each effect is identifiable.
"""
from receptor_lab22 import *
from dataclasses import dataclass
from scipy.special import softmax
def challenge(d,name,mode,roles,ids):
    root,_=folder(name)
    p=root/'ledger.json';a=json.loads(p.read_bytes())
    assert a['database']==LATER and a['origin']==ARCHIVE
    assert a['parameters']['mode']==mode and a['predecessors']==fingerprints()
    assert a['algorithm']==sha(Path(__file__).with_name('receptor_set22.py'))
    assert a['source']==sha(Path(__file__).with_name('receptor_contest22.py'))
    result={}
    for k in range(4):
        group=roles==k
        home=root/(mode+str(k));note=home/'paired.json';assert sha(note)==a['steps'][str(k)]
        b=json.loads(note.read_bytes())
        info=home/'protocol.json';assert sha(info)==b['protocol']
        x=json.loads(info.read_bytes())
        assert x['held']==digest(d.q[group].astype('i8'))and x['train']==digest(d.q[~group].astype('i8'))
        assert x['omitted_signs']==0 and x['hold']==k and x['mode']==mode
        assert x['program']==a['source']and x['bank']==a['registration']
        for key,h in b['models'].items():
            record=home/(key+'.json')
            assert sha(record)==h
            detail=json.loads(record.read_bytes())
            assert sha(home/(key+'.txt.gz'))==detail['model']and detail['design']==b['protocol']
        packet=data(home/'paired.npz',b['forecast'],b['keys'])
        for key,u in packet.items():assert digest(u)==b['keys'][key]
        EQ(packet.pop('q'),d.q[group]);EQ(packet.pop('axis'),d.axis)
        EQ(packet.pop('ids'),d.axis[ids[group]])
        for key,u in packet.items():
            if key not in result:result[key]=np.full((len(roles),u.shape[1]),np.nan,'f')
            result[key][group]=u
    assert all(np.isfinite(v).all()for v in result.values())
    i,j=np.triu_indices(32,1)
    def matrix(v):
        z=np.zeros((*ids.shape,32),'f')
        z[:,i,j]=v;z[:,j,i]=-v
        return z
    return NS(adv=matrix(result['gain']),rank=matrix(result['displace']),avoid=matrix(result['avoid']),
        voters=result['voters'],proof=sha(p))
def rate(pair,prior):
    """Agreement of directly estimated dominance and equilibrium flow."""
    initial=prior/prior.sum(1,keepdims=True).clip(min=1.e-5)
    state=initial
    prop=expit(pair)
    # Damped, opponent-weighted random walk. At each step an opponent
    # is sampled with the initial proposal probabilities. Failed contests
    # leave the particle on its existing target.
    transition=prop*initial[:,:,None]
    self_prob=1.-transition.sum(1)
    assert self_prob.min()>-.0001
    for step in range(11):
        state=.105*initial+.895*(np.einsum('ijk,ik->ij',transition,state)+state*self_prob)
    assert np.abs(state.sum(1)-1.).max()<.0003 and state.min()>=0
    return np.log(state.clip(min=1.e-7))
def proposals(entry,table,pair):
    n=len(entry)
    key,post=merit(table)
    i=np.arange(n);row=i[:,None];outer=i[:,None,None];slot=np.arange(10)
    ids=table.ids
    matches=entry[:,:,None]==ids[:,None,:]
    known=matches.any(2);covered=matches.any(1)
    offered=matches.argmax(2)
    position=np.where(covered,matches.argmax(1),10)
    original=np.where(covered,1./np.maximum(1,position+1),0.).astype('f')
    preferences=.55*softmax(key['fused'],axis=1)+.45*post.utility
    prior=.44*preferences+.225*pair.voters+.335*original+.0008
    prior=prior.astype('f')
    frontier=.71*pair.rank+.29*pair.avoid+2.6*pair.adv
    xx=rate(pair.rank,prior)
    zz=rate(frontier,prior)
    r0=pair.rank.mean(2)
    h0=pair.avoid.mean(2)
    expectation=np.einsum('ijk,ik->ij',pair.adv,prior)/prior.sum(1,keepdims=True)
    consensus=.45*r0+.18*h0+.37*key['fused']
    policies=dict(candidate=r0,conditional=r0+.30*h0,consistent=consensus,gain=expectation*8.,
        flow=xx,market=zz,combined=.35*consensus+.65*zz)
    def cast(v,fallback=0.):
        return np.where(known,v[row,offered],fallback)
    def reorder(v,first):
        table0=np.argsort(-np.where(known,v,-np.inf)[:,first:],axis=1,kind='stable')+first
        loc=known[:,first:].cumsum(1)-1
        picks=entry[row,np.take_along_axis(table0,loc.clip(min=0),axis=1)]
        result=entry.copy()
        result[:,first:]=np.where(known[:,first:],picks,entry[:,first:])
        return result
    for tag,s in policies.items():
        yield 'equilibrium_pure_'+tag,ids[row,np.argsort(-s,axis=1,kind='stable')[:,:10]]
        for lock in (0,1,3):
            for strength in (.16,.42,.84):
                rank=cast(s)*strength-np.log1p(slot[None,:])
                yield f'equilibrium_{tag}_{lock}_{round(strength*100)}',reorder(rank,lock)
    # Learn whether to challenge the submitted leader, taking the pair
    # direction literally and requiring both candidates to be scored.
    anchor=offered[:,0]
    valid=(position>0)&known[:,:1]
    def margin(x):return x[row,np.arange(32)[None,:],anchor[:,None]]
    saved=margin(pair.adv);rescue=margin(pair.rank);avoid=margin(pair.avoid)
    def gap(u):return u-u[row,anchor[:,None]]
    better=gap(post.utility);risk=gap(post.weak)
    def replace(chosen,apply):
        loc=position[i,chosen]
        move=apply[:,None]&(slot[None,:]>0)&(slot[None,:]<=loc[:,None])
        out=entry.copy();out[:,1:]=np.where(move[:,1:],entry[:,:9],entry[:,1:])
        out[apply,0]=ids[i[apply],chosen[apply]]
        return out
    methods=dict(saved=(saved,rescue>.4),challenge=(.5*saved+.5*better,rescue>0),
        balanced=(saved-.5*risk,(avoid>0)&(rescue>.6)&(gap(post.sign)>0)),
        agreement=(saved,(rescue>.8)&(better>0)&(gap(key['fused'])>0)&(risk<.04)),
        preference=(rescue*.125,(saved>.04)&(gap(zz)>.05)),
        shield=(saved,(rescue>1.)&(avoid>.4)&(gap(table.active)>0)&(risk<.006)))
    for family,(bid,permit)in methods.items():
        choice=np.where(permit&valid,bid,-np.inf).argmax(1)
        level=bid[i,choice]
        for bound in (.055,.135,.28,.42):
            allow=permit[i,choice]&valid[i,choice]&(level>bound)
            yield f'leader_{family}_{round(1000*bound)}',replace(choice,allow)
    # Choose a newcomer and a displaced target jointly. Capacity
    # remains ten. There is no penalty for an unknown assay outcome.
    def comparison(x):
        return x[outer,np.arange(32)[None,:,None],offered[:,None,:]]
    adv=comparison(pair.adv);rank=comparison(pair.rank);safe=comparison(pair.avoid)
    direct=post.utility[:,:,None]-cast(post.utility)[:,None,:]
    weak=post.weak[:,:,None]-cast(post.weak)[:,None,:]
    signed=post.sign[:,:,None]-cast(post.sign)[:,None,:]
    contention=(~covered[:,:,None])&known[:,None,:]
    total=policies['combined'][:,:,None]-cast(policies['combined'])[:,None,:]
    prior0=key['fused'][:,:,None]-cast(key['fused'])[:,None,:]
    ballots=dict(adv=(adv,rank>.55),value=(.62*adv+.38*direct,(rank>.2)&(post.utility[:,:,None]>.02)),
        quiet=(adv-.65*weak,(safe>0)&(rank>.45)&(weak<.006)&(signed>0.)),
        floor=(adv,(rank>.7)&(safe>.1)&(total>0.)&(prior0>0.)&(weak<0.)&(direct>.003)),
        grade=(.5*direct+.5*adv-.45*weak,(signed>0.)&(rank>.65)&(safe>.1)&(adv>0.)&(total>-.6)))
    for family,(bid,condition)in ballots.items():
        for lock in (3,6):
            elig=contention&condition&(slot[None,None,:]>=lock)
            delta=np.where(elig,bid+.00012*slot[None,None,:],-np.inf)
            a,b=np.divmod(delta.reshape(n,-1).argmax(1),10)
            for limit in (.01,.04,.095,.17):
                allow=elig[i,a,b]&(bid[i,a,b]>limit)
                out=entry.copy()
                out[i[allow],b[allow]]=ids[i[allow],a[allow]]
                yield f'admission_{family}_{lock}_{round(1000*limit)}',out
    # Admit and reorder in one operation. Fixed-point anchors have an
    # explicit cost for being displaced. Uncovered slots retain identity.
    for model,v in [('flow',zz),('consensus',consensus),('merged',policies['combined'])]:
        for lock in (0,1,3):
            for beta in (.33,.60):
                for charge in (.65,1.40):
                    allowed=position>=lock
                    score0=beta*v-np.log1p(position)-charge*(~covered)
                    choice=np.argsort(-np.where(allowed,score0,-np.inf),axis=1,kind='stable')
                    counter=(known&(slot[None,:]>=lock)).cumsum(1)-1
                    out=entry.copy();use=known&(slot[None,:]>=lock)
                    out[use]=ids[row,np.take_along_axis(choice,counter.clip(min=0),axis=1)][use]
                    tag=f'integrated_{model}_{lock}_{round(beta*100)}_{round(charge*100)}'
                    yield tag,out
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
        policies={'initial':entry}
        for tag,new in proposals(entry,estimates,exchange):
            assert tag not in policies and new.shape==entry.shape
            assert np.all((new>=0)&(new<S))
            assert(np.diff(np.sort(new,axis=1),axis=1)>0).all()
            policies[tag]=new.astype('i2')
        file0=temp/(mode+'.npz')
        atomic(file0,lambda f:np.savez_compressed(f,**{k:v.astype('i2')^entry.astype('i2')for k,v in policies.items()}))
        note=home/(mode+'.json')
        record(note,dict(ledger=exchange.proof,source=site,unary=estimates.record,baseline=REISSUED,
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
        'receptor_lab22.py','receptor_assess22.py','receptor_course22.py')})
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
    for family in ['equilibrium','leader','admission','integrated']:
        selected0=[k for k in results if k.startswith(family)]
        if not selected0:continue
        for tag,valid in [('headline',lambda x:True),('challenge',lambda x:by(x)['leaders']>0),
            ('admit',lambda x:by(x)['new']>0 and not by(x)['leaders']),
            ('active',lambda x:pick(x)['a10']>0 and pick(x)['w10']<=0 and pick(x)['w1']<=0),
            ('pure',lambda x:'pure_'in x),('cost',lambda x:pick(x)['w3']<0 and pick(x)['a3']>=0)]:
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
