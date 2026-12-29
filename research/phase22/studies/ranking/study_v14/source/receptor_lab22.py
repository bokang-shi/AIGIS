"""Post-seal development readout of natural and learned candidate extension.

The underlying assay heads are already fixed. This module evaluates archived
calibration alone, contextual attention, and explicit pairwise challenges.
Forward and backward admission are measured separately at fixed budgets.
"""
from receptor_assess22 import *
from concurrent.futures import ThreadPoolExecutor
import gc,gzip
from corroborate_read22 import issue as policies0,scores as merit
from receptor_merge22 import proof as fingerprints
from receptor_course22 import draws
from scipy.special import expit,log_expit
BASELINE={'ind':.7795250941,'joint':.8245255680}
ARCHIVE='69200b4fc83499fc3dea0a5e3d34fc36b659a83e2f0e3b0e688d1d3be6dc0841'
def scores(d,mode,label,role):
    root,_=folder(label)
    tag=root/'run.json';card=json.loads(tag.read_bytes())
    assert card['database']==LATER and card['input']==ARCHIVE
    config=card['parameters']
    assert config['mode']==mode and config['material']=='rkPanelA'
    for k,h in card['basis'].items():assert sha(Path(__file__).with_name(k))==h
    if label.startswith('rkStitch'):
        assert card['new']['old']==fingerprints()
        assert card['source']==fingerprints()['receptor_merge22.py']
    else:assert card['source']==fingerprints()['corroborate_fit22.py']
    blocks=[]
    for k in range(4):
        issue=root/(mode+str(k)+'_'+config['recipe'])
        proof=issue/'scores.json'
        assert sha(proof)==card['scores'][str(k)]
        header=json.loads(proof.read_bytes())
        plans=issue/'inputs.json';assert sha(plans)==header['inputs']
        x=json.loads(plans.read_bytes());assert x['k']==k and x['held_labels']==0 and x['mode']==mode
        assert x['held']==digest(d.q[role==k].astype('i8'))and x['train']==digest(d.q[role!=k].astype('i8'))
        raw=data(issue/'predictions.npz',header['forecast'],header['digests'])
        for field,h in header['digests'].items():assert digest(raw[field])==h
        for key,h in header['files'].items():
            p=issue/(key+'.json')
            assert sha(p)==h
            weight=json.loads(p.read_bytes())
            assert weight['input']==header['inputs']and sha(issue/(key+'.txt.gz'))==weight['model']
        EQ(raw['q'],d.q[role==k]);EQ(raw.pop('axis'),d.axis)
        blocks.append(raw)
    forecast={k:np.concatenate([b[k]for b in blocks])for k in blocks[0]}
    order=np.argsort(forecast['q']);forecast={k:v[order]for k,v in forecast.items()}
    EQ(forecast['q'],d.q)
    ids=forecast['ids']
    forecast['ids']=np.searchsorted(d.axis,ids)
    EQ(d.axis[forecast['ids']],ids)
    return NS(**forecast,mode=mode,record=sha(tag))
def learned(d,mode,prefix,role,ids):
    methods=['active','weak','assay','sign','utility','order','select']
    box={};proof={}
    for k in range(4):
        job=prefix+str(k)
        home,_=folder(job)
        header=home/'assembled.json';card=json.loads(header.read_bytes())
        assert card['hold']==k and card['held_signs']==0
        assert card['code']==sha(Path(__file__).with_name('receptor_set22.py'))
        proof[job]=sha(header)
        config=card['actions'][mode]
        root=home/mode
        path=root/'protocol.json';assert sha(path)==config['protocol']
        meta=json.loads(path.read_bytes())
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
def pool(table):
    names=list(vars(table[0]))
    return NS(**{name:np.mean([getattr(t,name)for t in table],axis=0)for name in names})
def integrate(p,x,f=.5):
    mix=lambda a,b:(1.-f)*a+f*b
    return NS(q=p.q,axis=None,ids=p.ids,mode=p.mode,risk=mix(p.risk,x.select),
        active=mix(p.active,x.active),weak=mix(p.weak,x.weak),assay=mix(p.assay,x.assay),sign=mix(p.sign,x.sign),
        mass=mix(p.mass,x.utility),ordinal=mix(p.ordinal,x.order),ap=mix(p.ap,x.select),preference=mix(p.preference,x.select))
def anchors(d):
    z=data(Path(os.environ['XXII'])/'inputs/ranking/orders_v12.npz',REISSUED,['fold','q','axis'])
    EQ(z['q'],d.q);EQ(z['axis'],d.axis)
    return deployed(d),z['fold']

def challenger(u,r,entry):
    prior,base=merit(u);b,m=merit(r)
    i=np.arange(len(entry));row=i[:,None]
    known=(u.ids[:,:,None]==r.ids[:,None,:]).any(1)
    old=np.arange(r.ids.shape[1])<u.ids.shape[1]
    EQ(known,np.broadcast_to(old,known.shape))
    def combine(x,y):
        z=y.copy();z[:,old]=.52*x+.48*y[:,old]
        return z
    active=combine(base.utility,m.utility)
    weak=combine(base.weak,m.weak)
    sign=combine(base.sign,m.sign)
    consensus=combine(u.preference,r.preference)
    rank=combine(u.ordinal,r.ordinal)
    estimate=combine(prior['fused'],b['fused'])
    agree=(r.active>-4.)&(sign>.43)
    join=entry[:,:,None]==r.ids[:,None,:]
    at=join.argmax(2);valid=join.any(2)
    fresh=~join.any(1)
    position=join.argmax(1);where=np.where(fresh,10,position)
    def projected(v,empty=2.):return np.where(valid,v[row,at],empty)
    for cost in (.15,.65,1.25):
        raw=active-cost*weak
        baseline=projected(raw)
        supportive=fresh&agree&(weak<.09)
        for family,choice in [('all',supportive),('novel',supportive&~known)]:
            top=np.where(choice,raw,-np.inf).argmax(1)
            for lock in (3,6):
                remove=lock+baseline[:,lock:].argmin(1)
                delta=raw[i,top]-baseline[i,remove]
                for hurdle in (.012,.040,.095):
                    fired=choice[i,top]&(delta>hurdle)&(active[i,top]>.7*hurdle)
                    target=entry.copy()
                    target[i[fired],remove[fired]]=r.ids[i[fired],top[fired]]
                    yield f'insert_{family}_{round(cost*100)}_{lock}_{round(hurdle*1000)}',target
    gap=lambda v:v-v[row,at[:,:1]]
    merit0=gap(active)-.4*gap(weak)
    better=(gap(r.active)>0)&(gap(estimate)>0)&(gap(rank)>0)&(gap(consensus)>0)
    robust=better&(gap(weak)<.01)&(gap(sign)>0)&(gap(r.risk)>.06)
    for delta in (.025,.08,.16,.32):
        for name,permit in [('global',robust),('near',better&(where<4)),('replacement',better&fresh)]:
            eligible=permit&valid[:,:1]&(merit0>delta)
            leader=np.where(eligible,merit0,-np.inf).argmax(1)
            move=eligible[i,leader];loc=where[i,leader]
            target=entry.copy()
            change=move[:,None]&(np.arange(1,10)[None,:]<=loc[:,None])
            target[:,1:]=np.where(change,entry[:,:9],entry[:,1:])
            target[move,0]=r.ids[i[move],leader[move]]
            yield 'winner_'+name+'_'+str(round(delta*100)),target
def forecast(d,mode,model,entry,role,prefixes):
    old='rkCorroA'if mode=='ind'else'rkCorroB'
    u=scores(d,mode,old,role)
    r=scores(d,mode,model,role)
    EQ(r.ids[:,:26],u.ids)
    assert r.ids.shape==(len(d.q),32)
    offers=dict(previous=u.ids,expanded=r.ids)
    for tag,v in tuple(offers.items()):
        new=v.copy()
        new[(v[:,:,None]==entry[:,None,:]).any(2)]=-1
        offers[tag+'_union']=np.column_stack([entry,new])
    policies={'initial':entry}
    proof={model:r.record,old:u.record}
    def apply(key,out):
        assert key not in policies
        assert out.shape==entry.shape and np.all((out>=0)&(out<S))
        assert (np.diff(np.sort(out,axis=1),axis=1)>0).all()
        policies[key]=out.astype('i2')
    for tag,x in [('old',u),('exact',r)]:
        for key,v in policies0(x,entry):apply(tag+'_'+key,v)
    for key,v in challenger(u,r,entry):apply('combined_'+key,v)
    if prefixes:
        towers=[]
        for index,prefix in enumerate(prefixes):
            columns,hashes=learned(d,mode,prefix,role,r.ids)
            proof.update(hashes)
            for k,p in sorted(columns.items(),key=lambda t:int(t[0])):
                v=integrate(r,p,1.)
                for title,out in policies0(v,entry):
                    if title.startswith('pure_'):apply(f'tower{index}_e{k}_'+title,out)
            towers.append(pool([v for k,v in columns.items()if int(k)>=11]))
        tower=pool(towers)
        for step in (.25,.55,1.):
            tag='net'+str(round(100*step))+'_'
            v=integrate(r,tower,step)
            for key,out in policies0(v,entry):apply(tag+key,out)
            for key,out in challenger(u,v,entry):apply(tag+key,out)
    return policies,offers,proof
def compare(bank,entry,ref,current,base,mode):
    scores0=score(bank,current)
    data0=values(bank,scores0)
    deltas={}
    for key in ('map10','choice'):
        scope=applies(bank,key)
        gap=scores0[key]-ref[key]
        x=paired(ref[key][scope],scores0[key][scope],bank.clusters['chemistry'][scope])
        deltas[key]=x
    n=deltas['map10']['n']
    outside=bank.strata['outside']&bank.eligible
    data0['all_map10']=BASELINE[mode]+deltas['map10']['net']/18164.
    data0['without_four']=(scores0['map10'][outside]-ref['map10'][outside]).mean()
    a=(current[:,:,None]==entry[:,None,:]).any(2)
    counts={k:int(data0[k]-base[k])for k in ['a1','w1','a3','w3','a10','w10']}
    data0.update(changed=int((current!=entry).any(1).sum()),new=int((~a).sum()),leaders=int((current[:,0]!=entry[:,0]).sum()))
    return dict(total=data0,contrasts=deltas,changes=counts,forecast=digest(current))
def grade(d,mode,entry,bank,policies,initial,threads):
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
    for family in ['old','exact','combined','net','tower']:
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

def run():
    p=argparse.ArgumentParser()
    p.add_argument('--ind',default='rkStitchC');p.add_argument('--joint',default='rkStitchD')
    p.add_argument('--prefixes',nargs='*',default=[])
    settings=p.parse_args();torch.set_num_threads(1)
    d=registered()
    entry,role=anchors(d)
    root,temp=folder(os.environ['UNIT']);root.mkdir(exist_ok=True,parents=True)
    archive={}
    for name,method in [('ind',settings.ind),('joint',settings.joint)]:
        estimates,offers,inputs=forecast(d,name,method,entry[name],role,settings.prefixes)
        claim=root/(name+'_slates.npz')
        # XOR against the actual supplied order. This is an encoding,
        # never a lookup in the model or a decoder option at inference.
        values={key:value.astype('i2')^entry[name].astype('i2')for key,value in estimates.items()}
        atomic(claim,lambda stream:np.savez_compressed(stream,**values))
        sealed=dict(records=sha(claim),reference=REISSUED,order=digest(entry[name]),issued=inputs,
            new_nominees={k:digest(v)for k,v in offers.items()},procedure=vars(settings),
            import_labels=0,keys=list(estimates))
        note=root/(name+'_seal.json');record(note,sealed)
        log('sealed',name,len(estimates),sha(note),claim.stat().st_size)
        del values
        bank=evaluate_bank(d,FUTURE)
        EQ(bank.clusters['library'],role)
        card=grade(d,name,entry[name],bank,estimates,offers,int(os.environ['THREADS']))
        archive[name]=dict(order=sha(note),sources=inputs,**card)
        del estimates,bank
        gc.collect()
    card=dict(arms=archive,label=LATER,leader=REISSUED,job=os.environ['PBS_JOBID'],release=os.environ['REL'],
       studies={k:sha(Path(__file__).with_name(k))for k in ('receptor_lab22.py','receptor_merge22.py',
          'receptor_course22.py','receptor_set22.py','corroborate_read22.py','receptor_assess22.py')})
    receipt=root/'readout.json.gz'
    atomic(receipt,lambda f:f.write(gzip.compress(json.dumps(card,default=native,sort_keys=True,allow_nan=False).encode(),mtime=0)))
    log('verified',sha(receipt),receipt.stat().st_size)
if __name__=='__main__':run()
