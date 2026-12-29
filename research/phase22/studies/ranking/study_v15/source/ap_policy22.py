"""Exact subset search for an estimated average-precision objective.

For a list with entries i_r at positions r, expected AP has singleton
contributions E[Y_i / M] / r and edge contributions E[Y_i Y_j / M] at
the reciprocal of the later position. M is the full number of measured
actives in the query, clamped to one. Fit the first term with a fractional
binary target and the second with two inverse-count weighted conditional
forecasts, pooled geometrically. The optional projection caps each edge
and total incident edge mass by the corresponding singleton identities.

The dynamic program optimizes the stated surrogate exactly within each
small offered set and its immutable slots. The estimates themselves may
be wrong. A previously selected target outside the 32-candidate panel
is frozen and omitted from the model of pairwise utility. Full coverage
is reported separately. All tuning is exploratory on development data.
"""
from receptor_lab22 import *
from ap_conditional22 import TRIALS
import ctypes,subprocess,itertools
V14='142cbd0667063f3e6e0846d6f4e3d62b15a8805cfd478a29db7cfd0af9d75641'
WIDTH=32
OBJECTIVES=('point','product','none','history','shuffle','real','bounded')

def compile_cpp(root,threads):
    source=Path(__file__).with_name('ap_subset22.cpp');binary=root/'subset.so'
    options=['g++','-std=c++17','-ffp-contract=off','-O3','-march=native','-shared','-fPIC','-fopenmp']
    subprocess.run([*options,str(source),'-o',str(binary)],check=True)
    library=ctypes.CDLL(str(binary))
    api=library.ap_seal
    api.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*6;api.restype=ctypes.c_int
    def call(mask,point,both,cost):
        n,m=point.shape
        assert mask.shape==(n,10)and 10<=m<=14 and mask[:,0].all()
        assert both.shape==(n,m,m)and cost.shape==(n,10,m)
        assert np.all(np.isfinite(both))and np.isfinite(point).all()and np.isfinite(cost).all()
        assert np.max(np.abs(both-both.transpose(0,2,1)))<1.e-7
        keep=np.ascontiguousarray(mask,'u1')
        x,y,z=[np.ascontiguousarray(k,'f')for k in (point,both,cost)]
        pos=np.zeros((n,10),'u1');gain=np.empty(n,'f8')
        status=api(n,m,threads,*[a.ctypes.data for a in (keep,x,y,z,pos,gain)])
        assert status==0,status
        assert np.isfinite(gain).all()and gain.min()>-1.e-9
        assert (pos<m).all()and (np.diff(np.sort(pos,axis=1).astype('i4'),axis=1)>0).all()
        assert (pos[mask]==np.broadcast_to(np.arange(10),pos.shape)[mask]).all()
        return pos,gain
    return call,dict(source=sha(source),binary=sha(binary),compile=options)

def objective(order,unary,pair,penalty):
    q=np.arange(len(order))[:,None]
    single=unary[q,order].astype('f8')
    both=pair[q[:,:,None],order[:,:,None],order[:,None,:]].astype('f8')
    rank=np.arange(1,11,dtype='f8')
    charge=penalty[q,np.arange(10)[None,:],order]
    return ((single+np.tril(both,-1).sum(2))/rank-charge).sum(1)

def independent_check(call):
    rng=np.random.default_rng(8215)
    verified=[]
    for width in (10,12,14):
        n=7
        locks=np.ones((n,10),bool)
        for k in range(1,n):locks[k,rng.choice(np.arange(1,10),min(4,k),replace=False)]=False
        p=rng.normal(0.,.45,(n,width)).astype('f')
        edge=rng.random((n,width,width),dtype='f')
        edge=.5*(edge+edge.transpose(0,2,1))
        cost=rng.random((n,10,width),dtype='f')*.3
        p[-1]=0.;edge[-1]=0.;cost[-1]=0.
        best,gain=call(locks,p,edge,cost)
        initial=np.tile(np.arange(10),(n,1))
        expected=objective(best,p,edge,cost)-objective(initial,p,edge,cost)
        np.testing.assert_allclose(gain,expected,rtol=0,atol=1.e-9)
        EQ(best[-1],initial[-1])
        for i in range(n):
            ids=np.flatnonzero(~locks[i])
            legal=[*ids,*range(10,width)]
            all0=list(itertools.permutations(legal,len(ids)))
            check=np.tile(initial[i],(len(all0),1));check[:,ids]=np.asarray(all0)
            repeat=lambda a:np.broadcast_to(a[i],(len(all0),*a.shape[1:]))
            baseline=objective(check,repeat(p),repeat(edge),repeat(cost))
            assert abs(baseline.max()-baseline[0]-gain[i])<1.e-9
            verified.append(len(all0))
    # For true singleton and pair indicators the direct evaluator must
    # reproduce ordinary AP, including a target outside the selected list.
    y=rng.random((100,14))<.3
    n=y.sum(1).clip(min=1).astype('f8')
    item=y/n[:,None]
    both=item[:,:,None]*y[:,None,:]
    ids=np.argsort(rng.normal(size=y.shape),axis=1)[:,:10]
    ref=np.take_along_axis(y,ids,axis=1)
    expected=((ref*ref.cumsum(1))/np.arange(1,11)).sum(1)/n
    np.testing.assert_allclose(objective(ids,item,both,np.zeros((len(y),10,14))),expected,rtol=0.,atol=1.e-12)
    return dict(small_cases=len(verified),enumerated=sum(verified),direct=len(y),seed=8215)

def conditional(d,mode,name,fold,ids):
    home,temp=folder(name)
    p=home/(mode+'.json');doc=json.loads(p.read_bytes())
    for k,h in doc['code'].items():assert sha(Path(__file__).with_name(k))==h
    assert doc['held_used']==0 and doc['database']==LATER and doc['origin']==ARCHIVE
    raw=np.empty((len(ids),WIDTH,WIDTH,len(TRIALS)),'f2')
    conditions={}
    for role in range(4):
        root=home/(mode+str(role))
        c=root/'complete.json';assert sha(c)==doc['steps'][str(role)]
        a=json.loads(c.read_bytes());assert a['methods']==TRIALS
        h=root/'protocol.json';assert sha(h)==a['input']
        b=json.loads(h.read_bytes());assert b['role']==role and b['mode']==mode and b['held_signs']==0
        where=fold==role
        assert b['held']==digest(d.q[where].astype('i8')) and b['training']==digest(d.q[~where].astype('i8'))
        specs={}
        for key,pin in a['models'].items():
            note=root/(key+'.json');assert sha(note)==pin
            spec=json.loads(note.read_bytes());assert spec['inputs']==a['input']
            assert sha(root/(key+'.txt.gz'))==spec['model']
            specs[key]={k:spec[k]for k in ('model','training_queries','eligible','multiple','conditional_events','coactive','weight','targets')if k in spec}
        packet=data(temp/(mode+str(role)+'.npz'),a['atlas'],a['entries'])
        for k,v in packet.items():assert digest(v)==a['entries'][k]
        EQ(packet['q'],d.q[where]);EQ(packet['axis'],d.axis);EQ(packet['ids'],d.axis[ids[where]])
        raw[where]=packet['score'];conditions[str(role)]=dict(models=specs,forecast=a['atlas'],registration=sha(c))
    assert np.isfinite(raw).all()and raw.min()>=0. and raw.max()<=1.
    return raw,dict(history=sha(p),links=doc['links'],operator=doc['code'],data=conditions,job=doc['job'],release=doc['release'])

def initial(d):
    base,fold=anchors(d)
    p=Path(os.environ['XXII'])/'inputs/ranking/orders_v14.npz'
    packet=data(p,V14,['axis','q','fold','target','balanced'])
    EQ(packet['axis'],d.axis);EQ(packet['q'],d.q);EQ(packet['fold'],fold)
    choices={'v12':base}
    for label,key in [('v14','target'),('balanced','balanced')]:
        array=packet[key];lookup=np.searchsorted(d.axis,array)
        EQ(d.axis[lookup],array)
        choices[label]={name:lookup[:,j]for j,name in enumerate(('ind','joint'))}
        for mode,order in choices[label].items():
            EQ(order[:,0],base[mode][:,0]);assert np.all(np.diff(np.sort(order,axis=1),axis=1)>0)
    return choices,fold
def menu(r,entry,raw,width):
    n=len(entry)
    idx=np.arange(n)[:,None]
    overlap=entry[:,:,None]==r.ids[:,None,:]
    supported=overlap.any(2)
    location=overlap.argmax(2)
    occupied=overlap.any(1)
    quality=expit(r.active)
    weak=expit(r.weak)
    free=np.argsort(-np.where(~occupied,quality-.11*weak,-np.inf),axis=1,kind='stable')[:,:width]
    added=r.ids[idx,free]
    target=np.column_stack([entry,added]).astype('i2')
    assert np.all(np.diff(np.sort(target,axis=1),axis=1)>0)
    ok=np.column_stack([supported,np.ones_like(free,bool)])
    origin=np.column_stack([location,free])
    prop=expit(r.mass)[idx,origin]*ok
    pa=quality[idx,origin]*ok
    pw=weak[idx,origin]*ok
    board=dict(point=np.zeros((n,10+width,10+width),'f'))
    def pair(first,second):
        # Symmetric pooling followed by the elementary singleton bound.
        lhs=prop[:,:,None]*first
        reverse=prop[:,None,:]*second
        mean=np.sqrt(lhs*reverse)
        cap=np.minimum(prop[:,:,None],prop[:,None,:])
        result=np.minimum(mean,cap)
        for k in range(result.shape[1]):result[:,k,k]=0.
        return result
    board['product']=pair(pa[:,None,:],pa[:,:,None])
    for i,name in enumerate(TRIALS):
        ordered=raw[idx[:,:,None],origin[:,:,None],origin[:,None,:],i].astype('f')
        board[name]=pair(ordered,ordered.transpose(0,2,1))
    # Sum of incident joint-active mass cannot exceed P(Y_i)-E[Y_i/M].
    degree=board['real'].sum(2)
    rate=np.minimum(1.,(pa-prop).clip(min=0.)/degree.clip(min=1.e-8))
    board['bounded']=board['real']*np.minimum(rate[:,:,None],rate[:,None,:])
    assert (board['bounded'].sum(2)<=(pa-prop).clip(min=0.)+1.e-5).all()
    assert set(OBJECTIVES)==set(board)
    return NS(target=target,prop=prop,active=pa,weak=pw,supported=supported,
      ownership=origin,terms=board,anchor=entry)

def contests(kind):
    # Match all seven ablations on the same nominees and prior.
    for lock,extra,weight,cost,fee in [
        (1,0,0.,0.,0.),(1,0,.035,0.,0.),(1,2,.025,.05,.002),
        (3,2,.014,.18,.001),(3,2,.025,.66,.001),(1,2,.09,.15,.002)]:
        for variant in OBJECTIVES:
            yield variant,lock,extra,weight,cost,fee
    for lock in (1,3):
        for variant in ('bounded','real'):
            for rate in (.010,.045,.16):
                for charge in (0.,.12,.46):
                    yield variant,lock,2,rate,charge,.003
            if kind=='v14':
                yield variant,lock,4,.04,.11,.002
                yield variant,lock,4,.035,.42,.001

def predict(call,m,policy):
    name,lock,extra,weight,charge,fee=policy
    width=10+extra
    fixed=~m.supported
    fixed[:,:lock]=True
    discount=1./np.arange(1.,11.)
    start=np.r_[discount,np.zeros(extra)]
    friction=np.abs(discount[:,None]-start[None,:])
    # An incumbent is charged only for moving. For an unlisted target
    # the prior discount is zero, with an additional fixed admission fee.
    fee0=weight*friction+fee*(np.arange(width)>=10)
    penalty=np.broadcast_to(fee0.astype('f'),(len(fixed),10,width))
    value=(m.prop-charge*m.weak)[:,:width]
    costs=m.terms[name][:,:width,:width]
    chosen,gain=call(fixed,value,costs,penalty)
    check=np.arange(0,len(fixed),97)
    verdict=objective(chosen[check],value[check],costs[check],penalty[check])
    canonical=objective(np.broadcast_to(np.arange(10),(len(check),10)),value[check],costs[check],penalty[check])
    np.testing.assert_allclose(verdict-canonical,gain[check],rtol=0.,atol=1.e-9)
    target=np.take_along_axis(m.target,chosen,axis=1)
    EQ(target[fixed],m.anchor[fixed])
    assert np.all(np.diff(np.sort(target,axis=1),axis=1)>0)
    return target,dict(advantage=float(gain.mean()),changes=int((gain>1.e-10).sum()),
         count=int((chosen>=10).sum()),queried=int((chosen>=10).any(1).sum()))

def stage(d,mode,source,fold,initials,call,home,temp):
    unit='rkStitchC'if mode=='ind'else'rkStitchD'
    r=scores(d,mode,unit,fold)
    raw,history=conditional(d,mode,source,fold,r.ids)
    proof={};masks={};evidence={};actions={};records={};summary={}
    tick=time.monotonic()
    for prior,orders in initials.items():
        entry=orders[mode]
        m=menu(r,entry,raw,4)
        complete=m.supported.all(1)
        masks[prior]=complete
        summary[prior]=dict(eligibility=digest(m.supported),covered=int(complete.sum()),
            omitted=int((~m.supported).sum()),candidates=digest(m.target),initial=digest(entry))
        for strategy in contests(prior):
            name,lock,count,w,c,a=strategy
            key='_'.join([prior,name,str(lock),str(count),*[str(round(1000*v))for v in (w,c,a)]])
            assert key not in actions,key
            candidate,info=predict(call,m,strategy)
            actions[key]=candidate
            records[key]=dict(parameters=list(strategy),profile=prior,forecast=digest(candidate),**info)
        log('issued',mode,prior,len(actions),summary[prior]['covered'],round(time.monotonic()-tick,2))
    file0=temp/(mode+'.npz')
    atomic(file0,lambda f:np.savez_compressed(f,**{k:v^initials['v12'][mode].astype('i2')for k,v in actions.items()}))
    control=home/(mode+'_complete.npz')
    atomic(control,lambda f:np.savez_compressed(f,**masks))
    note=home/(mode+'_orders.json')
    record(note,dict(learners=history,program=sha(Path(__file__)),inputs=r.record,anchor=unit,actions=records,
          archive=sha(file0),masks=sha(control),summary=summary,query=digest(d.q),axes=digest(d.axis),
          earlier=REISSUED,later=V14,labels=0))
    log('sealed',mode,sha(note))
    return sha(note)
def audit(d,mode,verified,initials,bank,home,temp,threads):
    p=home/(mode+'_orders.json');assert sha(p)==verified
    c=json.loads(p.read_bytes())
    ref=initials['v12'][mode]
    init=score(bank,ref);base=values(bank,init)
    entries=data(temp/(mode+'.npz'),c['archive'],c['actions'])
    masks=data(home/(mode+'_complete.npz'),c['masks'],c['summary'])
    for key,x in entries.items():
        x^=ref.astype('i2');assert digest(x)==c['actions'][key]['forecast']
    def one(key):
        s=compare(bank,ref,init,entries[key],base,mode)
        s['origin']=c['actions'][key]['profile']
        return s
    with ThreadPoolExecutor(max_workers=min(threads,10))as tasks:
        results=dict(zip(entries,tasks.map(one,list(entries))))
    selected={}
    look=lambda k:results[k]['total']['all_map10']
    count=lambda k:results[k]['changes']
    for key in initials:
        cand=[k for k in results if results[k]['origin']==key]
        def register(tag,accept):
            a=[k for k in cand if accept(k)]
            if a:selected[key+'_'+tag]=max(a,key=look)
        register('map',lambda k:True)
        register('point',lambda k:k.split('_')[1]=='point')
        register('coactive',lambda k:k.split('_')[1]in ('real','bounded'))
        register('admission',lambda k:results[k]['total']['new']>0)
        register('frontier',lambda k:count(k)['a10']>0 and count(k)['w10']<0 and count(k)['w3']<=0)
        register('balanced',lambda k:all(count(k)['a'+str(j)]>=0 and count(k)['w'+str(j)]<=0 for j in (3,10))
                    and results[k]['total']['choice']>=base['choice'])
        for name in ('map','frontier','balanced'):
            winner=selected.get(key+'_'+name)
            if winner:log('choice',mode,key,name,winner,round(look(winner),8),
                *[count(winner)[u]for u in ('a3','w3','a10','w10')])
    anchors0={k:score(bank,v[mode])for k,v in initials.items()}
    compare0={(results[k]['origin'],k)for k in selected.values()}
    compare0.update({('v12','v14'),('v12','balanced')})
    # Keep co-active versus point, raw-history and reassigned case
    # comparisons on precisely the same legal targets and movement cost.
    for key in entries:
        ids=key.split('_')
        if ids[1]!='real':continue
        for method in ('point','product','shuffle','history','bounded'):
            other='_'.join([ids[0],method,*ids[2:]])
            if other in entries:compare0.add((other,key))
    cache={**anchors0};contrasts={};resample=[]
    def metric(k):
        if k not in cache:cache[k]=score(bank,entries[k])
        return cache[k]
    for a,b in sorted(compare0):
        baseline=metric(a);treatment=metric(b)
        prior=c['actions'].get(b,{}).get('profile',b)
        name=a+'__'+b
        audit0={}
        for population,scope in [('all',np.ones(bank.n,bool)),('complete',masks[prior]),
                        ('incomplete',~masks[prior]),('multi',bank.strata['many']),('distant',bank.strata['distant'])]:
            use=scope&bank.eligible;group=bank.clusters['chemistry']
            if not use.any():continue
            item=paired(baseline['map10'][use],treatment['map10'][use],group[use])
            for k in ('a3','w3','a10','w10'):
                item[k]=int((treatment[k][scope]-baseline[k][scope]).sum())
            mixed=scope&bank.mixed
            item['choice']=float((treatment['choice'][mixed]-baseline['choice'][mixed]).mean())if mixed.any()else None
            audit0[population]=item
        contrasts[name]=audit0
        if a in initials or b in selected.values():resample.append(name)
    bootstrap=draws(bank,bank.clusters['chemistry'],resample,cache,min(threads,10),4096)
    physical=home/(mode+'_selected.npz')
    take0={k:d.axis[entries[k]]for k in sorted(set(selected.values()))}
    atomic(physical,lambda f:np.savez_compressed(f,axis=d.axis,q=d.q,**take0))
    return dict(initial=base,controls={k:values(bank,v)for k,v in anchors0.items()},
       registration=c,order=verified,summary=results,selected=selected,contrasts=contrasts,
       bootstrap=bootstrap,selected_file=sha(physical))

def run():
    args=argparse.ArgumentParser();args.add_argument('--input',default='rkMultipleA')
    cfg=args.parse_args()
    torch.set_num_threads(1)
    home,temp=folder(os.environ['UNIT'])
    for path in (home,temp):path.mkdir(exist_ok=True,parents=True)
    threads=int(os.environ['THREADS'])
    call,proof=compile_cpp(temp,threads);checks=independent_check(call)
    log('solver',checks)
    d=registered();anchors0,fold=initial(d)
    stamped={};arms={}
    with threadpool_limits(limits=1,user_api='blas'):
        for mode in ('ind','joint'):
            stamped[mode]=stage(d,mode,cfg.input,fold,anchors0,call,home,temp)
            gc.collect()
        bank=evaluate_bank(d,FUTURE);EQ(bank.clusters['library'],fold)
        for mode in ('ind','joint'):
            arms[mode]=audit(d,mode,stamped[mode],anchors0,bank,home,temp,threads)
            gc.collect()
    header=dict(arms=arms,leader=REISSUED,reference=V14,label=LATER,solver=proof,tests=checks,
        code=sha(Path(__file__)),job=os.environ['PBS_JOBID'],release=os.environ['REL'])
    path=home/'readout.json.gz'
    atomic(path,lambda f:f.write(gzip.compress(json.dumps(header,sort_keys=True,allow_nan=False,default=native).encode(),mtime=0)))
    log('complete',sha(path),path.stat().st_size)
if __name__=='__main__':run()
