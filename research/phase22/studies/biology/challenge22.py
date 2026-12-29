"""Chemical-group cross-fitted evaluation of counterfactual pair actions."""
import os,sys,time,hashlib,multiprocessing as mp
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from threadpoolctl import threadpool_limits
from scipy.special import expit
import exchange_fit22 as base
from exchange_fit22 import (BASE,MODELS,FAST,THREADS,sha,signed,note,log,save,load,LATER,ORDERS,
                     WIDTH,roster,KINDS,seal,outcome,parts)
from io22 import HOME
PLAN=Path(__file__).with_name('CHALLENGE.md')
UPSTREAM='76b28a8852dd5fb2d35dc8fdca4b350502c82da20f7bd87f7ac47397067b28f3'
PROSPECT='215b7c604872f0b2e3364ffcb224bfac2eb486a73665d5a385f67bc739917976'
STITCH={'ind':('rkStitchC','e7caa14130cf89381cd46fe5fc8655911f1efe2edf4896eb497dffc8b0ab4949'),
        'joint':('rkStitchD','75e39186b92cfbabf9e8a03a4d155f203eea71d2b5643a8f34c4cbd466b49ecc')}
ACTIONS=('success','utility','weak','opportunity','weak_chance','selectivity')
SETS=('direct','aligned','displaced','biological')
A,B=np.triu_indices(WIDTH,1);A,B=A[A<10],B[A<10]
assert len(A)==285 and int((B>=10).sum())==240
def read_context(mode,k,data,axis):
    unit,key=STITCH[mode];root=HOME/'results/ranking/prospect'/unit
    run=signed(root/'run.json',key)
    assert run['source']==PROSPECT and run['parameters']['mode']==mode
    p=root/f'{mode}{k}_full';scores=signed(p/'scores.json',run['scores'][str(k)])
    card=signed(p/'inputs.json',scores['inputs'])
    assert not card['held_labels']and card['k']==k and card['mode']==mode
    assert card['source']==PROSPECT and card['algorithm']=='full'
    z=load(p/'predictions.npz',scores['forecast'])
    np.testing.assert_array_equal(z.pop('q'),data['q']);np.testing.assert_array_equal(z.pop('axis'),axis)
    targets=z.pop('ids')
    assert targets.shape==(len(data['q']),32) and np.isin(targets,axis).all()
    assert np.all(np.diff(np.sort(targets,axis=1),axis=1)>0)
    match=data['ids'][:,:,None]==targets[:,None,:]
    hit=match.any(2);where=match.argmax(2)
    x=SimpleNamespace(**z)
    assert all(y.shape==targets.shape and np.isfinite(y).all() for y in z.values())
    support=expit(x.assay)
    pos=.35*expit(x.active)+.35*expit(x.mass)+.30*support*expit(x.sign)
    weak=.53*expit(x.weak)+.47*support*expit(-x.sign)
    logit=np.log(pos.clip(1.e-7))
    fused=.4*logit+.18*x.ordinal+.24*x.ap+.18*x.preference
    raw=np.stack([x.active,x.assay,x.sign,x.weak,x.mass,x.ordinal,x.ap,x.preference,x.risk,
                  pos,weak,logit,fused],2).astype('f')
    enc=raw[np.arange(len(hit))[:,None],where];enc[~hit]=0.
    ctx=np.concatenate([enc,hit[:,:,None],np.where(hit,where+1,0)[:,:,None]],axis=2,dtype='f')
    return ctx,dict(run=key,prediction=scores['forecast'],inputs=scores['inputs'],
                    overlap=int(hit.sum()),prior=int(hit[:,:10].sum()))
def evidence(bank,ctx,profile):
    raw=bank['x'].astype('f').reshape(len(ctx),WIDTH,len(KINDS),9)
    direct=raw[:,:,KINDS.index('direct')]
    inside=np.minimum(np.arange(WIDTH)+1,11)
    old=np.broadcast_to(inside,(len(ctx),WIDTH))
    cols=[direct,old[:,:,None],np.log1p(np.minimum(20,np.arange(WIDTH))+1)[None,:,None]+old[:,:,None]*0.]
    if profile!='biological':cols.append(ctx)
    if profile!='direct':
        keys=('matched','placebo') if profile=='displaced'else('multiview','focus')
        a,b=[raw[:,:,KINDS.index(k)]for k in keys]
        delta=.5*(a+b)-direct
        cols.extend([a,b,delta[:,:,[0,2,4,6,8]]])
    # Relative to the established upper ranks and to the whole offer pool.
    x=np.concatenate(cols,2,dtype='f')
    fields=[x]
    focus=[0,1,2,3,4,7,8]
    if profile!='biological':focus.extend([11,12,14,16,17,18,19,23])
    value=x[:,:,focus]
    fields.extend([value-value[:,:1],value-value[:,:10].mean(1,keepdims=True),
                   value-value[:,10:].max(1,keepdims=True)])
    return np.ascontiguousarray(np.concatenate(fields,2),dtype='f')
def pairs(x,r,j):
    a=x[r,A[j]];b=x[r,B[j]]
    assert a.ndim==b.ndim==2
    return np.concatenate([a,b,b-a,np.minimum(a[:,:5],b[:,:5])],axis=1,dtype='f')
def supervision(y,n,g):
    pos=y>0;weak=y<0
    a=pos[:,A];b=pos[:,B];c=weak[:,A];d=weak[:,B]
    changes=a^b;cost=c^d
    # Exact conditional change in AP when one active exchanges with one nonactive.
    # For admission the challenger replaces the incumbent in place.
    counts=np.cumsum(pos[:,:10],axis=1)
    before=np.column_stack([np.zeros(len(y),'i4'),counts])
    other=np.minimum(B,10);first=A+1;den=np.maximum(n,1)[:,None]
    middle=np.cumsum(pos[:,:10]/np.arange(1,11),1)
    mid=np.column_stack([np.zeros(len(y)),middle])
    gap=mid[:,other]-mid[:,A+1]
    earlier=before[:,A]+1.
    later=before[:,other]+1.-a
    damage=(earlier/first+gap-np.where(B<10,later/(B+1),0.))/den
    assert np.min(damage[changes])>=-1.e-7
    _,idx,freq=np.unique(g,return_inverse=True,return_counts=True)
    weight=np.broadcast_to((1.+freq[idx.ravel(),None]/22.)**(-.48),a.shape)
    # Give each query finite mass even when many of its actions agree.
    utility=weight*(.7+np.sqrt(np.abs(damage)*50.))
    sign=(a&d)|(b&c)
    results={'success':(changes,b,weight),'utility':(changes,b,utility),
             'weak':(cost,d,weight),'selectivity':(sign,b,weight)}
    # Sample the no-event background uniformly, with inverse probability weight.
    noise=np.random.default_rng(62273).random(changes.shape)<.065
    for name,event in [('opportunity',changes),('weak_chance',cost)]:
        results[name]=(event|noise,event,np.where(event,weight,weight/.065))
    return results
def train(sub):
    import lightgbm as lgb
    start=time.monotonic()
    hold=SUB==sub;ok=~hold
    train=np.flatnonzero(ok);test=np.flatnonzero(hold)
    assert len(test)>0 and not np.intersect1d(GROUP[train],GROUP[test]).size
    y,n=outcome(QUERY[train],QUERY[test],AXIS,BANK['ids'][train],SOURCE)
    labels=supervision(y,n,GROUP[train])
    p=ROOT/f'part{sub}';p.mkdir(parents=True,exist_ok=True)
    dest=DEST/f'part{sub}';dest.mkdir(parents=True,exist_ok=True)
    rec=p/'verified.json';f=FAST/UNIT/MODE/f'role{K}'/f'part{sub}.npz'
    cfg=dict(role=K,mode=MODE,plan=sha(PLAN),source=sha(__file__),parent=UPSTREAM,
        fit=seal(QUERY[train]),hold=seal(QUERY[test]),groups=seal(GROUP),parts=seal(SUB),input=STAMP,
        comparison=CONTEXT,group_overlap=0,receiving_labels=0,training=len(train),receiving=len(test),
        lightgbm=lgb.__version__,outcomes=seal(y),totals=seal(n),data=LATER)
    if rec.exists():
        v=signed(rec,sha(rec));assert v['setup']==cfg and sha(f)==v['forecast']
        for name,m in v['models'].items():assert sha(dest/(name+'.txt'))==m['weights']
        return sub,sha(rec)
    params=dict(num_leaves=13,max_depth=5,learning_rate=.047,min_data_in_leaf=92,
         min_sum_hessian_in_leaf=.8,lambda_l2=8.,feature_fraction=.53,bagging_fraction=.88,
         bagging_freq=2,verbosity=-1,num_threads=THREADS//4,force_col_wise=True,deterministic=True,
         objective='binary',seed=113719+K*41+sub,max_bin=95)
    all_models={};forecasts={}
    def values(model,test):
        x=[]
        for part in np.array_split(test,max(1,(len(test)+154)//155)):
            block=pairs(feature,np.repeat(part,len(A)),np.tile(np.arange(len(A)),len(part)))
            val=model.predict(block,raw_score=True,num_threads=THREADS//4)
            x.append(val.reshape(len(part),len(A)).astype('f'))
        return np.concatenate(x)
    for view in SETS:
        feature=evidence(BANK,AUX,view)
        assert np.isfinite(feature).all()
        for name in ACTIONS:
            allowed,target,weights=labels[name]
            r,j=np.where(allowed)
            truth=target[r,j].astype('f');mass=weights[r,j].astype('f')
            assert truth.min()==0 and truth.max()==1 and mass.min()>0
            x=pairs(feature,train[r],j)
            setting=params.copy()
            if name=='selectivity':setting.update(num_leaves=8,max_depth=4,min_data_in_leaf=36)
            elif name in ('opportunity','weak_chance'):setting.update(num_leaves=19)
            key=view+'__'+name
            marker=p/(key+'.json');model=dest/(key+'.txt')
            term=dict(params=setting,events=len(x),features=x.shape[1],positive=int(truth.sum()),
                      data=seal(truth),cost=seal(mass))
            if marker.exists():
                prev=signed(marker,sha(marker));assert prev['setup']==cfg and prev['fit']==term
                assert prev['weight']==sha(model)
            else:
                d=lgb.Dataset(x,label=truth,weight=mass)
                net=lgb.train(setting.copy(),d,num_boost_round=156 if name!='selectivity'else 110)
                tmp=model.with_suffix('.part');net.save_model(str(tmp));tmp.replace(model)
                reload=lgb.Booster(model_file=str(model))
                np.testing.assert_array_equal(net.predict(x[:171],raw_score=True,num_threads=1),
                      reload.predict(x[:171],raw_score=True,num_threads=1))
                note(marker,dict(setup=cfg,fit=term,weight=sha(model)))
                del net,d,reload
            clone=lgb.Booster(model_file=str(model))
            all_models[key]=dict(receipt=sha(marker),weights=sha(model),rounds=clone.current_iteration(),**term)
            forecasts[key]=values(clone,test)
            assert np.isfinite(forecasts[key]).all()
            del clone,x
        log('SPEC',sub,view,time.monotonic()-start)
    pred=save(f,ids=BANK['ids'][test],q=QUERY[test],**forecasts)
    stamp=note(rec,dict(setup=cfg,forecast=pred,models=all_models))
    log('PART',sub,time.monotonic()-start)
    return sub,stamp
def run(unit,bank,slot):
    global K,MODE,QUERY,AXIS,SUB,SOURCE,GROUP,BANK,STAMP,ROOT,DEST,AUX,CONTEXT,UNIT
    assert slot in range(8) and sha(base.__file__)==UPSTREAM
    UNIT=unit;K=slot%4;MODE=('ind','joint')[slot//4]
    assert THREADS%4==0
    STAMP,card=base.manifest(bank,K,MODE)
    z,_=roster();here=z['fold']==K;QUERY=z['q'][here];AXIS=z['axis']
    ROOT=BASE/unit/MODE/f'role{K}';DEST=MODELS/unit/MODE/f'role{K}'
    BANK=load(FAST/bank/f'role{K}'/(MODE+'.npz'),card['output'])
    np.testing.assert_array_equal(BANK['q'],QUERY)
    np.testing.assert_array_equal(BANK['ids'][:,:10],z['target'][here,slot//4])
    AUX,CONTEXT=read_context(MODE,K,BANK,AXIS)
    assert CONTEXT['prior']>len(QUERY)*5
    SOURCE=load(Path(os.environ['BEN'])/'inputs/bank_later.npz',LATER,['groups','fold','ok','pos','neg'])
    np.testing.assert_array_equal(np.flatnonzero(SOURCE['ok']),AXIS)
    assert (SOURCE['fold'][QUERY]==K).all() and np.all(np.diff(QUERY)>0)
    GROUP=SOURCE['groups'][QUERY];SUB=parts(GROUP)
    log('ASSIGNED',MODE,K,np.bincount(SUB),CONTEXT)
    with mp.get_context('fork').Pool(4)as pool:
        proof=dict(pool.map(train,range(4)))
    pin=note(ROOT/'verified.json',dict(source=STAMP,parts=proof,group_disjoint=True,held_labels=0,
        context=CONTEXT,code=sha(__file__),plan=sha(PLAN),inputs=ORDERS,job=os.environ['PBS_JOBID']))
    log('SEALED',K,MODE,pin)
if __name__=='__main__':
    with threadpool_limits(1,user_api='blas'):run(sys.argv[1],sys.argv[2],int(sys.argv[3])-1)
