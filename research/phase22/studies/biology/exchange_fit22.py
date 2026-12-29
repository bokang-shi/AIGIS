"""Train an admission expert only on groups held out by its entire prediction source."""
import os,sys,time,hashlib,multiprocessing as mp
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import exchange22 as nomination
from exchange22 import (BASE,MODELS,FAST,THREADS,sha,signed,note,log,save,load,PLAN,PANEL,ORDERS,
                        WIDTH,roster,KINDS)
LATER='68c28d3e774189114bcfb035dc360b59498064456e43e29169179b58ee643b73'
HEADS=('active','observed','conditional','utility','weak')
VIEWS={'direct':('direct',),'aligned':('direct','focus','multiview'),
       'displaced':('direct','placebo','matched'),'all':KINDS[:-2]}
SEED=421017
def seal(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def parts(g):
    u,idx,n=np.unique(g,return_counts=True,return_inverse=True)
    idx=idx.ravel()
    assign=np.full(len(u),-1,'i1')
    fill=np.zeros(4,'i4')
    for ix in np.argsort(-n,kind='stable'):
        side=np.argmin(fill);assign[ix]=side;fill[side]+=n[ix]
    assert (assign>=0).all() and fill.min()>0
    return assign[idx]
def outcome(known,q,axis,ids,source):
    # Only map labels for the current training addresses. No receiving label enters a fit.
    assert len(np.intersect1d(known,q))==0 and len(np.unique(known))==len(known)
    mark=np.zeros(len(source['fold']),bool)
    mark[known]=True
    y=np.zeros((len(known),len(source['ok'])),'i1')
    for key,sign in [('pos',1),('neg',-1)]:
        rows,target=divmod(source[key],y.shape[1])
        choose=mark[rows]
        i=np.searchsorted(known,rows[choose]);j=target[choose]
        assert np.array_equal(known[i],rows[choose]) and np.isin(j,axis).all()
        assert not np.any(y[i,j])
        y[i,j]=sign
    return y[np.arange(len(y))[:,None],ids],(y>0).sum(1)
def design(data,source):
    z=data['x'].astype('f')
    chunks=[z[:,:,KINDS.index(name)*9:KINDS.index(name)*9+9]for name in VIEWS[source]]
    x=np.stack(chunks,2)
    agg=x.mean(2)
    ref=agg[:,:10]
    bands=[agg-ref.mean(1,keepdims=True),agg-ref[:,0:1],agg-ref[:,5:10].mean(1,keepdims=True)]
    ranks=np.argsort(np.argsort(-agg,1,kind='stable'),1,kind='stable').astype('f')
    cols=chunks+[x.min(2),x.max(2),rank_order(agg,ranks),*bands]
    pos=np.broadcast_to(np.minimum(11,np.arange(1,WIDTH+1)),agg.shape[:2])
    cols.append(pos[:,:,None])
    out=np.concatenate(cols,axis=2,dtype='f')
    assert np.isfinite(out).all()
    return out
def rank_order(agg,ranks):
    # Ranks ordinally split exact ties only by the already-issued membership order.
    return np.log1p(ranks)
def work(sub):
    import lightgbm as lgb
    start=time.monotonic()
    pred=HELD==sub;train=~pred
    assert pred.any() and train.any()
    z=SOURCE;gr=GROUP
    assert not np.intersect1d(gr[pred],gr[train]).size
    y,n=outcome(QUERY[train],QUERY[pred],AXIS,INPUTS['ids'][train],z)
    share=np.unique(gr[train],return_inverse=True,return_counts=True)
    weight=np.repeat((1.+share[2][share[1].ravel()]/31.)**(-.42),WIDTH).astype('f')
    assert np.isfinite(weight).all()
    truth=y.ravel()
    seen=truth!=0
    p=(truth>0).astype('f')
    paths=ROOT/f'part{sub}'
    account=DEST/f'part{sub}'
    paths.mkdir(exist_ok=True,parents=True);account.mkdir(exist_ok=True,parents=True)
    pin=dict(role=K,mode=MODE,split=sub,seed=SEED,program=sha(__file__),plan=sha(PLAN),offer=STAMP,
          training=len(y),receivers=int(pred.sum()),seen=int(seen.sum()),folds=seal(HELD),sample=seal(y),
          groups=seal(gr),training_rows=seal(QUERY[train]),test_rows=seal(QUERY[pred]),labels=LATER,
          group_overlap=0,receiving_labels=0,lightgbm=lgb.__version__)
    bank={};receipt=paths/'verified.json'
    if receipt.exists():
        r=signed(receipt,sha(receipt))
        assert r['setup']==pin and sha(paths/'scores.npz')==r['scores']
        assert all(sha(account/(name+'.txt'))==v['model']for name,v in r['models'].items())
        return sub,sha(receipt)
    opts=dict(num_leaves=11,max_depth=5,learning_rate=.045,min_data_in_leaf=58,min_sum_hessian_in_leaf=.25,
              lambda_l2=6.,feature_fraction=.68,bagging_fraction=.9,bagging_freq=2,verbosity=-1,
              num_threads=THREADS//4,force_col_wise=True,deterministic=True,seed=SEED+K*19+sub)
    outputs={}
    for tag in VIEWS:
        full=design(INPUTS,tag)
        tr=full[train].reshape(len(truth),-1);te=full[pred].reshape(pred.sum()*WIDTH,-1)
        for name in HEADS:
            params=dict(opts,objective='binary')
            mat=tr;w=weight
            rounds=146
            if name=='active':label=p
            if name=='utility':
                label=p
                w=weight/np.repeat(n.clip(1,None),WIDTH)
                params.update(num_leaves=17,min_data_in_leaf=82)
            if name=='observed':label=seen.astype('f')
            if name=='conditional':
                mat=tr[seen];label=p[seen];w=weight[seen];rounds=100
                params.update(num_leaves=8,max_depth=4,min_data_in_leaf=42)
            if name=='weak':label=(truth<0).astype('f')
            assert label.min()==0 and label.max()==1
            key=tag+'__'+name;model=account/(key+'.txt');marker=paths/(key+'.json')
            if marker.exists():
                check=signed(marker,sha(marker))
                assert check['setup']==pin and check['head']==key and check['item']['params']==params
                assert sha(model)==check['item']['model'];card=check['item']
            else:
                data=lgb.Dataset(mat,label=label,weight=w)
                net=lgb.train(params.copy(),data,num_boost_round=rounds)
                temp=model.with_suffix('.tmp');net.save_model(str(temp));temp.replace(model)
                card=dict(params=params,rows=len(mat),input=mat.shape[1],rounds=net.current_iteration(),
                          model=sha(model),labels=seal(label),weights=seal(w))
                other=lgb.Booster(model_file=str(model))
                np.testing.assert_array_equal(net.predict(te[:181],raw_score=True,num_threads=1),
                    other.predict(te[:181],raw_score=True,num_threads=1))
                note(marker,dict(setup=pin,head=key,item=card))
                del net,data
            clone=lgb.Booster(model_file=str(model))
            assert clone.current_iteration()==card['rounds']>0
            values=clone.predict(te,raw_score=True,num_threads=THREADS//4)
            assert np.isfinite(values).all()
            outputs[key]=values.reshape(-1,WIDTH).astype('f')
            bank[key]=card
        log('FITTED',K,MODE,sub,tag,len(bank),round(time.monotonic()-start,1))
    scores=save(paths/'scores.npz',q=QUERY[pred],ids=INPUTS['ids'][pred],**outputs)
    stamp=note(receipt,dict(setup=pin,scores=scores,models=bank,job=os.environ['PBS_JOBID']))
    return sub,stamp
def manifest(bank,k,mode):
    root=BASE/bank/f'role{k}'
    mark=root/(mode+'.json')
    stamp=sha(mark);card=signed(mark,stamp)
    assert not card['labels']and card['roster']==ORDERS and card['competition']==PANEL
    assert card['code']==sha(nomination.__file__) and card['plan']==sha(PLAN)
    assert card['mode']==mode and card['role']==k and card['candidates']==WIDTH
    return stamp,card
def run(unit,bank,slot):
    global K,MODE,QUERY,AXIS,HELD,SOURCE,GROUP,INPUTS,STAMP,ROOT,DEST
    K=slot%4;MODE=['ind','joint'][slot//4]
    assert THREADS%4==0
    STAMP,card=manifest(bank,K,MODE)
    z,_=roster();here=z['fold']==K
    QUERY=z['q'][here];AXIS=z['axis']
    ROOT=BASE/unit/MODE/f'role{K}';DEST=MODELS/unit/MODE/f'role{K}'
    INPUTS=load(FAST/bank/f'role{K}'/(MODE+'.npz'),card['output'])
    np.testing.assert_array_equal(INPUTS['q'],QUERY)
    np.testing.assert_array_equal(INPUTS['ids'][:,:10],z['target'][here,slot//4])
    assert len(INPUTS['names'])==len(KINDS)*9
    assert all(str(x).startswith(KINDS[j//9]+'_')for j,x in enumerate(INPUTS['names']))
    assert np.all(np.diff(np.sort(INPUTS['ids'],axis=1),axis=1)>0)
    SOURCE=load(Path(os.environ['BEN'])/'inputs/bank_later.npz',LATER,['groups','fold','ok','pos','neg'])
    np.testing.assert_array_equal(np.flatnonzero(SOURCE['ok']),AXIS)
    assert (SOURCE['fold'][QUERY]==K).all() and np.all(np.diff(QUERY)>0)
    GROUP=SOURCE['groups'][QUERY]
    HELD=parts(GROUP)
    log('ASSIGNED',MODE,K,np.bincount(HELD))
    with mp.get_context('fork').Pool(4)as pool:
        proof=dict(pool.map(work,range(4)))
    pin=note(ROOT/'verified.json',dict(source=STAMP,parts=proof,group_disjoint=True,held_labels=0,
        code=sha(__file__),plan=sha(PLAN),inputs=ORDERS,job=os.environ['PBS_JOBID']))
    log('SEALED',K,MODE,pin)
if __name__=='__main__':
    with threadpool_limits(1,user_api='blas'):run(sys.argv[1],sys.argv[2],int(sys.argv[3])-1)
