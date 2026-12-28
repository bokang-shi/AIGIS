"""Four omissions of the earlier model. Same estimator and loss as carrier_fit20.

Every run obtains only permitted training labels for its chosen role and no
development predictions. A held query contributes neither an observation nor
a row in the LightGBM input matrix. No early stopping uses evaluation data.
"""
from pathlib import Path
import argparse, gc, json, os, re
import numpy as np
import lightgbm as lgb
from carrier_fit20 import SEED, HISTORY, ARMS, derivatives, objective, test, design
from earlier_inputs20 import EARLY, PRIOR, IDENTITY, FOLDS, N, START, need, check, sha, durable, fields, c

here = Path(__file__).resolve().parent
MODEL = '45727aaf2da5c76715ec778c2dd697eff66d2cec9bf6bbde06b2dd723469280b'
CODE = {'carrier_fit20.py': MODEL, 'carrier_features20.py': '5d87c977d78d1816eff121b52bc1016b14b536b73e5f2aa984fc675b98d22140',
        'carrier_loss20.cpp': '42e41ea0d6513bbf35a4088c29e86663d84a76ca6a70f0239499d258e497ad6d'}
ROOT = c.XX/'results/native'


def cache(folder, stamp, q):
    need(re.fullmatch(r'nEraBank/[0-9a-f]{16}/[0-9]+\.pbs-8',folder), 'Invalid census')
    data = c.note(ROOT/folder/'summary.json',stamp)
    src = here/'earlier_inputs20.py'
    need(not data['pilot'] and data['labels']==0 and data['n']==N and
         data['script']==sha(src) and data['inputs']==EARLY and data['alias']==IDENTITY and
         data['keys']==PRIOR and data['clock']=='earlier' and data['candidates']==2117 and
         tuple(data['folds'])==FOLDS and data['different'][0]==0 and
         folder.split('/')[1:]==[data['release'],data['job']], 'Incorrect census receipt')
    for a,b in [('rows','q'),('groups','groups'),('axis','eligible'),('cluster','cluster'),('assignment','fold')]:
        need(data[a]==c.sig(q[b]),'Census row or group mismatch')
    path = Path(os.environ['SCR'])/'native'/data['release']/data['job']/'earlier.npy'
    x = np.load(check(path,data['array']),allow_pickle=False,mmap_mode='r')
    need(x.shape==(N,2117,12,11) and x.dtype==np.float16 and data['first']==c.sig(x[:16]),
         'Incorrect feature layout')
    return x, data


def observations(q, role):
    keep=q['fold']!=role
    idx=np.flatnonzero(keep)
    left=q['q'][idx]
    need(len(left)==N-FOLDS[role] and (left>=START).all(),'Wrong training size')
    for k in ['groups','cluster','fold']:
        need(not np.isin(q[k][idx],q[k][~keep]).any(),'Omission violation')
    path=Path(os.environ['WORK'])/'resources/phase15_promotion_2026-12-20/witness/full/history.npz'
    # The file also contains prior predictions. Access the CSR labels and
    # fold identifiers only. Extract the selected training indices first.
    with np.load(check(path,HISTORY),allow_pickle=False) as z:
        f,g,b=z['fold'],z['group'],z['bank']
        need(f.shape==g.shape==b.shape==(21856,), 'Different role registry')
        c.eq(np.flatnonzero(b!=0),np.arange(START,21856))
        c.eq(f[q['q']],q['fold'])
        c.eq(g[q['q']],q['groups'])
        target=np.flatnonzero(z['eligible'])
        c.eq(target,q['eligible'])
        address=np.full(2637,-1,int)
        address[target]=np.arange(len(target))
        y=np.zeros((len(left),2117),'i1')
        counts={}
        for name,sign in [('pos',1),('neg',-1)]:
            ptr=z[name+'_indptr']
            n=ptr[left+1]-ptr[left]
            if name=='pos':need((n>0).all(),'Missing active report under complete axis')
            anchor=np.repeat(ptr[left],n)
            start=np.repeat(np.cumsum(n)-n,n)
            offsets=anchor+(np.arange(n.sum())-start)
            raw=z[name+'_indices'][offsets]
            need(raw.min()>=0 and raw.max()<len(address),'Malformed target address')
            need((z[name+'_data'][offsets]==1).all(),'Nonbinary signal')
            columns=address[raw]
            rows=np.repeat(np.arange(len(left)),n)
            # Some historical measured targets are not eligible for nomination.
            # Count these, exclude those cells before any subscript, and keep
            # the original full active count in the after-issuance evaluator.
            use=columns>=0
            c.eq(use,np.isin(raw,target))
            counts[name]=dict(total=len(raw),outside=int((~use).sum()),accepted=int(use.sum()))
            a,b=rows[use],columns[use]
            c.eq(target[b],raw[use])
            need(not np.any(y[a,b]),'Both signs in this training panel')
            y[a,b]=sign
            need(int((y==sign).sum())==len(a),'Duplicate signs')
        counts['without_available_active']=int((~(y>0).any(1)).sum())
        need((y>0).sum()>100 and (y<0).sum()>100,'Misaligned label availability')
    d=dict(q=left,group=q['groups'][idx],fold=q['fold'][idx],eligible=q['eligible'],y=y,counts=counts)
    return idx,d


def train(slot, source, stamp, pilot):
    need(1<=slot<=16,'Four methods by four omissions')
    role, offset=divmod(slot-1,4)
    mode=ARMS[offset]
    out=ROOT/os.environ['UNIT']/os.environ['REL']/os.environ['PBS_JOBID']/f'group{role}'/mode
    out.mkdir(parents=True,exist_ok=False)
    for key,pin in CODE.items():check(here/key,pin,lf=True)
    q=fields()
    mat,archive=cache(source,stamp,q)
    idx,d=observations(q,role)
    fn=objective()
    quality=test(fn)
    c.log('Projection',d['counts'])
    c.log('Training assignment',role,mode,len(idx),int((d['y']>0).sum()),int((d['y']<0).sum()))

    points=np.arange(len(idx))
    if pilot:points=points[::6]
    y=d['y'][points];group=d['group'][points]
    sizes=np.bincount(group)[group]
    weights=np.minimum(1.,(48./sizes)**.5)
    selected=(y!=0)if mode=='reports'else(y>0)
    count=selected.sum(1)
    w=(weights*(count>0)).astype('f')
    w*=len(w)/w.sum()
    truth=np.ascontiguousarray(selected/count[:,None].clip(min=1),dtype='f4')
    c.log('Objective',mode,'mass',float(w.sum()),'cells',truth.size)
    x=design(mat,idx[points],mode)
    del mat
    gc.collect()
    metrics=[]
    def grad(score,dataset):
        g,h,loss=derivatives(fn,score,truth,w,c.THREADS)
        metrics.append(float(loss.sum()/w.sum()))
        if len(metrics)%10==1:c.log('Progress',mode,len(metrics),metrics[-1])
        return g.ravel(),h.ravel()
    conf=dict(objective=grad,num_leaves=23,learning_rate=.17,lambda_l2=3.5,min_sum_hessian_in_leaf=2.5,
              min_data_in_leaf=16,max_delta_step=4.,verbosity=-1,num_threads=c.THREADS,seed=SEED,
              metric='None',force_col_wise=True,deterministic=True,max_bin=95,boost_from_average=False,
              bin_construct_sample_cnt=min(1500000,truth.size),feature_pre_filter=False)
    measured=y!=0
    # The sign fit never includes an unmeasured target. Reports-only remains
    # the role-blind comparator, including for the measured-only sign model.
    val=y[measured]
    xx=np.ascontiguousarray(x[measured])
    sw=(weights/(measured.sum(1).clip(min=1)))[:,None]
    sw=np.broadcast_to(sw,y.shape)[measured].astype('f')
    signconf=dict(conf,objective='binary',learning_rate=.065,max_delta_step=2.,min_data_in_leaf=40,
                  bin_construct_sample_cnt=len(xx),lambda_l2=4.5,boost_from_average=True)
    sdata=lgb.Dataset(xx,label=(val>0).astype('f'),weight=sw)
    sign=lgb.train(signconf,sdata,num_boost_round=4 if pilot else 118)
    sign.save_model(str(out/'sign.txt'))
    check_sign=lgb.Booster(model_file=str(out/'sign.txt'))
    c.eq(sign.predict(xx[:32],raw_score=True),check_sign.predict(xx[:32],raw_score=True))
    del sign,sdata
    trainset=lgb.Dataset(x.reshape(truth.size,-1),label=truth.ravel())
    model=lgb.train(conf,trainset,num_boost_round=5 if pilot else 74)
    model.save_model(str(out/'list.txt'))
    X0=x[0]
    c.eq(model.predict(X0,raw_score=True),lgb.Booster(model_file=str(out/'list.txt')).predict(X0,raw_score=True))
    need(metrics[-1]<metrics[0] and np.isfinite(metrics).all(),'No usable descent')
    note=dict(mode=mode,inputs=EARLY,history=HISTORY,curves=stamp,census=source,parent=MODEL,axis=c.sig(d['eligible'].astype('i2')),
              pilot=pilot,projection=d['counts'],script=sha(__file__),library=sha(here/'carrier_features20.py'),solver=sha(here/'carrier_loss20.cpp'),
              labels=c.sig(y),keys=c.sig(d['q'][points]),weights=c.sig(w),queries=len(y),cells=int(y.size),
              signs=len(val),positive=int((val>0).sum()),weak=int((val<0).sum()),
              training_roles=np.unique(d['fold'][points]).tolist(),omitted_role=role,groups=len(np.unique(group)),
              old_candidates=False,evaluation_labels=0,terms=x.shape[-1],loss=metrics,
              iterations=model.current_iteration(),check=quality,threads=c.THREADS,lgb=lgb.__version__,
              assets={k:sha(out/(k+'.txt'))for k in ('sign','list')})
    durable(out/'summary.json',note)
    c.log('PASS',mode,sha(out/'summary.json'),metrics[0],metrics[-1],note['assets'])


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('slot',type=int)
    p.add_argument('source')
    p.add_argument('stamp')
    p.add_argument('--pilot',action='store_true')
    a=p.parse_args()
    train(a.slot,a.source,a.stamp,a.pilot)
