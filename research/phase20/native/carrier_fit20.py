"""Fit the complete 2,117-way likelihood. No prior proposals or scores."""
from pathlib import Path
import argparse,ctypes,gc,os,subprocess
import numpy as np
from scipy.special import softmax,log_softmax
import lightgbm as lgb
from carrier20 import c,check,sha,need,census,ARCHIVE,destination
from carrier_features20 import features,ARMS
from contract20 import durable
from held_hash20 import HISTORY
SEED=12282026
here=Path(__file__).resolve().parent

def calibration():
    # This file also contains legacy predictions. Open no such fields.
    loc=Path(os.environ['WORK'])/'resources/phase15_promotion_2026-12-20/witness/full/history.npz'
    with np.load(check(loc,HISTORY),allow_pickle=False)as z:
        f,g,b=z['fold'],z['group'],z['bank']
        need(f.shape==g.shape==b.shape==(21856,),'Invalid role vector')
        c.eq(np.flatnonzero(b==0),np.arange(18324))
        train=(f!=0)&(b==0)
        t=np.flatnonzero(train)
        need(len(t)==13742 and not np.isin(g[train],g[f==0]).any(),'Group overlap')
        fp=z['fp']
        p=np.ascontiguousarray(fp[:,0]).view('V256').ravel()
        need(not np.isin(p[train],p[(f==0)&(b==0)]).any(),'Primary collision')
        ok=z['eligible'];eligible=np.flatnonzero(ok)
        need(ok.dtype==np.bool_ and len(eligible)==2117 and len(ok)==2637,'Invalid receiver count')
        address=np.full(len(ok),-1,int);address[eligible]=np.arange(len(eligible))
        y=np.zeros((len(t),len(eligible)),'i1')
        for name,sign in [('pos',1),('neg',-1)]:
            ptr=z[name+'_indptr'];cols=z[name+'_indices']
            take=np.repeat(train,np.diff(ptr))
            row=np.repeat(np.arange(len(t)),np.diff(ptr)[t])
            column=address[cols[take]]
            need(np.all(column>=0) and np.all(y[row,column]==0),'Ineligible or conflicting label')
            y[row,column]=sign
        c.eq([(y>0).sum(),(y<0).sum()],[13820,9661])
        return dict(q=t,fold=f[t],group=g[t],eligible=eligible,fp=fp[t],y=y)

def historical(d):
    p=c.STORE/'curve_A/ranks.json'
    grant=c.note(p,ARCHIVE)
    need(not grant['labels_opened'] and grant['archive']==c.PROFILES and grant['raw']==census.SIGNED,
         'Invalid training features')
    need(c.code(grant['script'].keys())==grant['script'],'Historical implementation changed')
    q=c.read(c.pin(c.OLDIN/'profiles/late_inputs.npz',c.PROFILES),'q','fold','eligible','fp')
    use=np.flatnonzero(q['fold']!=0)
    c.eq(q['fold'][use],d['fold']);c.eq(q['q'][use],d['q'])
    c.eq(q['eligible'],d['eligible']);c.eq(q['fp'][use,0],d['fp'][:,0])
    need(c.sig(q['q'])==grant['roster'] and len(q['q'])==18323,'Altered labels mapping')
    a=np.load(c.pin(c.CACHE/'curve_A/cache.npy',grant['cache']),mmap_mode='r')
    need(a.shape==(18323,2117,12,11)and a.dtype==np.float16,'Unexpected query layout')
    return a,use

def objective():
    name=Path(os.environ['TMPDIR'])/'loss.so'
    subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared','-fopenmp','-ffp-contract=off',
                    str(here/'carrier_loss20.cpp'),'-o',str(name)],check=True)
    lib=ctypes.CDLL(str(name))
    fn=lib.multinomial
    fn.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*6
    fn.restype=ctypes.c_int
    return fn

def derivatives(fn,z,y,w,threads):
    n,k=y.shape
    v=np.ascontiguousarray(z,dtype='f8').reshape(n,k)
    g=np.empty((n,k),'f');h=np.empty_like(g)
    loss=np.empty(n,'d')
    need(y.flags.c_contiguous and w.flags.c_contiguous and y.dtype==w.dtype==np.float32 and
         w.shape==(n,),'Invalid objective shapes')
    status=fn(n,k,threads,*(a.ctypes.data for a in (v,y,w,g,h,loss)))
    need(status==0 and np.isfinite(loss).all(),'Bad likelihood')
    return g,h,loss

def test(fn):
    rng=np.random.default_rng(SEED)
    z=rng.normal(size=(32,2117))
    z[0]=0;z[1]=1700;z[2]=0;z[2,0]=777;z[3]=-1999;z[3,1]=1.
    y=np.zeros_like(z,'f')
    y[:16,1]=1.;y[0]=0.;y[1]=1./z.shape[1];y[16:,:4]=.25
    w=np.linspace(0.,2.,len(z),dtype='f')
    grad,h,loss=derivatives(fn,z,y,w,c.THREADS)
    p=softmax(z,axis=1);lp=log_softmax(z,axis=1)
    # The truth tensor is float32. The analytical expectation uses unit mass.
    np.testing.assert_allclose(grad,w[:,None]*(p-y),atol=7e-8)
    np.testing.assert_allclose(h,w[:,None]*p*(1.-p),atol=7e-8)
    np.testing.assert_allclose(loss,-w*(y*lp).sum(1),atol=7e-8)
    g0,h0,u0=derivatives(fn,z,y,w,1)
    for x,q in zip((g0,h0,u0),(grad,h,loss)):c.eq(x,q)
    dz=rng.normal(size=z.shape);eps=1.e-4
    plus=derivatives(fn,z+eps*dz,y,w,1)[2]
    minus=derivatives(fn,z-eps*dz,y,w,1)[2]
    error=float(np.max(np.abs((plus-minus)/(2*eps)-(grad*dz).sum(1))))
    need(error<1e-5 and grad[2,1]<0<grad[2,0] and np.isfinite(grad).all()and (h>=0).all(),
         'Failed gradient check')
    return dict(queries=len(z),cells=int(z.size),gradient_error=error,thread_parity=True)

def design(mat,rows,mode):
    n=len(rows)
    dim=features(mat[rows[:1]],mode).shape[2]
    # Matrix materialized once on the complete receptor set, in molecular order.
    x=np.empty((n,c.S,dim),'f4')
    for i in range(0,n,96):
        sl=slice(i,i+96)
        x[sl]=features(mat[rows[sl]],mode)
        if i%2880==0:c.log('Inputs',mode,i,n,dim)
    return x

def train(mode,pilot):
    out=destination()
    fn=objective();quality=test(fn);c.log('Loss',quality)
    d=calibration()
    c.log('Roles',np.bincount(d['fold']),c.sig(d['q']))
    mat,idx=historical(d)
    points=np.arange(len(idx))
    if pilot:points=points[::32]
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
    note=dict(mode=mode,inputs=c.PROFILES,history=HISTORY,curves=ARCHIVE,axis=c.sig(d['eligible'].astype('i2')),
              pilot=pilot,script=sha(__file__),library=sha(here/'carrier_features20.py'),solver=sha(here/'carrier_loss20.cpp'),
              labels=c.sig(y),keys=c.sig(d['q'][points]),weights=c.sig(w),queries=len(y),cells=int(y.size),
              signs=len(val),positive=int((val>0).sum()),weak=int((val<0).sum()),
              training_roles=np.unique(d['fold'][points]).tolist(),omitted_role=0,groups=len(np.unique(group)),
              old_candidates=False,evaluation_labels=0,terms=x.shape[-1],loss=metrics,
              iterations=model.current_iteration(),check=quality,threads=c.THREADS,lgb=lgb.__version__,
              assets={k:sha(out/(k+'.txt'))for k in ('sign','list')})
    durable(out/'summary.json',note)
    c.log('PASS',mode,sha(out/'summary.json'),metrics[0],metrics[-1],note['assets'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=ARMS,required=True)
    p.add_argument('--pilot',action='store_true')
    options=p.parse_args()
    train(options.mode,options.pilot)

