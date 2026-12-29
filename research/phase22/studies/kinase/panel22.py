"""Learn top-ten utility on the measured panel but issue 424 scores for every molecule.

The baseline is a fixed function of nested affinity estimates. Contextual
correctors combine protein neighbourhoods and cross-study response evidence.
At no point is the measured target subset of a test compound an input.
"""
from pathlib import Path
import sys,os,json,time,gc
import numpy as np
import lightgbm as lgb
from scipy.special import softmax,expit
import approved22 as u
from io22 import note,log,save,sha,load,THREADS,provenance
from learn22 import library

def transfer(d,idx,group,study):
    # For learning rows the inner folds omit both source and chemistry.
    # For issue rows all eligible outer training examples can contribute.
    keep=np.ones((len(idx),len(d.y)),bool)
    if group is not None:
        keep&=d.inner
        keep&=(group[:,None]!=d.group)&(study[:,None]!=d.source)
    measured=np.isfinite(d.y).astype('f')
    z=np.nan_to_num(d.y,nan=0.).clip(-10.,110.)/100
    active=(z>.65).astype('f')
    count=active.sum(1)
    n=measured.sum(1).clip(1)
    # Separate score evidence from how often measurements were made.
    uncertainty=(active-.5)*measured
    res=[measured,active,z*measured,np.square(z)*measured,
         uncertainty/np.sqrt(1.+count[:,None]),active/(1.+count[:,None])]
    field=np.concatenate(res,axis=1).astype('f')
    alt=[]
    _,g,ng=np.unique(d.group,return_inverse=True,return_counts=True)
    g=g.ravel()
    a,b,c,r,h=[d.grams[name][idx]for name in u.VIEWS]
    for v,inv in [(a,14),(.6*b+.4*c,18),(.55*h+.45*r,19),(.36*a+.18*b+.12*c+.21*h+.13*r,46)]:
        w=softmax(np.where(keep,v*inv-.7*np.log(ng[g]),-1.e6),axis=1).astype('f')
        assert not np.any(w[~keep])
        mass,pa,m,s,se,rate=np.split(w@field,6,axis=1)
        base=mass+.022
        mean=m/base
        alt.extend([mass,pa/base,mean,np.sqrt(np.maximum(0.,s/base-mean**2)),se/base,rate/base])
    return alt

def block(d,train):
    if train:
        idx=d.tr;g=d.group;study=d.source;values=d.x;prior=d.anchor
    else:
        idx=d.te;g=study=None;values=d.v;prior=d.seed
    response=d.aux[idx]
    views=[values[:,:,j]for j in range(values.shape[2])]
    # Dose, contrast and measured fractions from separate historical bases.
    views+=[response[:,:,j]for j in range(response.shape[2])]
    views+=transfer(d,idx,g,study)
    panel=np.stack([prior,values[:,:,0],values[:,:,16],values[:,:,20],
                    response[:,:,0],response[:,:,12],response[:,:,18],response[:,:,3],
                    views[-5],views[-4]],axis=2)
    for layer in (panel[:,:,:4],panel[:,:,4:8]):
        views.extend([layer.min(2),layer.max(2),layer.std(2),layer.mean(2)])
    for a in (prior,values[:,:,0],values[:,:,16],response[:,:,12],response[:,:,18],views[-12]):
        pivot=-np.partition(-a,[0,2,9],axis=1)[:,[0,2,9]]
        views.extend([a-pivot[:,j:j+1]for j in (0,1,2)])
        order=np.argsort(-a,axis=1,kind='stable')
        views.append(np.log1p(np.argsort(order,axis=1,kind='stable')))
    return np.stack(views,axis=2).astype('f'),panel.astype('f')

def context(panel,relation):
    n,t,f=panel.shape
    a=relation.copy()
    np.fill_diagonal(a,-1.e5)
    ordered=np.argsort(-a,axis=1,kind='stable')
    out=[]
    temp=np.ascontiguousarray(panel.transpose(1,0,2)).reshape(t,-1)
    for limit,power in ((4,20),(28,9)):
        table=np.zeros_like(a)
        j=ordered[:,:limit];i=np.arange(t)[:,None]
        table[i,j]=softmax(a[i,j]*power,axis=1)
        ref=(table@temp).reshape(t,n,f).transpose(1,0,2)
        out.extend([ref,panel-ref])
    top=ordered[:,:2]
    out.extend([np.maximum(panel[:,top[:,0]],panel[:,top[:,1]])-panel])
    return np.concatenate(out,axis=2)

def risk(loss,y,groups,study,mask,start,fn):
    j,n=y.shape
    if n!=424 or not np.isfinite(start).all():raise ValueError('Incorrect panel')
    active=(y>65.)
    sign=np.ascontiguousarray(np.where(mask,active,-1),dtype='i1')
    m=active.sum(1).clip(1)
    denom=np.ascontiguousarray(m,dtype='d')
    _,si,sn=np.unique(study,return_inverse=True,return_counts=True)
    _,gi,gn=np.unique(groups,return_inverse=True,return_counts=True)
    wt=(1.+gn[gi.ravel()]/12)**(-.45)*sn[si.ravel()]**(-.42)
    # Explicitly address small response sets without showing the number of
    # actives to the predictor. All weights here affect training only.
    if loss=='sparse':wt*=np.sqrt(3./(2.+m))
    weight=np.ascontiguousarray(wt/wt.mean(),dtype='d')
    rec=dict(ap=(.025,0.,.075,.1),sparse=(.016,0.,.2,.12),broad=(.15,0.,.03,.06))
    if loss=='quantile':
        # Maximise the probability assigned to strong dose-adjusted responses.
        # Soft boundary => informative gradient even in low-signal screens.
        scaled=np.nan_to_num(y,nan=-1000.).clip(-110.,105.)
        obs=expit((scaled-64)/10.)**1.2*mask
        objective=obs/np.maximum(obs.sum(1,keepdims=True),.15)
        target=objective[mask]
        row=np.nonzero(mask)[0]
        strength=np.maximum(.01,objective.sum(1))*weight
        def quant(scores,data):
            s=np.full(mask.shape,-1.e5,'d')
            s[mask]=scores
            p=softmax(s,axis=1)[mask]
            diff=strength[row]*(p-target)
            curv=strength[row]*p*(1.-p)
            return diff*12.,curv*16.+.0001
        return quant
    def fn_grad(scores,data):
        a=np.full(mask.shape,-1.e5,'d')
        a[mask]=scores
        grad=np.empty_like(a);hess=np.empty_like(a)
        fn(j,n,10,THREADS,a.ctypes.data,sign.ctypes.data,denom.ctypes.data,weight.ctypes.data,
           *rec[loss],grad.ctypes.data,hess.ctypes.data)
        assert hess.min()>0 and np.isfinite(grad).all()
        return grad[mask],hess[mask]
    return fn_grad

def run(key,fold,mode):
    since=time.time()
    dest=u.OUTPUT/key/mode
    prefix=dest/fold
    confirm=prefix.with_suffix('.json')
    models=u.MODEL/key/mode/fold
    models.mkdir(exist_ok=True,parents=True)
    if confirm.exists():
        meta=json.loads(confirm.read_text())
        assert meta['code']==provenance(__file__)['code']
        assert all(sha(models/s)==v for s,v in meta['models'].items())
        assert sha(prefix.with_suffix('.npz'))==meta['packet']
        return
    d=u.inputs(fold)
    fn=library()
    x0,p0=block(d,True)
    v0,p1=block(d,False)
    mask=np.isfinite(d.y)
    graph=u.graph(d.reg,mode) if mode!='plain' else None
    x=x0[mask];v=v0.reshape(-1,v0.shape[-1])
    if graph is not None:
        x=np.concatenate([x,context(p0,graph)[mask]],axis=1)
        vv=context(p1,graph);v=np.concatenate([v,vv.reshape(len(v),-1)],axis=1)
    assert np.isfinite(x).all()and np.isfinite(v).all()
    log('START',fold,mode,x.shape,v.shape,len(d.tr),len(d.te))
    methods={};weights={};proof={}
    methods['anchor']=d.seed
    base=132094+u.b.FOLDS.index(fold)
    for seed,loss in enumerate(('ap','sparse','quantile','broad','ap','quantile')):
        steps=[60,155,270]
        opt=dict(learning_rate=.048 if seed<4 else .035,metric='None',num_threads=THREADS,
                 verbosity=-1,max_bin=74,max_depth=6,num_leaves=[13,16,21,24,32,15][seed],min_data_in_leaf=54,
                 min_sum_hessian_in_leaf=.35,lambda_l2=2.8,max_delta_step=1.1,force_col_wise=True,
                 feature_fraction=.64 if seed<4 else .38,deterministic=True,seed=base+135*seed)
        gain=[1.1,1.3,1.1,.4,0.,0.][seed]
        bias=[-4.,-4.6,0.,-4.,-4.,0.][seed]
        start=(d.anchor*gain+bias)
        data=lgb.Dataset(x,label=(d.y[mask]>65).astype('f'),init_score=start[mask].astype('d'))
        label=f'{loss}{seed}'
        objective=risk(loss,d.y,d.group,d.source,mask,start,fn)
        model=lgb.train(dict(opt,objective=objective),data,num_boost_round=max(steps))
        path=models/(label+'.txt')
        model.save_model(str(path))
        proof[label]=dict(gain=gain,bias=bias,loss=loss,steps=steps,settings=opt)
        weights[path.name]=sha(path)
        full=model.predict(v,raw_score=True,num_threads=THREADS).reshape(d.seed.shape)
        restored=lgb.Booster(model_file=str(path))
        np.testing.assert_array_equal(full.ravel()[:100],restored.predict(v[:100],raw_score=True,num_threads=1))
        for end in steps:
            score=full if end==steps[-1] else model.predict(v,num_iteration=end,raw_score=True,num_threads=THREADS).reshape(d.seed.shape)
            methods[f'{label}_{end}']=(score+gain*d.seed+bias).astype('f')
        log('FIT',label,round(time.time()-since,2))
    out=save(prefix.with_suffix('.npz'),idx=d.te,**methods)
    rec=note(confirm,dict(**provenance(__file__),fold=fold,mode=mode,models=weights,configuration=proof,
        mask_before_issue=False,packet=out,n=len(d.te),train=len(d.tr),eligible=int(mask.sum()),cols=x.shape[-1],
        nested=u.NESTED,historical=u.DOSE,base=u.SCREEN,library=sha(Path(__file__).parents[1]/'native/utility22.cpp'),
        reference=sha(Path(__file__).parents[1]/'native/learn22.py'),seconds=time.time()-since))
    log('ISSUED',mode,fold,rec)

if __name__=='__main__':
    i=int(os.environ['SLOT'])-1
    run(sys.argv[1],u.b.FOLDS[i%4],sys.argv[2:][i//4])
