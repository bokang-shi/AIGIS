"""Learn a correction by worst donor regret for each clean study omission."""
from pathlib import Path
import sys,time,os,json,multiprocessing as mp
from threadpoolctl import threadpool_limits
import numpy as np
from scipy.special import expit,logsumexp
from scipy.optimize import minimize
from six19 import DESC,cut,load as panel
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'native'))
from io22 import HOME,SCR,THREADS,load,save,signed,note,log,sha
BASE=HOME/'results/choice'
TEMP=SCR.parent/'choice'
PLAN=Path(__file__).with_name('REGRET.md')
FORECASTS={'lVoteA':'925dead75cbb052c26a9ab039cca217173bcc77a91279abc9499a926c236fc92',
           'oPairA':'3f7adc4b983fb79983bf85181660036ecfec9b44a744ce7a9137cb75dbc39895'}
PRIMARY='ordinary_context_single_robust_0.08'
def packet(tag,keys):
    stamp=signed(BASE/tag/'issued.json',FORECASTS[tag])
    assert not stamp['labels']and stamp['requests']==DESC
    raw=load(TEMP/tag/'issued.npz',stamp['forecasts'])
    names=raw['names'].tolist()
    assert len(set(names))==len(names)==len(raw['score'])==stamp['fields']
    return {k:raw['score'][names.index(k)].astype(float)for k in keys}
def sources(d):
    heads=['pre','select','relative','p3']
    field=['logit','innovation','early_local','late_local','early_global','late_global']
    signatures=[prefix+'__'+k for prefix in heads for k in field]
    individuals=['individual__'+name+'__logit'for name in ['all_1','select_1','select_2','p3_1','p3_2','relative_1']]
    first=packet('lVoteA',signatures+individuals+['base'])
    pairs=packet('oPairA',['base']+[e+'__pool__'+g for e in ['same','other']for g in ('interaction','context','switch')])
    for v in [first,pairs]:np.testing.assert_array_equal(v.pop('base'),d.margin_ordinary)
    original={'ordinary':d.margin_ordinary,'historical':d.prior,'exposure':d.pool_contrast_standard_addition}
    for k in ['General','contrast_observation','contrast_pair_active','contrast_target_coupled','contrast_association',
              'contrast_pair_modulated','contrast_residual_standard','relative_standard','nodiff_standard']:
        original[k]=getattr(d,'margin_'+k)
    for k in ('reference','rectangle','absolute','relative'):
        v=getattr(d,'predict_'+k)
        original['dose_'+k]=v[:,0]-v[:,1]
    allvars=dict(**original,**first,**pairs)
    assert all(np.isfinite(x).all()and x.shape==(84842,)for x in allvars.values())
    out=np.column_stack(list(allvars.values())).clip(-20.,20.)
    sub=np.column_stack([d.ep,d.kind_kinase,d.kind_gpcr,(d.nearest-.4)*7]).astype(float)
    assert np.isfinite(sub).all()
    return out,list(allvars),sub,len(original)
def make(x,names,context,legacy,style):
    if style=='history':return x[:,:legacy]
    if style=='additive':return x
    a,b,c=[x[:,names.index(k)]for k in ['ordinary','pre__logit','pre__late_local']]
    voters=x[:,[j for j,k in enumerate(names)if k.startswith('individual__')]]
    inter=np.column_stack([context,np.tanh(np.abs(a)),np.tanh(np.abs(b)),np.tanh(np.abs(c)),
                  np.sign(a*b),np.sign(a*c),np.tanh(voters.std(1)),np.abs(np.sign(voters).mean(1))])
    vals=x[:,[names.index(k)for k in ['ordinary','historical','exposure','General','dose_absolute',
               'pre__logit','pre__early_local','pre__late_local','pre__late_global','pre__innovation',
               'select__logit','relative__logit','p3__logit','same__pool__switch','other__pool__switch']]]
    return np.column_stack([x,np.tanh(x),np.sign(vals),(inter[:,:,None]*np.tanh(vals[:,None,:])).reshape(len(x),-1)])
def loss(data,x,base,lam,frac,temp):
    y=data['sign'];i=data['ix'];d=data['doc'];w=data['w']
    a,b,s,sd=data['a'],data['b'],data['sw'],data['sdoc']
    arms=data['arms']
    def parts(m,derivative):
        v=m[i]*y
        metric=np.bincount(d,weights=w*np.logaddexp(0,-v),minlength=7)
        if frac:
            u=m[a]-m[b]
            metric=(1.-frac)*metric+frac*np.bincount(sd,weights=s*np.logaddexp(0,-u),minlength=7)
        if not derivative:return metric
        r=metric[arms]-baseline[arms]
        g=np.zeros(7)
        if temp:
            scale=logsumexp(r/temp)
            value=temp*(scale-np.log(len(r)))
            g[arms]=np.exp(r/temp-scale)
        else:
            value=r.mean()
            g[arms]=1./len(r)
        grad=np.bincount(i,weights=-(1.-frac)*w*y*expit(-v)*g[d],minlength=len(m))
        if frac:
            du=frac*s*expit(-u)*g[sd]
            grad+=np.bincount(b,weights=du,minlength=len(m))-np.bincount(a,weights=du,minlength=len(m))
        return value,grad
    baseline=parts(base,False)
    def evaluate(beta):
        v,g=parts(base+x@beta,True)
        return v+.5*lam*np.dot(beta,beta),x.T@g+lam*beta
    return evaluate
def train(arm):
    start=time.monotonic()
    d=SCREEN
    path=BASE/LABEL/f'arm{arm}.json'
    if path.exists():
        doc=signed(path,sha(path));assert doc['setup']==STUDY
        assert sha(path.with_suffix('.npz'))==doc['packet']
        return arm,sha(path)
    split=cut(d,arm);test=split.test
    use=np.unique(np.r_[split.i,split.a,split.b])
    assert not np.intersect1d(use,test).size and not np.intersect1d(d.scaffold[use],d.scaffold[test]).size
    assert not np.intersect1d(d.identity[use],d.identity[test]).size
    active=np.unique(d.doc[use])
    assert len(active)==5 and arm not in active
    def balance(w,j):
        mass=np.bincount(d.doc[j],weights=w,minlength=7)
        assert (mass[active]>0).all()
        return w/mass[d.doc[j]]
    data=dict(ix=np.searchsorted(use,split.i),sign=d.label[split.i].astype('d'),doc=d.doc[split.i],
        w=balance(split.w,split.i),arms=active,a=np.searchsorted(use,split.a),b=np.searchsorted(use,split.b),
        sw=balance(split.sw,split.a),sdoc=d.doc[split.a])
    out={};parameters={};logbook={}
    for style in ['history','additive','context']:
        x=make(RAW[use],NAMES,CONTEXT[use],LEGACY,style)
        val=make(RAW[test],NAMES,CONTEXT[test],LEGACY,style)
        np.testing.assert_allclose(val,-make(-RAW[test],NAMES,CONTEXT[test],LEGACY,style),atol=1.e-12,rtol=0.)
        scale=np.maximum(1.e-3,np.sqrt(np.average(x[data['ix']]**2,axis=0,weights=data['w'])))
        x=np.ascontiguousarray(np.clip(x/scale,-5,5))
        val=np.ascontiguousarray(np.clip(val/scale,-5,5))
        parameters['scale_'+style]=scale
        for anchor in ('ordinary','exposure'):
            raw=RAW[:,NAMES.index(anchor)]
            for target,r in [('single',0.),('joint',.38)]:
                for agg,t in [('pooled',0.),('robust',.009)]:
                    for lam in ([.08,.35,.014]if style=='context'else[.08]):
                        name='_'.join([anchor,style,target,agg,str(lam)])
                        fn=loss(data,x,raw[use],lam,r,t)
                        zeros=np.zeros(x.shape[1])
                        if not out or name==PRIMARY or (r>0 and t and lam==.08):
                            direction=np.random.default_rng(391).normal(size=len(zeros))
                            epsilon=1.e-6/np.linalg.norm(direction)
                            numeric=(fn(epsilon*direction)[0]-fn(-epsilon*direction)[0])/(2*epsilon)
                            np.testing.assert_allclose(numeric,np.dot(fn(zeros)[1],direction),atol=2.e-6,rtol=1.e-5)
                        fit=minimize(fn,zeros,jac=True,method='L-BFGS-B',options=dict(maxiter=90,ftol=1.e-10,gtol=1.e-6))
                        assert np.isfinite(fit.x).all() and np.isfinite(fit.fun) and fit.fun<=1.e-8
                        y=val@fit.x
                        parameters['coef_'+name]=fit.x
                        out[name]=raw[test]+y
                        if lam==.08:
                            out[name+'_conservative']=raw[test]+.35*y
                            out[name+'_boundary']=raw[test]+np.exp(-np.abs(raw[test]))*y
                        logbook[name]=dict(steps=int(fit.nit),loss=float(fit.fun),converged=bool(fit.success),
                                         grad=float(np.linalg.norm(fit.jac)))
        log('STAGE',arm,style,round(time.monotonic()-start,1))
    assert PRIMARY in out
    stamp=save(path.with_suffix('.npz'),test=test,names=np.array(list(out)),pred=np.stack(list(out.values())),**parameters)
    h=note(path,dict(setup=STUDY,packet=stamp,arm=arm,held=len(test),fit_choices=len(split.i),
               fit_contrasts=len(split.a),held_used=False,fit=logbook))
    log('CLOSED',arm,h,round(time.monotonic()-start,2))
    return arm,h
def run(label):
    global LABEL,SCREEN,RAW,NAMES,CONTEXT,LEGACY,STUDY
    LABEL=label;root=BASE/label;root.mkdir(parents=True,exist_ok=True)
    SCREEN=panel()
    RAW,NAMES,CONTEXT,LEGACY=sources(SCREEN)
    STUDY=dict(inputs=FORECASTS,source=DESC,columns=NAMES,worker=sha(__file__),plan=sha(PLAN),primary=PRIMARY)
    with threadpool_limits(max(1,THREADS//6),user_api='blas'):
        with mp.get_context('fork').Pool(6)as pool:
            receipts=dict(pool.map(train,range(1,7)))
    seal=note(root/'issued.json',dict(setup=STUDY,arms=receipts,held_used=False))
    log('ISSUED',seal)
if __name__=='__main__':run(sys.argv[1])
