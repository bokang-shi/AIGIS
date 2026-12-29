"""How broad is a chemical series' assay panel? Crossed distribution shift study."""
import numpy as np
from scipy.special import expit,logit
from base20 import *

NAME='series_a'
HERE=RUN/NAME
BACK=ROOT/'series20.py'
POLICY='series'

def calibrate(K,mass,positive):
    """Accelerated solve for a bank of RKHS binary regression problems."""
    reg=3.
    intercept=logit(positive.sum(0)/mass.sum(0))
    y=mass.max(1)**.5
    # Row-sum bound on the Hessian spectral radius after symmetrisation.
    L=reg+.25*np.max(y*(np.abs(K)@y))
    rate=1./L
    momentum=(1.-np.sqrt(rate*reg))/(1.+np.sqrt(rate*reg))
    old=np.zeros_like(mass)
    beta=old.copy()
    for k in range(720):
        residual=reg*beta+mass*expit(K@beta+intercept)-positive
        if k%20==0 and np.abs(residual).max()<1.e-7:break
        step=beta-rate*residual
        beta=step+momentum*(step-old)
        old=step
    err=float(np.max(np.abs(reg*old+mass*expit(K@old+intercept)-positive)))
    assert err<1e-4,(err,L,k,intercept)
    return old,intercept,err

def partition_weight(ligand,protein,chem,pclass,y,features,seed):
    _,di,dcount=np.unique(ligand,return_inverse=True,return_counts=True)
    _,ci,ccount=np.unique(chem,return_inverse=True,return_counts=True)
    di=di.ravel()
    ci=ci.ravel()
    # A chemical series can be measured on multiple targets even when
    # its individual members each carry a single measurement.
    def distinct(g,v):
        a=np.unique(np.c_[g,v],axis=0)
        return np.bincount(a[:,0])[g]
    n=dcount[di]
    nchem=distinct(ci,di)
    nt=distinct(ci,protein)
    nf=distinct(ci,pclass)
    nr=distinct(di,pclass)
    unique,cells,k=np.unique(np.c_[ci,protein],return_inverse=True,return_counts=True,axis=0)
    repeated=k[cells.ravel()]
    pending=(nt>1)&(nchem>1)
    panel=n>1
    # Multiplicity-aware comparison between first and independently repeated
    # support in a series. Vary exposure separately from the total mass.
    broad_series=(nt>=2)
    combined=(.5*panel+.5*broad_series)
    unit=1./n
    shallow=1./n/np.sqrt(nchem)
    other=1.-1./repeated
    # Conditional series evidence. Ask how many places in the complementary
    # part of each historical series diversify the same protein panel.
    novelty=np.log1p(np.maximum(0,nt-n))
    # All test-time features derive from the training rows. No test support
    # count or comparison outcomes are ever given to this estimator.
    rng=np.random.default_rng(seed)
    shuffle=broad_series.copy()
    for j in np.unique(n):
        ids=np.flatnonzero(n==j)
        shuffle[ids]=rng.permutation(shuffle[ids])
    chain=dict(all=unit,broad=unit*panel,series=unit*broad_series,
               parallel=unit*pending,series_family=unit*(nf>1),family=unit*(nr>1),
               replicated=unit*(repeated>1),independent=unit/repeated,
               new_test=unit*np.minimum(1.,novelty),distant=shallow,
               distant_broad=shallow*panel,distant_series=shallow*broad_series,
               independent_broad=unit*panel/repeated,
               exchange=unit*shuffle,
               broad_shift=unit*(panel+.5*other),series_both=unit*combined,
               sparse=unit*(n==1),single_series=unit*(nt==1))
    return list(chain),np.stack(list(chain.values()),axis=1)

def compute(task):
    tag,sd,c=task
    z,models=DATA[sd]
    i,j=cut(z["fold"],c)
    disjoint(z,i,j)
    folder=HERE/'fits'/tag
    key=f'{sd}_{c:02d}'
    p=folder/(key+'.npz')
    card=p.with_suffix('.json')
    cfg={'tag':tag,'cell':c,'seed':sd,'train':digest(i),'query':digest(j),
         'sign':digest(z['y'][i]),'views':VIEW_HASH,'source':CODE,'archive':FILES[tag]}
    if card.exists():
        r=get(card)
        assert r['config']==cfg and sha(p)==r['fit']
        return r
    fit,ti=np.unique(z['t'][i],return_inverse=True)
    ti=ti.ravel()
    held,where=np.unique(z['t'][j],return_inverse=True)
    names,w=partition_weight(z['drug'][i],z['t'][i],z['dc'][i],z['tc'][i],z['y'][i],VIEWS,sd*31+c)
    mass=np.zeros((len(fit),w.shape[1]))
    yes=np.zeros_like(mass)
    np.add.at(mass,ti,w)
    np.add.at(yes,ti,w*z['y'][i,None])
    g=proteins(VIEWS,fit)
    init=fields(g)
    init['align']=g['align']
    # Negative control replaces the context channels on observed proteins
    # only, within coverage strata. Unknown proteins remain missing.
    match=np.arange(len(VIEWS['linked']))
    loc=fit[VIEWS['linked'][fit]>0]
    loc=loc[np.argsort(VIEWS['meta'][loc,1],kind='stable')]
    rng=np.random.default_rng(703000+sd+c*1063)
    for block in np.array_split(loc,10):
        if len(block)>=2:
            order=rng.permutation(block)
            match[order]=np.roll(order,1)
    null={k:v[np.ix_(match,match)] if k!='align'else v for k,v in g.items()}
    for k,v in fields(null).items():init["moved_"+k]=v
    out={}
    scores={}
    err=0.
    for k,A in init.items():
        beta,offset,delta=calibrate(A[np.ix_(fit,fit)].astype('d'),mass,yes)
        out['b_'+k]=beta
        pred=A[np.ix_(held,fit)].astype('d')@beta
        scores[k]=pred[where.ravel()]
        err=max(err,delta)
    def combined(prefix):
        return scores[prefix+'function']+scores[prefix+'cavity']-scores[prefix+'control']
    v=combined('')
    if tag=='bindingdb':
        ref=models['initial'][j]+.60*(v[:,1]-v[:,0])
        # Independent CPU rebuild vs historical float32 GPU baseline.
        drift=float(np.max(np.abs(ref-models['reference'][j])))
        assert drift<.0035,(c,sd,drift)
    else:drift=0.
    col=lambda a:dict(zip(names,a.T,strict=True))
    def terms(f):
        return dict(series=f['series']-f['all'],parallel=f['parallel']-f['all'],
                    remote=f['distant_series']-f['distant'],
                    transfer=f['series_family']-f['all'],
                    family=f['family']-f['all'],exchange=f['exchange']-f['all'],
                    novel=f['new_test']-f['all'],replicated=f['replicated']-f['all'],
                    shift=f['broad_shift']-f['broad'],
                    diverse=f['distant_broad']-f['distant']-f['broad']+f['all'],
                    diversify=f['independent_broad']-f['independent']-f['broad']+f['all'],
                    independent=f['independent']-f['all'],
                    both=f['series_both']-f['all'],extremes=f['sparse']-f['single_series'])
    delta=terms(col(v))
    for k,A in [('align',scores['align']),('function',scores['function']),('moved',combined('moved_'))]:
        sub=terms(col(A))
        for name in ['series','remote','transfer','novel']:
            delta[name+'_'+k]=sub[name]
    val=np.column_stack(list(delta.values()))
    assert np.isfinite(val).all()
    save(p,train=i,test=j,fit=fit,offset=offset,matched=match,keys=np.array(names),names=np.array(list(delta)),x=val,**out)
    q={'config':cfg,'fit':sha(p),'key':key,'drift':drift,'residual':err,'rows':len(j),'model_terms':len(init)*len(names)}
    write(card,q)
    log("SOLVED",tag,sd,c,drift,err)
    return q

def run(tag):
    global VIEWS,VIEW_HASH,CODE,DATA
    VIEWS,VIEW_HASH=views(tag,BASIC+['linked','meta'])
    DATA=prepare(tag)
    CODE={k:sha(ROOT/k)for k in ('base20.py','series20.py','SERIES.md')}
    tasks=[(tag,sd,c)for sd in SEEDS for c in range(16)]
    start=time.time()
    # Single-cell diagnostic before beginning the other jobs.
    first=compute(tasks[0])
    with ProcessPoolExecutor(max_workers=THREADS) as pool:
        models=[first]+list(pool.map(compute,tasks[1:]))
    results={}
    for sd,(z,f)in DATA.items():
        names=[];x=None
        for c in range(16):
            q=array(HERE/'fits'/tag/f'{sd}_{c:02d}.npz',['test','x','names'])
            if not names:
                names=q['names'].tolist()
                x=np.full((len(z['y']),len(names)),np.nan)
            assert q['names'].tolist()==names and np.all(z['fold'][q['test']]==c)
            x[q['test']]=q['x']
        scores={k:f[k]for k in ('initial','reference','midpoint','point_base')}
        for key,val in zip(names,x.T,strict=True):
            scores[key]=f['midpoint']+.35*val
        scores['combined_policy']=f['midpoint']+.35*x[:,0]+.5*(f['point_base']-f['reference'])
        results[sd]=(z,scores)
    sign_report(tag,HERE,results,POLICY,CODE,models,['series','exchange','series_moved'])
    log("END",tag,time.time()-start)
if __name__=='__main__':
    with threadpool_limits(limits=1):
        for tag in sys.argv[1:]:run(tag)
