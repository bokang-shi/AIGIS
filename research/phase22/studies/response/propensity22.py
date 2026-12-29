"""Out-of-fold learning of broad inhibitory response and receptor residuals.

The training outcomes are two matched concentrations on 135 molecules. No
response from any of the 573 receiving compounds is used in model fitting.
The scaffold sensitivity retrains the complete two-dose model after removal
of source identities with nonempty scaffolds shared with the comparison.
"""
import sys,hashlib,os,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from scipy.optimize import nnls
from scipy.special import ndtri
from scipy.stats import rankdata
from scipy.linalg import solve
from sklearn.ensemble import ExtraTreesRegressor,RandomForestRegressor
from paired_dose22 import data,labels,kernels,SEED,sha,write,say,z,centred,evaluate,table,CARD,ROOT

HOME=ROOT/'results/response'
def train_set(d,hard):
    eligible=np.ones(len(d['groups']),bool)
    ids=np.unique(d['m'][~d['novel']])
    eligible[ids]=False
    assert not np.any(eligible[d['m'][~d['novel']]])
    assert eligible[d['m'][d['novel']]].all()
    active=np.flatnonzero(eligible[d['mol']]) if hard else np.arange(len(d['mol']))
    return active

def basis(d):
    base=labels(d)
    a,b=base['first'],base['second']
    both=.70*a+.30*b
    likelihood=.54*np.log(a/(1.-a))+.46*np.log(b/(1.-b))
    # Fit separate arms for dose-dependent shapes. A weak-looking ligand
    # at high concentration supplies evidence beyond the active cut.
    source={
      'one':a,'ten':b,'titration':both,'logit':likelihood,'threshold':base['threshold'],
      'inferred':base['inferred'],'select':z(both),'uncommon':base['quantile'],
      'activity':(a>.65).astype('d'),'soft':np.sqrt(a)*(.5+.5*np.sqrt(b)),
      'slack':np.maximum(0.,a-.35)+.3*np.maximum(0.,b-.45),
      'pulse':2.*a-b,
    }
    return source

def normal_raw(x):
    x=x.astype('d')
    return (x-x.mean())/max(x.std(),1.e-7)
def logit(v):return np.log(v.clip(.0001,.9999)/(1-v.clip(.0001,.9999)))

def weigh(k,t,x):
    num=len(t)
    def block(a):
        a0=a[np.ix_(t,t)]
        b=a[np.ix_(x,t)]
        b=b-b.mean(1,keepdims=True)-a0.mean(0)+a0.mean()
        return centred(a0),b
    for name,view in k.items():
        a,b=block(view)
        for ridge in ([.012,.08,.32,1.2] if name=='mean' else [.08]):
            w=solve(a+np.eye(num)*ridge,b.T,assume_a='pos').T
            w+=1./num
            assert np.allclose(w.sum(1),1.,atol=.0001)
            yield name+str(round(1000*ridge)),w
    c=k['mean'][np.ix_(x,t)]
    for width in [8,25,70]:
        w=np.exp(width*(c-c.max(1,keepdims=True)))
        yield 'local'+str(width),w/w.sum(1,keepdims=True)

def dataset():
    d=data()
    avg,views,x=kernels(d)
    banks={'mean':avg,'close':avg**2,'rbf':np.exp(4.*(avg-1.)),
           'dot':x@x.T/np.maximum(np.sqrt(np.sum(x**2,axis=1)[:,None]*np.sum(x**2,axis=1)),.001)}
    for i,v in enumerate(views):banks['fingerprint'+str(i)]=v
    # The projected linear kernel is positive-semidefinite in exact
    # arithmetic. Remove any residual single-precision asymmetry.
    for key,mat in banks.items():banks[key]=.5*(mat.astype('d')+mat.T.astype('d'))
    return d,banks,x

def estimates(d,banks,x,model,train,held,seed,trees):
    y=model
    yc={k:p[train]for k,p in y.items()}
    yy=yc['one']
    residual=yy-yy.mean(1,keepdims=True)
    background=residual.mean(0)
    centered=residual-background
    # Recovery of the inhibitor-specific location and dispersion can be
    # harder than the response ordering. Supply multiple targets.
    q={k:v.mean(1)for k,v in yc.items()}
    q.update({
      'active_count':np.log1p((yy>.65).sum(1)),
      'likelihood':logit((yy>.65).mean(1)*.96+.02),
      'top':np.sort(yy,axis=1)[:,-16:].mean(1),
      'heterogeneity':yy.std(1),
      'global_order':ndtri((rankdata(yy.mean(1))-.5)/len(train))})
    scalar=np.column_stack(list(q.values()))
    for name,w in weigh(banks,train,held):
        a=w@scalar
        for k,b in zip(q,a.T):
            if name.startswith(('local','fingerprint')) and k not in ('one','likelihood','top','soft','active_count'):continue
            yield 'level',name+'_'+k,b[:,None]
        if name in ('mean80','close80','mean320','rbf80','dot80','mean12','local25') or name.startswith('fingerprint'):
            for k,v in yc.items():
                if name!='mean80'and k not in ('one','select','uncommon','inferred'):continue
                yield 'screen',name+'_'+k,w@v
        if name=='mean80':
            # Learn residual ordering on leading response components,
            # with the additive receptor tendency carried separately.
            _,_,rot=np.linalg.svd(centered,full_matrices=False)
            for n in (3,9,23,49):
                yield 'screen','eigen'+str(n),background+(w@centered@rot[:n].T)@rot[:n]
    if trees:
        for key,n_estimators,width,head in [('extra',320,.015,ExtraTreesRegressor),
                                             ('tree',320,.15,RandomForestRegressor)]:
            base=np.column_stack([m[:,train] for k,m in banks.items()if k.startswith('fingerprint')]).astype('f')
            model=head(n_estimators=n_estimators,max_features=width,random_state=seed,n_jobs=3)
            v=np.column_stack([z(scalar,0),.6*z(yy),.6*yc['inferred']])
            model.fit(base[train],v)
            pred=model.predict(base[held])
            for name,b in zip(q,pred[:,:len(q)].T):yield 'level',key+'_'+name,b[:,None]
            yield 'screen',key+'_raw',pred[:,len(q):len(q)+215]
            yield 'screen',key+'_inferred',pred[:,len(q)+215:]

def fit(d,banks,x,src,keep,trees):
    n=len(d['mol'])
    groups=d['groups'][d['mol'][keep]]
    ids,inverse=np.unique(groups,return_inverse=True)
    folds=(np.random.default_rng(SEED).permutation(len(ids))%8)[inverse.ravel()]
    estimate={};deployment={};records=[]
    for f in range(9):
        held=keep[folds==f] if f<8 else np.arange(n,n+573)
        train=keep[folds!=f]
        assert not np.intersect1d(train,held).size
        if f<8:assert not np.intersect1d(groups[folds==f],groups[folds!=f]).size
        records.append(dict(split=f,n=len(train),held=len(held),
            train_hash=hashlib.sha256(train.astype('<i4').tobytes()).hexdigest(),
            test_hash=hashlib.sha256(held.astype('<i4').tobytes()).hexdigest()))
        for kind,key,pred in estimates(d,banks,x,src,train,held,SEED+f,trees):
            code=kind+'_'+key
            assert np.isfinite(pred).all()
            if f<8:
                estimate.setdefault(code,np.full((len(keep),pred.shape[1]),np.nan))[folds==f]=pred
            else:deployment[code]=pred
        say('PASS',f,len(train),len(held),len(estimate))
    assert set(estimate)==set(deployment)
    assert all(np.isfinite(a).all()for a in estimate.values())
    weights={};output={}
    report=[]
    for kind,score,y,feature in [
       ('level','activity',np.log1p(src['activity'][keep].sum(1)),lambda v:v),
       ('level','one',src['one'][keep].mean(1),lambda v:v),
       ('level','order',rankdata(src['one'][keep].mean(1)),lambda v:v),
       ('level','dose',src['inferred'][keep].mean(1),lambda v:v),
       ('screen','sign',src['threshold'][keep],centred),
       ('screen','potency',src['one'][keep],centred),
       ('screen','selectivity',src['select'][keep],centred),
       ('screen','rank',src['uncommon'][keep],z),
    ]:
        ids=[k for k in sorted(estimate)if k.startswith(kind+'_')]
        design=[feature(estimate[k]) for k in ids]
        target=feature(y) if kind=='screen'else y
        a=np.stack([v.ravel()for v in design],axis=1)
        center=a.mean(0);scale=a.std(0).clip(.000001)
        x0=(a-center)/scale
        r=normal_raw(target).ravel()
        ridge=np.sqrt(.04*len(x0))
        coefs,_=nnls(np.row_stack((x0,np.eye(x0.shape[1])*ridge)),np.r_[r,np.zeros(x0.shape[1])],maxiter=5000)
        assert coefs.sum()>.001
        out=kind+'_'+score
        # No moment of the receiving sample enters fit or centring of the stack.
        profiles=[feature(deployment[k])if kind=='level'else deployment[k]-deployment[k].mean(1,keepdims=True)for k in ids]
        if kind=='screen':
            for i,k in enumerate(ids):
                if score=='rank':profiles[i]=z(deployment[k])
                else:profiles[i]-=(estimate[k]-estimate[k].mean(1,keepdims=True)).mean(0)
        output[out]=sum(w*(v-m)/s for w,v,m,s in zip(coefs,profiles,center,scale)if w>0.)
        weights[out]={k:float(w)for k,w in zip(ids,coefs)if w>1.e-12}
        report.append(dict(stack=out,n=len(keep),components=len(ids),nonzero=int((coefs>1.e-12).sum()),
            stacking_correlation=float(np.corrcoef(x0@coefs,r)[0,1])))
    for key in ['screen_mean80_one','screen_mean80_select','screen_mean80_inferred','screen_mean80_threshold',
                'level_mean80_one','level_mean80_activity','level_mean80_soft','level_mean80_active_count']:
        output['single_'+key]=deployment[key]
    # Stamp the selected folds and predictor bank. Internal stacking fit
    # correlations describe training. They are not test estimates.
    return output,weights,records,report

def run(tag):
    path=HOME/tag
    path.mkdir(parents=True,exist_ok=True)
    assert not (path/'ready.json').exists()
    d,banks,x=dataset()
    src=basis(d);all_rows={};proof={};stats=[]
    for key,strict,shuffle in [('all',False,False),('strict',True,False),('random',False,True)]:
        idx=train_set(d,strict)
        used=src
        if shuffle:
            reverse=np.random.default_rng(SEED+502).permutation(len(idx))
            used={k:y[reverse]for k,y in src.items()}
        out,w,files,report=fit(d,banks,x,used,idx,True)
        for k,y in out.items():all_rows[key+'_'+k]=y
        stats.extend([dict(mode=key,**r)for r in report])
        proof[key]=dict(records=files,weights=w,compounds=len(idx),
             groups=len(np.unique(d['groups'][d['mol'][idx]])))
    table(path/'internal.tsv',stats)
    np.savez_compressed(path/'estimated.npz',**all_rows)
    write(path/'training.json',proof)
    write(path/'ready.json',dict(code=sha(Path(__file__)),outcomes=False,seed=SEED,source=CARD,
          estimates=sha(path/'estimated.npz'),history=sha(path/'training.json'),fit=sha(path/'internal.tsv')))
    say('SIGNED',sha(path/'ready.json'))

if __name__=='__main__':
    with threadpool_limits(limits=1):run(*sys.argv[1:])
