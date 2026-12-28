"""Operating-point stability for fixed forecasts on the two original public cold splits."""
import history_read20 as archive
from history_read20 import h,old,DEST
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
METHODS=['AIGIS','Komet','ConPLex','with_relation','with_exposure','with_drug_edges','with_target_edges','relation','exposure']
SIZE=2048
def metric(tp,p,truth,n):
    return np.stack((tp/np.maximum(p,1),tp/np.maximum(truth,1),
           (tp*n-p*truth)/np.sqrt(np.maximum(p*(n-p)*truth*(n-truth),1.))),-1)
def axis(v):
    names,loc=np.unique(v,return_inverse=True)
    return len(names),loc.ravel()
def trial(engine,scores,y,weights,eligible):
    # Sort once. Weighted ties change only at the end of each score group.
    o,stop=engine
    w=weights[:,o]
    pos=(w*y[o]).cumsum(1)[:,stop]
    num=w.cumsum(1)[:,stop]
    total=num[:,-1:]
    yes=pos[:,-1:]
    denom=np.sqrt(np.maximum(1.,num*(total-num)*yes*(total-yes)))
    mcc=(pos*total-num*yes)/denom
    assert np.all(mcc.max(1)>0)
    j=np.argmax(mcc,axis=1)
    return scores[o[stop][j]]
def evaluate(scores,threshold,y,weights):
    cut=(scores[None,:]>=threshold[:,None]).astype('d')
    hit=(weights*cut*y).sum(1);total=(weights*cut).sum(1)
    stats=metric(hit,total,(weights*y).sum(1),weights.sum(1))
    return np.column_stack([stats,hit,total-hit,threshold])
def run(tag):
    import pair_points19 as p
    assert tag in ('protein','drug')
    z,cards,test=archive.lock(tag)
    official=old.get(DEST/tag/'signed.json')
    for name,hsh in official.items():assert h.sha(DEST/tag/name)==hsh
    out=h.LOCATION/'resampled'/tag
    assert not (out/'signed.json').exists()
    out.mkdir(parents=True,exist_ok=True)
    actual,y,hist,eligible,files=old.data(tag)
    assert cards['axes']==files
    v=len(y);n=int(z['tr'])
    from scipy.special import logit, expit
    forecast={name:hist[:,j]for j,name in enumerate(old.MODELS)}
    for arm in ('relation','drug_edges','target_edges','exposure'):
        values=np.mean([np.load(h.LOCATION/tag/(arm+'_'+str(s))/'forecast.npy').astype('d')for s in h.SEEDS],0)
        forecast[arm]=expit(values)
        forecast['with_'+arm]=expit(.5*(values+logit(hist[:,2].clip(1.e-5,1.-1.e-5))))
    labels,drug,target,signature=p.truth(tag,z)
    assert signature==old.get(DEST/tag/'review.json')['reviewed_public_file']
    order=[];cutoffs=[]
    for key in METHODS:
        allpred=forecast[key]
        assert np.array_equal(allpred[v:],test[:,cards['methods'].index(key)])
        m=eligible if key=='Komet'else np.ones(v,bool)
        o=np.flatnonzero(m);o=o[np.argsort(-allpred[o],kind='stable')]
        end=np.flatnonzero(np.r_[np.diff(allpred[o])!=0,True])
        op=o,end
        c=trial(op,allpred[:v],y,np.ones((1,v)),eligible)[0]
        assert abs(c-cards['selectors'][key]['archive'])<1.e-9
        order.append(op);cutoffs.append(c)
    pulls=[axis(z['connect'][z['drug'][n:]]),axis(z['t'][n:])]
    assert np.array_equal(z['connect'][z['drug'][n+v:]],drug)and np.array_equal(z['t'][n+v:],target)
    results=[];choices=[];equal=[]
    reference=forecast['Komet'][v:]
    for freq in (.1,.25,.4,.5,.6,.75,.9):
        for name in METHODS:
            f=p.budget(forecast[name][v:],freq);q=f.sum();hits=f@labels
            equal.append(dict(split=tag,method=name,fraction=freq,requested=q,active=hits,precision=hits/q,recall=hits/labels.sum()))
    rng=np.random.default_rng(55471)
    for effect in ('drug','protein','product'):
        values=[];checks=[]
        for start in range(0,SIZE,64):
            w=np.ones((64,len(labels)+v),'d')
            for label,(count,index) in zip(('drug','protein'),pulls,strict=True):
                if effect in ('product',label):
                    w*=rng.multinomial(count,np.full(count,1/count),size=len(w))[:,index]
            a=[];b=[]
            for idx,key in enumerate(METHODS):
                s=forecast[key]
                thr=trial(order[idx],s[:v],y,w[:,:v],eligible)
                a.append(evaluate(s[v:],thr,labels,w[:,v:]))
                b.append(evaluate(s[v:],thr,labels,np.ones_like(w[:,v:])))
            values.append(np.stack(a,1));checks.append(np.stack(b,1))
        for setting,parts in [('joint',values),('validation',checks)]:
            x=np.concatenate(parts,0)
            for base in ['Komet','AIGIS']:
                delta=x-x[:,METHODS.index(base):METHODS.index(base)+1,:]
                for j,key in enumerate(METHODS):
                    if key==base:continue
                    d=delta[:,j]
                    b=np.mean((d[:,0]>0)&(d[:,1]>0))
                    for col,stat in enumerate(['precision','recall','mcc','tp','fp']):
                        lo,mid,hi=np.quantile(d[:,col],[.025,.5,.975])
                        results.append(dict(tag=tag,groups=effect,scope=setting,replicates=len(d),method=key,
                          reference=base,joint_win=b,metric=stat,positive=(d[:,col]>0).mean(),lo=lo,median=mid,hi=hi))
            if setting=='validation':
                for j,key in enumerate(METHODS):
                    l,m,u=np.quantile(x[:,j,-1],[.025,.5,.975])
                    choices.append(dict(tag=tag,groups=effect,replicates=len(x),method=key,threshold=cutoffs[j],lo=l,median=m,hi=u))
        h.log('DRAWN',tag,effect,len(x))
    for name,table in [('paired',results),('budgets',equal),('thresholds',choices)]:old.table(out/(name+'.tsv'),table)
    h.note(out/'record.json',dict(code=h.sha(__file__),design=h.sha(h.HERE/'OPERATING.md'),parent=h.sha(DEST/tag/'signed.json'),tag=tag))
    h.note(out/'signed.json',{p.name:h.sha(p)for p in out.iterdir()if p.name!='signed.json'})
    h.log('SIGNED',tag,h.sha(out/'signed.json'))
if __name__=='__main__':
    import sys
    with h.threadpool_limits(1):
        archive.validate()
        for tag in sys.argv[1:]:run(tag)
