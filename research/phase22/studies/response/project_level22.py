"""Recombine independently fitted dose location and profile residuals.

Everything in this program before the grade function is determined on
the complete score grid. Aggregate scales across the frozen receiving
library are descriptive development calibration constants.
"""
import sys,json
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from remix22 import load,centres,stamp,z,data,sha,write,say,HOME,PROJECTION,PANEL,PRIOR
from migrate22 import transfer
from paired_dose22 import CARD
TRAIN='ecaaad7ba50bae2be8bc6aaf551c7dd2d9bb4228c81677d5460784a303af8933'
def estimates(name):
    path=HOME/name
    marker=path/'ready.json'
    meta=json.loads(marker.read_bytes())
    assert meta['code']==TRAIN and meta['source']==CARD and not meta['outcomes']
    for f,k in [('estimated.npz','estimates'),('training.json','history'),('internal.tsv','fit')]:
        assert sha(path/f)==meta[k]
    with np.load(path/'estimated.npz')as f:result={k:f[k].astype('d')for k in f.files}
    return result,sha(marker)
def forecasts(src):
    d=data()
    ref,h,dose=load()
    j=dose['targets'];assert np.array_equal(j,d['targets'])
    u,v,m=[ref[k]for k in ('choice','paired','moleculeV')]
    baseline=.70*z(u)+.30*z(h['ordinalN_Kd_Mean'])
    raw=.70*centres(v)+.30*centres(h['inverse_Ki_Mean'])
    top=np.sort(z(u)[:,j],axis=1)[:,-12:].mean(1,keepdims=True)
    chemical=expit(13.*(dose['maximum'][:,None]-.25))
    activation=expit(2.*(top-1.25))
    broad=(.25+.75*chemical)*(.75+.25*activation)
    w=z(raw[:,j])
    prior=raw.copy()
    response=centres(dose['sim_first'].astype('d'))
    prior[:,j]+=broad*(response-.65*w)
    link={}
    for key in ['sequence','biology','decoy']:
        a,g=transfer(d,d[key],True)
        link[key]=(a.T.copy(),g[None,:])
    link['average']=tuple(.5*link['sequence'][k]+.5*link['biology'][k]for k in (0,1))
    link['uniform']=(link['sequence'][0],np.ones((1,2607)))
    perm=np.random.default_rng(7119).permutation(len(j))
    dy=link['biology'][0][perm].copy()
    dy[:,j]=np.eye(len(j))
    link['reassigned']=dy,link['biology'][1]
    for branch in ['all','strict','random']:
        use={name[len(branch)+1:]:v for name,v in src.items() if name.startswith(branch+'_')}
        t=use['single_screen_mean80_one']
        if branch=='all':
            assert np.max(np.abs(t-dose['sim_first']))<1.e-5
        historical=centres(t)
        levels={a:centres(m)for a,m in use.items()if m.shape[1]==1}
        levels['raw']=historical.mean(1,keepdims=True)
        levels['combined']=np.mean([levels[k]for k in ('level_one','level_dose','level_order')],0)
        pres={key:centres(use[key])for key in ('screen_sign','screen_potency','screen_selectivity','screen_rank')}
        pres['contrast']=historical-historical.mean(1,keepdims=True)
        pres['chemical']=centres(use['single_screen_mean80_threshold'])
        base=raw.copy()
        base[:,j]+=broad*(historical-.65*w)
        for key,y in levels.items():
            for coeff in [.45,.88,1.55]:
                out=base+broad*link['sequence'][1]*coeff*y
                out[:,j]=base[:,j]
                yield f'{branch}_offset_{key}_{int(100*coeff)}',out
        for key in ['sequence','biology','decoy','average','uniform','reassigned']:
            mat,scale=link[key]
            for name in ['raw','level_activity','combined']:
                scalar=levels[name]
                out=raw+broad*scale*scalar
                yield branch+'_ligand_'+name+'_'+key,out
                out=base+broad*scale*scalar
                out[:,j]=base[:,j]
                yield branch+'_beyond_'+name+'_'+key,out
            if key in ('decoy','uniform')and branch=='random':continue
            for target in ['screen_potency','screen_selectivity','screen_sign','contrast']:
                share=pres[target]@mat
                for beta,score in [('raw',levels['raw']),('combined',levels['combined'])]:
                    r0=score+.36*share
                    rank=raw+broad*scale*(r0-.48*(w@mat))
                    yield branch+'_potency_'+key+'_'+target+'_'+beta,rank
                if key in ('biology','reassigned','sequence'):
                    delta=z(m[:,j])@mat
                    yield branch+'_delta_'+key+'_'+target,centres(m)+.45*broad*scale*(share-delta)
                    yield branch+'_query_'+key+'_'+target,baseline+.35*broad*scale*(share-z(baseline[:,j])@mat)
        if branch!='random':
            # Ligand ranking across kinases may depend on the level of broad
            # inhibition, even when angular profiles are uninformative.
            for key in ['raw','combined','level_activity','single_level_mean80_soft']:
                for outname,head in [('intercept',0.),('residual',pres['contrast']),
                                    ('rank',pres['screen_rank']),('order',pres['screen_selectivity'])]:
                    x=levels[key]+.4*head
                    if x.shape[1]==1:x=x+np.zeros_like(w)
                    y=raw+broad*link['average'][1]*((x-.45*w)@link['average'][0])
                    yield branch+'_carry_'+key+'_'+outname,y
def issue(source,tag):
    prefix=HOME/tag
    prefix.mkdir(parents=True,exist_ok=True)
    assert not (prefix/'issued.json').exists()
    src,seal=estimates(source)
    pred={}
    for k,m in forecasts(src):
        assert k not in pred and np.isfinite(m).all()and m.shape==(573,2607)
        pred[k]=stamp(m)
    write(prefix/'issued.json',dict(source=sha(Path(__file__)),projection=PROJECTION,panel=PANEL,
          estimates=seal,reference=PRIOR,predictions=pred,measurement_mask=False,held_labels=False,shape=[573,2607]))
    say('FULL',len(pred),sha(prefix/'issued.json'))

def grade(source,tag,label):
    import project_level22 as bundle
    from profile_grade22 import verify,index,grade_new
    meta,h=verify(bundle,tag)
    src,seal=estimates(source)
    assert seal==meta['estimates']
    ix=index();scores={}
    for k,x in forecasts(src):
        assert meta['predictions'][k]==stamp(x)
        scores[k]=x[ix]
    assert set(scores)==set(meta['predictions'])
    grade_new(label,{tag:h},scores)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        if len(sys.argv)==3:issue(*sys.argv[1:])
        else:grade(*sys.argv[1:])
