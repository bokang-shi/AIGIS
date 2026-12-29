"""Separate broad compound potency from target-specific selectivity.

Issue once using complete unlabelled forecasts. Test source row and
receptor reassignment separately. Normalise on fixed full prediction axes.
No receiving outcome or list of receiving measurements enters the issue.
"""
import sys
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from remix22 import load,controls,labels,centres,stamp,z,data,sha,write,say,HOME,PROJECTION,PANEL,PRIOR
from paired_dose22 import SEED

def forecasts():
    ref,h,dose=load()
    d=data()
    dose.update(controls(d))
    j=dose['targets']
    assert np.array_equal(j,d['targets']) and len(j)==215
    left=np.setdiff1d(np.arange(2607),j)
    u,p,v,b=[ref[k]for k in ('choice','paired','moleculeV','binary')]
    root=.70*z(u)+.30*z(h['ordinalN_Kd_Mean'])
    raw=.70*centres(p)+.30*centres(h['inverse_Ki_Mean'])
    shape=z(u)[:,j]
    top=np.sort(shape,axis=1)[:,-12:].mean(1,keepdims=True)
    chemical=expit(13.*(dose['maximum'][:,None]-.25))
    activation=expit(2.*(top-1.25))
    gate=(.2+.8*chemical)*(.35+.65*activation)
    broad=(.25+.75*chemical)*(.75+.25*activation)
    y=labels(d)['threshold']
    mu=y.mean(0)
    sd=y.std(0).clip(.30)
    prior=raw[:,j].copy()
    relative=z(prior)
    simple=dose['sim_threshold'].astype('d')
    adjusted=(simple-mu)/sd
    shuffled=(dose['scrambled_sim_threshold'].astype('d')-mu)/sd
    perm=np.random.default_rng(SEED+711).permutation(len(j))
    def apply(q):
        x=raw.copy()
        x[:,j]+=q
        return x
    t=(adjusted/sd).clip(-3,3)
    w=(shuffled/sd).clip(-3,3)
    constant=np.zeros_like(t)
    # The complete 2 by 2 contrast uses exactly the earlier scale.
    yield 'inverse_parent',raw
    for tag,c in [('native',t),('scrambled',w),('permuted',t[:,perm]),
                  ('absent',constant),('constant',((-mu/sd)/sd).clip(-3,3)[None,:]+constant),
                  ('average',t.mean(1,keepdims=True)+constant),('resid',t-t.mean(1,keepdims=True))]:
        yield 'effect_'+tag,apply(.92*gate*(c-.38*relative))
        yield 'unscaled_'+tag,apply(.92*gate*c)
        yield 'continuous_'+tag,apply(.92*broad*(c-.38*relative))
        yield 'uniform_'+tag,apply(.92*(c-.38*relative))
    # Separate potency from within-family spread. A transformation applied
    # identically to all candidate receptors cannot change reversal order.
    location=prior.mean(1,keepdims=True)
    scale=prior.std(1,keepdims=True)
    ligand=prior-location
    for key,base in [('screen',raw),('paired',centres(p)),('molecular',centres(v)),('binary',centres(b))]:
        m=base[:,j]
        for code,r in [('panel',m.mean(1,keepdims=True)),('global',base.mean(1,keepdims=True)),
                       ('upper',np.sort(m,axis=1)[:,-12:].mean(1,keepdims=True)),
                       ('difference',m.mean(1,keepdims=True)-base[:,left].mean(1,keepdims=True))]:
            x=raw.copy()
            x[:,j]=r
            yield 'anchor_'+key+'_'+code,x
            stream=centres(r)
            for a,name in [(.36,'mild'),(1.05,'full')]:
                yield 'compound_'+key+'_'+code+'_'+name,apply(a*stream)
    for tag,c in [('native',t),('scrambled',w),('permuted',t[:,perm]),('absent',constant),
                  ('mean',t.mean(1,keepdims=True)+constant),('centred',t-t.mean(1,keepdims=True)),
                  ('intercept',((-mu/sd)/sd).clip(-3,3)[None,:]+constant),
                  ('kernel',centres(dose['sim_first'].astype('d'))),
                  ('direct',z(dose['select_order'].astype('d')))]:
        for key,r in [('raw',relative),('centred',ligand),('profile',z(v[:,j]))]:
            for s,delta in [('light',.25),('strong',.65),('remove',1.)]:
                yield 'offset_'+tag+'_'+key+'_'+s,apply(broad*(c-delta*r))
        for key,s in [('small',.28),('medium',.65),('large',1.4)]:
            residual=gate*(c-.38*relative)
            yield 'gain_'+tag+'_'+key,apply(residual*(.92+s))
            yield 'move_'+tag+'_'+key,apply(.92*residual+s*centres(location))
        # Preserve potency and split target preferences between a historical
        # co-assay model and a ligand-conditioned dose profile.
        component=.45*z(v[:,j])+.55*c
        q=z(root[:,j])
        for key,blend in [('joint',0.),('mixture',.45),('chem',1.)]:
            out=raw.copy()
            out[:,j]=location+scale*(blend*q+(1.-blend)*component)
            yield 'region_'+tag+'_'+key,out
    # Reversal-sensitive contrast on the shared 215. No target-specific
    # query calibration uses knowledge of which receptors were assayed.
    turn=centres(v)
    score=turn[:,j]
    for key in ('sim_threshold','sim_quantile','sim_inferred','select_order','sim_first',
                'scrambled_sim_threshold','scrambled_sim_inferred'):
        a=dose[key].astype('d')
        for tag,correction in [('rank',z(a)),('common',centres(a)),('target',(a-mu)/sd),
                               ('joint',.6*z(a)+.4*z(raw[:,j]))]:
            for name,vote in [('sparse',.42*gate),('continuous',.8*broad),('all',.38)]:
                x=turn.copy()
                x[:,j]+=vote*(correction-z(score))
                yield 'delta_'+key+'_'+tag+'_'+name,x

def issue(tag):
    prefix=HOME/tag
    prefix.mkdir(parents=True,exist_ok=True)
    assert not (prefix/'issued.json').exists()
    pred={}
    for k,m in forecasts():
        assert k not in pred and np.isfinite(m).all()and m.shape==(573,2607)
        pred[k]=stamp(m)
    write(prefix/'issued.json',dict(source=sha(Path(__file__)),projection=PROJECTION,panel=PANEL,
          reference=PRIOR,predictions=pred,measurement_mask=False,held_labels=False,shape=[573,2607]))
    say('FULL',len(pred),sha(prefix/'issued.json'))

def grade(tag,label):
    import offset22 as bundle
    from profile_grade22 import verify,index,grade_new
    meta,h=verify(bundle,tag)
    ix=index()
    scores={}
    for k,x in forecasts():
        assert meta['predictions'][k]==stamp(x)
        scores[k]=x[ix]
    assert set(scores)==set(meta['predictions'])
    grade_new(label,{tag:h},scores)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        if len(sys.argv)==2:issue(sys.argv[1])
        else:grade(*sys.argv[1:])
