"""Transfer paired-dose selectivity into full endpoint distributions.

A receiving molecule is scored independently on the full axis. Selecting
which kinase evidence to transfer can depend on chemistry and estimated
historical affinity, never on a list of assayed targets or measured labels.
"""
import json,sys
from pathlib import Path
import numpy as np
from scipy.special import expit,ndtri
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from paired_dose22 import data,labels,kernels,routes,SEED,sha,write,say,z
from blend_dose22 import stamp,HOME,PRIOR

PROJECTION='2b0fc048a58ddfc1467753e2e61878b22b2fe4883292df98126b2de97ba97631'
PANEL='37bda277d563c8d44139ad58c80c144ed676f968d86662e49ccb5e4dc7cd354e'

def load():
    assert sha(HOME/'reference.npz')==PRIOR
    with np.load(HOME/'reference.npz')as f:before={k:f[k].astype('d')for k in f.files}
    a=HOME/'prRemix'
    assert sha(a/'projected.json')==PROJECTION
    proof=json.loads((a/'projected.json').read_bytes())
    assert not proof['outcomes'] and not proof['mask']
    assert sha(a/'projected.npz')==proof['predictions']
    with np.load(a/'projected.npz')as f:heads={k:f[k].astype('d')for k in f.files}
    a=HOME/'twinsA'
    assert sha(a/'ready.json')==PANEL
    rec=json.loads((a/'ready.json').read_bytes())
    assert sha(a/'transfer.npz')==rec['packet']and not rec['diagnostic_labels']
    with np.load(a/'transfer.npz')as f:dose={k:f[k]for k in f.files}
    return before,heads,dose

def norm(x):
    return ndtri((rankdata(x,axis=1)-.5)/x.shape[1])

def centres(x):
    return (x-x.mean())/max(x.std(),1.e-8)

def controls(d):
    k,v,x=kernels(d)
    y=labels(d)
    n=len(d['mol'])
    shuf=np.random.default_rng(SEED+359).permutation(n)
    s={a:b[shuf]for a,b in y.items()}
    out={}
    for key,pred in routes(k,v,x,np.arange(n),np.arange(n,len(x)),s,SEED,1,False):
        if key in ('sim_threshold','sim_inferred','sim_quantile'):
            out['scrambled_'+key]=pred.astype('f').astype('d')
    return out

def forecasts():
    before,h,dose=load()
    d=data()
    j=dose['targets']
    assert np.array_equal(j,d['targets']) and len(j)==215
    rnd=controls(d)
    assert np.array_equal(rnd['scrambled_sim_inferred'],dose['scrambled_sim_inferred'])
    dose.update(rnd)
    u,p,v,b=[before[k]for k in ('choice','paired','moleculeV','binary')]
    assert all(x.shape==(573,2607)for x in [u,p,v,b,*h.values()])
    ordn=h['ordinalN_Kd_Mean']
    ati=h['ordinalN_IC50_Margin']
    root=.70*z(u)+.30*z(ordn)
    assert np.isfinite(root).all()
    raw=.70*centres(p)+.30*centres(h['inverse_Ki_Mean'])
    rev=centres(v)
    binary=.65*z(b)+.2*z(ati)+.15*z(ordn)
    direct=.60*rev+.20*centres(h['turnover_Kd_Mean'])+.2*centres(h['turnoverN_IC50_Margin'])
    # Signals use a scalar known for all receiving molecules. A strong
    # predicted kinase profile raises confidence in the dose transfer.
    shape=z(u)[:,j]
    top=np.sort(shape,axis=1)[:,-12:].mean(1,keepdims=True)
    chemical=expit(13.*(dose['maximum'][:,None]-.25))
    activation=expit(2.*(top-1.25))
    gate=(.2+.8*chemical)*(.35+.65*activation)
    broad=(.25+.75*chemical)*(.75+.25*activation)
    t=np.asarray(dose['sim_threshold'],'d')
    assert t.shape==(573,215)
    # Explicit orientation from the two-dose study. The first component
    # estimates a margin and the second a rank. Neither is treated as Kd.
    joined=.45*z(t)+.35*z(dose['sim_inferred'].astype('d'))+.20*z(dose['select_order'].astype('d'))
    dose['united']=joined
    y=labels(d)['threshold']
    # Activity relative to a receptor-dependent historical background,
    # using no normalization across the receiving library.
    mu=y.mean(0)
    sd=y.std(0).clip(.3)
    dose['adjusted']=(t-mu)/sd
    dose['cleaned']=z(t)-.65*z(mu[None,:])
    dose['sim_projected']=z(t)+.35*z(dose['sim_first'].astype('d'))-.20*z(dose['sim_discordance'].astype('d'))
    yield 'original_distribution',root
    yield 'opposite_dist',direct
    yield 'binary_dist',binary
    yield 'screen_distribution',raw
    for tag,x in [('aligned',h['ordinal_Kd_Mean']),('reassigned',h['ordinalR_Kd_Mean'])]:
        yield 'ord_'+tag,.70*z(u)+.30*z(x)
    for name,w in [('query',root),('screen',raw),('binary',binary),('prior',rev),('direct',direct)]:
        block=w[:,j]
        w0=z(block)
        s=block.std(1,keepdims=True)
        # Coupling a distributional model with a kinase-specific reversal
        # head transfers only within-family variation, keeping its baseline.
        for tag,other in [('profile',rev),('other',raw),('turnover',direct)]:
            if other is w:continue
            r=z(other[:,j])-w0
            for kind,g in [('chem',broad),('select',activation)]:
                out=w.copy()
                out[:,j]+=.88*g*r*s
                yield name+'_'+tag+'_'+kind,out
        for key in ['sim_threshold','sim_quantile','united','scrambled_sim_threshold',
                    'adjusted','sim_projected','select_order','cleaned']:
            a=dose[key].astype('d')
            b0=z(a)
            delta=(b0-w0)
            medium=w.copy()
            medium[:,j]+=.56*gate*delta
            yield name+'_mild_'+key,medium
            strong=w.copy()
            strong[:,j]+=.88*broad*delta*s
            yield name+'_hard_'+key,strong
            if key not in ('united','sim_threshold','scrambled_sim_threshold','adjusted','select_order'):
                continue
            rank=w.copy()
            rank[:,j]+=.82*broad*(norm(a)-norm(block))*s
            yield name+'_rank_'+key,rank
            # Preserve potency differences between ligands through a shared
            # global scale, which the molecule-wise rank operator discards.
            if key in ('sim_threshold','scrambled_sim_threshold','adjusted'):
                integrated=w.copy()
                prior=mu if key!='adjusted' else 0.
                integrated[:,j]+=.92*gate*(np.clip((a-prior)/sd,-3.,3.)-.38*w0)
                yield name+'_slope_'+key,integrated
        for key in ('sim_threshold','united','scrambled_sim_threshold'):
            b1=z(dose[key].astype('d'))
            transfer=.45*z(rev[:,j])+.55*b1
            for version,amount in [('strong',1.),('guarded',.55)]:
                out=w.copy()
                out[:,j]+=amount*broad*(transfer-w0)*s
                yield name+'_exchange_'+version+'_'+key,out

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
    import remix22 as bundle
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
