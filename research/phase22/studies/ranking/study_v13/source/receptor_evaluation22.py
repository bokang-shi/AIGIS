"""Contrast weighted mixed-query preferences on fully measured opponents.

Every active versus weak pair for a query earns one, one-half or zero.
The macro mean gives each mixed query one vote, independently of panel size.
The pairwise rule need not imply one consistent ordering of unseen targets.
This measure does not substitute for original ten-target censored preference.
"""
from contest_metrics_late22 import paired
import numpy as np
PINS_EXACT={"full":["rkLigandA","373c7e332628eb5fc0a27afe8122acb237b267e6cec9dd1c3fbc907a2c5ebdfd"],"restricted":["rkLigandB","8439ae23b44c1d572117912bbf7395ab0cb56c61c56e8974578a686f6f818a9c"],"contacts":["rkLigandC","ea152860baf913f0b68a8df2f94969bc22e7689d2c2cadce3f27dbf127e0983b"],"chemistry":["rkLigandD","7caca963f39ef6e8dae290ac3823e57811fc99ec06d55c20b122cf926b3e9335"]}
def contrast(predictions,original,y,groups,subsets,legacy=None):
    base=original['ind'];ab=base['ab'];i,j=ab.T
    allq=base['rows'];n=len(next(iter(groups.values())))
    for x in [*predictions.values(),*original.values()]:
        for key in ('rows','target','ab'):np.testing.assert_array_equal(x[key],base[key])
    assert np.all(np.isin(y,[-1,1]))and np.all(allq[i]==allq[j])
    use=y[i]!=y[j]
    a=np.where(y[i[use]]>0,i[use],j[use]);b=np.where(y[i[use]]>0,j[use],i[use])
    assert (y[a]>0).all()and(y[b]<0).all()
    q=allq[a];size=np.bincount(q,minlength=n);ok=size>0
    active=np.bincount(allq[y>0],minlength=n);weak=np.bincount(allq[y<0],minlength=n)
    np.testing.assert_array_equal(active*weak,size)
    def signed(x):
        return x['votes'][use].astype('f8').T*y[i[use]][None,:]
    def delta(x):
        return x[a].astype('f8')-x[b].astype('f8')
    def issued(x):
        return np.bincount(q,weights=(x>0.)+.5*(x==0.),minlength=n)/size.clip(min=1)
    gaps={};ranges=dict(all=ok)
    for tag,m in original.items():
        old=delta(m['point'][:,2]);sign=signed(m)[0]
        gaps[tag+'_old']=old
        gaps[tag+'_opposed']=sign
        gaps[tag+'_prior']=.55*sign+.45*old
        p=m['positions']
        offered=(p[a]>=0)&(p[b]>=0)
        count=np.bincount(q[offered],minlength=n)
        ranges[tag+'_both']=(count>0)&ok
        ranges[tag+'_neither']=(count==0)&ok
    for family,x in predictions.items():
        broad,mixed=delta(x['point']).T
        pair,coverage,calibrated=signed(x)
        for label,values in [('broad',broad),('mixed',mixed),('pair',pair),('coverage',coverage),('calibrated',calibrated),
             ('aggregate',.23*(broad+mixed)+.18*(pair+coverage+calibrated))]:
            gaps[family+'_'+label]=values
    for name in ('ind','joint'):
        proposal=gaps[name+'_opposed']
        prior=gaps[name+'_prior']
        exact=gaps['full_coverage'];restricted=gaps['restricted_coverage']
        simple=gaps['chemistry_coverage']
        gaps[name+'_equal']=.5*(proposal+exact)
        gaps[name+'_chemistry']=.5*(proposal+simple)
        gaps[name+'_mix']=.5*(prior+exact)
        gaps[name+'_ensemble']=.25*(proposal+restricted+exact+simple)
        # Demand-driven fallback here uses only whether the two receptor
        # proposals are present in the earlier unlabelled shortlist.
        p=original[name]['positions'];has=(p[a]>=0)&(p[b]>=0)
        gaps[name+'_fallback']=np.where(has,proposal,exact)
        gaps[name+'_safe']=np.where(has,prior,.5*(restricted+simple))
    primary=next(iter(groups))
    references=['ind_old','ind_prior','ind_opposed','full_coverage']
    if legacy is not None:
        base0=delta(legacy['historical']);pure=delta(legacy['combined'])
        gaps['molecular']=base0;gaps['previous_combined']=pure
        references.extend(['molecular','previous_combined','ind_previous'])
        for name in ('ind','joint'):
            proposal=gaps[name+'_opposed'];prior=.5*(proposal+base0)
            gaps[name+'_previous']=prior
            gaps[name+'_molecular']=.5*(gaps[name+'_equal']+base0)
            gaps[name+'_dual']=.25*(base0+proposal+gaps['full_coverage']+gaps['chemistry_coverage'])
            gaps[name+'_forecast']=.5*(prior+gaps['full_coverage'])
            gaps[name+'_restricted']=.5*(prior+gaps['restricted_coverage'])
        for family in predictions:
            gaps[family+'_molecular']=.5*(base0+gaps[family+'_coverage'])
    ranges.update({k:v&ok for k,v in subsets.items()})
    values={k:issued(v)for k,v in gaps.items()}
    result={}
    for key,eligible in ranges.items():
        selected=np.flatnonzero(eligible);assert len(selected)>0
        out={}
        for name,score in values.items():
            matched={}
            for ref in references:
                matched[ref]={method:paired(values[ref][selected],score[selected],group[selected])
                       for method,group in groups.items()if method==primary or key=='all'}
            valid=eligible[q]
            sign=gaps[name]
            out[name]=dict(mean=float(score[selected].mean()),tie=int((sign[valid]==0).sum()),
                  micro=float(((sign[valid]>0)+.5*(sign[valid]==0)).mean()),paired=matched)
        result[key]=dict(queries=len(selected),pairs=int(size[selected].sum()),scores=out)
    return result
