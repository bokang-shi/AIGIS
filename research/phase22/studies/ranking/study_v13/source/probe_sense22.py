"""Preference analysis after immutable, address-only predictions.

The performance unit is a mixed query. Every active versus weak pair
within it earns one, one-half or zero. All contacts and unknown-at-issue
positions remain explicit. No pair weighting favors large panels.
"""
import numpy as np
from scipy.special import expit,log_expit
from contest_metrics_late22 import paired
from types import SimpleNamespace as NS

def compare(p,y,groups,subsets,anchors=None):
    rows=p['rows'];ab=p['ab'];i,j=ab.T
    assert y.shape==rows.shape and np.isin(y,[-1,1]).all()
    assert np.all(rows[i]==rows[j])and np.all(p['target'][i]<p['target'][j])
    n=len(next(iter(groups.values())))
    ok=y[i]!=y[j]
    a,w=np.where(y[i[ok]]>0,i[ok],j[ok]),np.where(y[i[ok]]<0,i[ok],j[ok])
    assert (y[a]>0).all()and(y[w]<0).all()
    query=rows[a];paircount=np.bincount(query,minlength=n)
    active=np.bincount(rows[y>0],minlength=n);weak=np.bincount(rows[y<0],minlength=n)
    np.testing.assert_array_equal(paircount,active*weak)
    direct,observed,conditional,versus=p['point'].astype('f8').T
    event=log_expit(direct)
    composed=log_expit(observed)+log_expit(conditional)
    logp=np.logaddexp(event,composed)-np.log(2.)
    scores=dict(duel=.40*event+.60*versus,conditional=conditional,direct=direct,assay=observed,
           likelihood=logp,contrast=.58*logp+.42*versus)
    if anchors:scores.update(anchors)
    gaps={k:v[a]-v[w]for k,v in scores.items()}
    pair=(p['votes'][ok]*np.where(y[i[ok]]>0,1.,-1.)[:,None]).T
    sign,reported,ranking=pair
    gaps.update(signed=sign,report_pair=reported,active_pair=ranking,
           blend=.55*sign+.45*gaps['conditional'],factor=.65*sign+.35*ranking)
    if anchors:
        for key in ('graph','paired','combined','historical','graph_documented'):
            if key in anchors:gaps['blend_'+key]=.5*sign+.5*gaps[key]
    inside=p['positions']>=0
    requested=inside[a]&inside[w]
    missed=~inside[a]&~inside[w]
    missing=~requested
    # The old nominee order places an unoffered target behind any nominee
    # and awards half a win to two absent targets.
    gaps.update(original_order=np.where(requested,gaps['duel'],inside[a].astype('f')-inside[w].astype('f')),
         abstaining=np.where(requested,sign,0.),neutral=np.where(requested,gaps['duel'],0.))
    def avg(z,den):
        return np.bincount(query,weights=z,minlength=n)/den.clip(min=1)
    coverage={}
    stats={}
    scopes=dict(all=np.ones(len(query),bool),offered=requested,missing=missing,neither=missed,
          active_only=inside[a]&~inside[w],weak_only=inside[w]&~inside[a])
    signs={k:(v>0)+.5*(v==0)for k,v in gaps.items()}
    primary=next(iter(groups))
    for label,use in scopes.items():
        den=np.bincount(query[use],minlength=n);admit=den>0
        coverage[label]=dict(pairs=int(den.sum()),queries=int(admit.sum()),
                       complete=int((admit&(paircount==den)).sum()))
        measurements={k:avg(s*use,den)for k,s in signs.items()}
        masks=dict(all=admit)
        if label=='all':
            masks.update({k:v&admit for k,v in subsets.items()})
            mask=np.bincount(query[requested],minlength=n)>0
            masks['had_offer']=admit&mask
            masks['no_offer']=admit&~mask
        for key,on in masks.items():
            results={}
            if not on.any():continue
            for name,values in measurements.items():
                reference=measurements['conditional']
                candidates={unit:paired(reference[on],values[on],group[on])for unit,group in groups.items()
                       if unit==primary or key==label=='all'}
                results[name]=dict(conditional=candidates,
                       duel=paired(measurements['duel'][on],values[on],groups[primary][on]),
                       signed=paired(measurements['signed'][on],values[on],groups[primary][on]),
                       ties=int(((gaps[name]==0)&use&on[query]).sum()),micro=float(signs[name][use&on[query]].mean()))
                if anchors and 'combined'in anchors:
                    results[name]['combined']=paired(measurements['combined'][on],values[on],groups[primary][on])
            stats[label+'/'+key]=dict(n=int(on.sum()),pairs=int(den[on].sum()),estimates=results)
    pre=dict(active=int(active.sum()),weak=int(weak.sum()),rows=n,contacts=len(y),mixed=int((paircount>0).sum()),
             requested_pairs=len(ab),observed=int(inside.sum()),active_in=int(inside[y>0].sum()),
             weak_in=int(inside[y<0].sum()))
    return dict(roster=pre,coverage=coverage,results=stats)

def bridge(a,b,y,groups):
    # Both predictions are evaluated on exactly the same molecular requests.
    for key in ('rows','target','ab'):np.testing.assert_array_equal(a[key],b[key])
    i,j=a['ab'].T
    ok=y[i]!=y[j]
    query=a['rows'][i[ok]]
    offered=(a['positions']>=0)&(b['positions']>=0)
    scopes=dict(all=np.ones(len(query),bool),common=offered[i[ok]]&offered[j[ok]])
    n=len(next(iter(groups.values())))
    def compute(x,v):
        d=x['votes'][ok,0]*y[i[ok]]
        c=(x['point'][i[ok],2]-x['point'][j[ok],2])*y[i[ok]]
        z=dict(signed=d,conditional=c,blend=.55*d+.45*c)
        totals=np.bincount(query,weights=v,minlength=n)
        return {k:np.bincount(query,weights=((m>0)+.5*(m==0))*v,minlength=n)/totals.clip(min=1)for k,m in z.items()}
    out={}
    for key,mask in scopes.items():
        x=compute(a,mask);z=compute(b,mask)
        q=np.bincount(query[mask],minlength=n)>0
        out[key]={k:{name:paired(x[k][q],z[k][q],unit[q])for name,unit in groups.items()}for k in x}
    return out
