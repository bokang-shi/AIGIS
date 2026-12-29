"""Scoring with sparse offers, labels restricted to an authorized development panel."""
from types import SimpleNamespace as Box
import csv
import numpy as np
from scipy.special import stdtrit

COUNTS=('a1','w1','a3','w3','a10','w10')


def result(panel,order):
    if order.ndim!=2 or len(order)!=len(panel.group) or order.shape[1]!=10:
        raise ValueError('Need exactly ten positions per address')
    a,w=panel.flags(order)
    n,m=panel.active,panel.weak
    h=a.sum(1)
    weak=w.sum(1)
    if np.any((h>n)|(weak>m)) or np.any(a&w):
        raise ValueError('Incomplete or repeated observations')
    win=(a*(m[:,None]-w.cumsum(1))).sum(1)
    equal=(n-h)*(m-weak)
    score=dict(map10=(a*a.cumsum(1)/np.arange(1,11)).sum(1)/np.maximum(1,n),
        preference=(win+.5*equal)/np.maximum(1,n*m),hit10=(h>0).astype('f8'))
    for k in (1,3,10):
        score[f'a{k}']=a[:,:k].sum(1)
        score[f'w{k}']=w[:,:k].sum(1)
    return score


def table(path,rows):
    if not rows or path.exists():
        raise ValueError('Duplicate or empty table')
    columns=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=columns,delimiter='\t',lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def summarize(panel,s,take):
    n=panel.active
    w=panel.weak
    positive=take&(n>0)
    mixed=positive&(w>0)
    def mean(key,pick):
        return s[key][pick].mean() if pick.any() else None
    return dict(queries=take.sum(),positive=positive.sum(),both=mixed.sum(),actives=n[take].sum(),
        weak=w[take].sum(),map10=mean('map10',positive),preference=mean('preference',mixed),
        hit1=mean('a1',positive),hit10=mean('hit10',positive),**{k:s[k][take].sum() for k in COUNTS})


def interval(x,group,pick):
    if not pick.any():
        return {}
    _,it,mass=np.unique(group[pick],return_inverse=True,return_counts=True)
    totals=np.bincount(it.ravel(),weights=x[pick])
    n=len(totals)
    total=int(mass.sum())
    y=totals.sum()
    average=y/total
    if n<2:
        return dict(delta=average,components=n)
    centered=totals-mass*average
    spread=np.sqrt(np.sum(centered**2)*n/(n-1))/total
    bound=spread*stdtrit(n-1,.975)
    large=np.argsort(-mass,kind='stable')[:min(3,n-1)]
    before=np.argsort(-totals,kind='stable')[:min(3,n-1)]
    return dict(delta=average,low=average-bound,high=average+bound,components=n,
        better=(totals>1.e-10).sum(),worse=(totals< -1.e-10).sum(),
        equal_component=(totals/mass).mean(),minimum=((y-totals)/(total-mass)).min(),
        omit_three_largest=(y-totals[large].sum())/(total-mass[large].sum()),
        omit_three_best=(y-totals[before].sum())/(total-mass[before].sum()))


def paired(panel,current,previous,pick):
    positive=pick&(panel.active>0)
    mixed=positive&(panel.weak>0)
    ms=interval(current['map10']-previous['map10'],panel.group,positive)
    ps=interval(current['preference']-previous['preference'],panel.group,mixed)
    first=interval(current['a1']-previous['a1'],panel.group,positive)
    return dict(queries=pick.sum(),positive=positive.sum(),both=mixed.sum(),
        map10=current['map10'][positive].mean() if positive.any() else None,
        prior=previous['map10'][positive].mean() if positive.any() else None,
        **ms,**{'preference_'+k:v for k,v in ps.items() if k in ('delta','low','high')},
        **{'hit1_'+k:v for k,v in first.items() if k in ('delta','low','high')},
        **{k:(current[k][pick]-previous[k][pick]).sum() for k in COUNTS})


def turnover(panel,order,origin):
    n=len(origin)
    key=np.arange(n,dtype='i8')[:,None]*32768
    def ids(x):return (key+x)[x>=0]
    overlap=np.isin(key+order,ids(origin))
    before=np.isin(key+origin,ids(order))
    adding=(order>=0)&~overlap
    dropping=(origin>=0)&~before
    shifted=(order!=origin).any(1)
    stats=dict(changes=int(shifted.sum()),changed_first=int((order[:,0]!=origin[:,0]).sum()),
               admitted=int(adding.any(1).sum()),new_at_one=int(adding[:,0].sum()))
    for suffix,ranks,take in [('gained',order,adding),('displaced',origin,dropping)]:
        hit,weak=panel.flags(ranks)
        stats[suffix]=int(take.sum())
        stats[suffix+'_active']=int((hit&take).sum())
        stats[suffix+'_weak']=int((weak&take).sum())
        stats[suffix+'_other']=int((~hit&~weak&take).sum())
    return stats


def offer_scope(panel,ids,origin):
    candidates=turnover(panel,ids,origin) if ids.shape[1]==10 else {}
    r=np.arange(len(ids),dtype='i8')[:,None]*32768
    entering=(ids>=0)&~np.isin(r+ids,(r+origin)[origin>=0])
    hit,weak=panel.flags(ids)
    gained=hit&entering
    old=hit&~entering
    return dict(n=len(ids),positions=(ids>=0).sum(),positive=hit.sum(),weak=weak.sum(),
        expanded=entering.sum(),gain=gained.sum(),weak_gain=(weak&entering).sum(),
        outside_positive=(gained.any(1)&~old.any(1)).sum(),positions_rescued=gained.any(1).sum(),**candidates)
