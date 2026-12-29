"""Within-target, within-ligand and exactly crossed observations, never arbitrary negatives."""
from types import SimpleNamespace as NS
import numpy as np
import family_metrics20 as met
from family_metrics20 import c

def quartet(x,prediction,conditions):
    # For each assay molecule, enumerate all observed complementary sign pairs.
    key=x.q.astype('i8')*100+x.role
    ids,index,n=met.groups(key)
    p=np.bincount(index,weights=x.y>0).astype('i8');w=n-p
    mass=p*w
    pairs=int(mass.sum());names=tuple(prediction)
    if pairs==0:
        return [dict(**conditions,scope=mode,measured=0,units=0,quartets=0,arm=k)for k in names for mode in ('any','same')]
    first=np.argsort(index,kind='stable')
    good=first[x.y[first]>0];weak=first[x.y[first]<0]
    group=np.repeat(np.arange(len(p)),mass)
    within=np.arange(len(group))-(mass.cumsum()-mass)[group]
    a=good[(p.cumsum()-p)[group]+within//w[group]]
    b=weak[(w.cumsum()-w)[group]+within%w[group]]
    c.eq(key[a],key[b]);c.eq(x.g[a],x.g[b])
    if not ((x.y[a]==1)&(x.y[b]==-1)&(x.t[a]!=x.t[b])).all():raise ValueError('incompatible signs')
    plus=np.where(x.t[a]<x.t[b],1,-1)
    lo=np.where(plus>0,a,b);hi=np.where(plus>0,b,a)
    tag=(x.role[a].astype('i8')*c.S+x.t[lo])*c.S+x.t[hi]
    values=np.stack(list(prediction.values()),axis=1).astype('d')
    levels=values[lo]-values[hi]
    out=[]
    for mode,group in [('any',tag),('same',tag+100*c.S*c.S*x.g[a].astype('i8'))]:
        result=met.conditional(group,plus,levels)
        mask=np.isin(group,result.group)
        n=len(result.group);m=int(result.weights.sum())
        coverage=dict(**conditions,scope=mode,measured=pairs,units=n,quartets=m,
             eligible=int(mask.sum()),proteins=len(np.unique(np.r_[x.t[lo[mask]],x.t[hi[mask]]])),
             receptor_pairs=len(np.unique(tag[mask])),molecules=len(np.unique(x.q[a[mask]])),
             groups=len(np.unique(x.g[a[mask]])),largest=int(result.weights.max(initial=0)))
        for j,name in enumerate(names):
            if not n:out.append(dict(**coverage,arm=name));continue
            i=np.lexsort((levels[:,j],group))
            start=np.flatnonzero(np.r_[True,(np.diff(group[i])!=0)|(np.diff(levels[i,j])!=0)])
            count=np.diff(np.r_[start,len(i)])
            h=np.add.reduceat((plus[i]>0).astype('i8'),start)
            ties=int(np.sum(h*(count-h)))
            score=result.values[:,j]
            wgt=result.weights
            wins=float(score@wgt)-.5*ties
            if ties>m or abs(wins-round(wins))>1.e-6:raise ArithmeticError('broken unit mass')
            mean=float(score.mean())
            if n>1:
                # The aligned receptor pair repeats across chemistry strata. Remove all
                # strata in that one pair before assessing sensitivity.
                extra=met.omit(score,result.group%(100*c.S*c.S),'omit')
            else:extra={}
            out.append(dict(**coverage,arm=name,wins=int(round(wins)),losses=m-ties-int(round(wins)),ties=ties,
                 mean=mean,weighted=float(np.average(score,weights=wgt)),**extra))
    return out
def check():
    q=np.repeat(np.arange(4),2)
    x=NS(q=q,g=np.repeat([3,3,2,1],2),role=np.zeros(8,'i4'),t=np.tile([1,2],4),
         y=np.array([1,-1,-1,1,1,-1,-1,1]))
    sample=quartet(x,dict(response=x.y,wrong=-x.y,additive=3*q+5*x.t),{})
    for r in sample:
        assert r['quartets']==(4 if r['scope']=='any'else 1)
        assert r['mean']==dict(response=1.,wrong=0.,additive=.5)[r['arm']]
        assert r['ties']==int(r['arm']=='additive')*r['quartets']
    mask=np.array([True,False,False,True,True,False,False,True])
    x=NS(**{k:y[mask]for k,y in vars(x).items()})
    report=quartet(x,dict(response=x.y),{})
    if sum(r['quartets']for r in report):raise ArithmeticError('unmeasured pair')
    return len(report)+len(sample)

def contrast(x,scores,names,meta):
    summary=[];effect=[]
    for tag,key in [('query',x.q.astype('i8')*100+x.role),('receptor',x.t),
                  ('group',x.g.astype('i8')*c.S+x.t)]:
        r=met.conditional(key,x.y,scores)
        uid,idx=np.unique(key,return_index=True);ix=idx[np.searchsorted(uid,r.group)]
        blocks=x.g[ix]if tag=='query'else x.component[ix]
        label='group'if tag=='query'else 'comp'
        cov=dict(**meta,panel=tag,units=len(ix),comparisons=int(r.weights.sum()),axis=label,blocks=len(np.unique(blocks)))
        values={k:r.values[:,j]for j,k in enumerate(names)}
        values['matched_avg']=(values['swap1']+values['swap2'])*.5
        extra=[v for k,v in values.items()if k.startswith('recip')]
        if extra:values['recip_avg']=np.mean(extra,axis=0)
        for name,y in values.items():
            if name.startswith('recip')and name!='recip_avg':continue
            macro=met.interval(y,blocks,'macro')
            weighted=float(np.average(y,weights=r.weights))if len(y)else None
            summary.append(dict(**cov,arm=name,pair_weighted=weighted,**macro))
            if name=='interaction':continue
            delta=values['interaction']-y
            row=dict(**cov,arm='interaction',control=name)
            row.update(met.interval(delta,blocks,'delta'));row.update(met.omit(delta,blocks,'omit'))
            if tag!='query':row.update(met.omit(delta,x.t[ix],'no_protein'))
            effect.append(row)
        delta=values['cavity']-values['random_region']
        row=dict(**cov,arm='cavity',control='random_region')
        row.update(met.interval(delta,blocks,'delta'));row.update(met.omit(delta,blocks,'omit'))
        if tag!='query':row.update(met.omit(delta,x.t[ix],'no_protein'))
        effect.append(row)
    return summary,effect
