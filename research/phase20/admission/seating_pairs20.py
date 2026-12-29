"""Explicit opposing-preference quartets and assignment sensitivity."""
from types import SimpleNamespace as NS
import numpy as np
import family_metrics20 as met
from family_metrics20 import c

def cross(ident,positive):
    ids,ix,n=met.groups(ident)
    p=np.bincount(ix,weights=positive,minlength=len(n)).astype('i8')
    w=n-p;mass=p*w
    if mass.sum()==0:
        z=np.empty(0,'i4')
        return z,z
    sort=np.argsort(ix,kind='stable')
    a=sort[positive[sort]];b=sort[~positive[sort]]
    group=np.repeat(np.arange(len(n)),mass)
    within=np.arange(len(group))-(mass.cumsum()-mass)[group]
    i=a[(p.cumsum()-p)[group]+within//w[group]]
    j=b[(w.cumsum()-w)[group]+within%w[group]]
    c.eq(ident[i],ident[j])
    if not positive[i].all()or positive[j].any():raise ValueError('sign order')
    return i,j

def omit_one(z,x,y,tag):
    both=np.unique(np.r_[x,y])
    if not len(both):return {}
    # Sum over each of the two endpoints, count identical endpoints just once.
    delete=lambda v:np.bincount(np.searchsorted(both,v),weights=z,minlength=len(both))
    hit=delete(x)+delete(y)
    eq=x==y
    hit-=np.bincount(np.searchsorted(both,x[eq]),weights=z[eq],minlength=len(both))
    drop=lambda v:np.bincount(np.searchsorted(both,v),minlength=len(both))
    n=drop(x)+drop(y)-drop(x[eq])
    valid=n<len(z)
    r=(np.sum(z)-hit[valid])/(len(z)-n[valid])
    return {tag+'_minimum':float(r.min())if len(r)else None,tag+'_distinct':len(both),
            tag+'_positive':int(np.sum(hit>0)),tag+'_negative':int(np.sum(hit<0))}

def summary(z,meta,groups=None):
    n=len(z)
    if not n:return {},[]
    genuine=z[:,0]
    controls=z[:,2:].mean(1)
    diff=genuine-controls
    null=z[:,2:].mean(0)
    h=dict(genuine=float(genuine.mean()),protein_swap=float(z[:,1].mean()),matched=float(controls.mean()),
       delta=float(diff.mean()),minimum=float(null.min()),maximum=float(null.max()),sd=float(null.std(ddof=1)),
       lower=int((genuine.mean()>null).sum()),wins=int((diff>0).sum()),losses=int((diff<0).sum()))
    if groups is not None:
        h.update(met.interval(genuine,groups,'genuine'));h.update(met.interval(diff,groups,'delta'))
        h.update(met.omit(diff,groups,'omit'));h['clusters']=len(np.unique(groups))
    profiles=[dict(**meta,replica=i,role=('observed'if i==0 else 'permutation'if i==1 else 'matched'),
            macro=float(t.mean()),units=n,delta=float(np.mean(genuine-t)))for i,t in enumerate(z.T)]
    return h,profiles

def dichotomy(x,meta,out):
    for group,key in [('query',x.q),('protein',x.t),('series',x.t+x.g.astype('i8')*c.S)]:
        y=met.conditional(key,x.y,x.scores)
        keys,first=np.unique(key,return_index=True)
        index=first[np.searchsorted(keys,y.group)]
        blocks=x.g[index]if group=='query'else x.component[index]
        header=dict(**meta,task=group)
        h,d=summary(y.values,header,blocks)
        c.eq(y.group,key[index])
        answer=dict(**header,units=len(index),pairs=int(y.weights.sum()),**h)
        if len(index):
            observed=y.values[:,0];null=y.values[:,2:].mean(1);delta=observed-null
            answer.update(weighted=float(np.average(observed,weights=y.weights)),
                          control_weighted=float(np.average(null,weights=y.weights)))
            if group!='query':answer.update(met.omit(delta,x.t[index],'drop_target'))
            if group=='series':
                answer.update(met.omit(delta,x.g[index],'drop_group'))
                answer.update(met.interval(delta,x.g[index],'chemical_delta'))
        out['preference'].append(answer)
        out['replicates'].extend(d)

def quad(x,meta,out):
    a,b=cross(x.q,x.y>0)
    if not (x.t[a]!=x.t[b]).all():raise ValueError('same receptor')
    direction=x.t[a]<x.t[b]
    lo=np.where(direction,a,b);hi=np.where(direction,b,a)
    pair=x.t[lo].astype('i8')*c.S+x.t[hi]
    value=x.scores[lo]-x.scores[hi]
    for name,code in [('opposing',pair),('same',pair+x.g[lo].astype('i8')*c.S**2)]:
        r,t=cross(code,direction)
        h=dict(**meta,task=name)
        base=dict(**h,observed=len(pair),quartets=len(r),units=len(np.unique(code[r])))
        if not len(r):
            out['quartets'].append(base);continue
        if np.any(x.q[lo[r]]==x.q[lo[t]]):raise ArithmeticError('identical molecules')
        c.eq(pair[r],pair[t])
        if name=='same':c.eq(x.g[lo[r]],x.g[lo[t]])
        two=x.q[np.r_[lo[r],lo[t]]]
        cells=np.r_[lo[r],hi[r]]
        scores=value[r]-value[t]
        good=(scores>0).astype('d')+.5*(scores==0)
        _,index,n=met.groups(code[r])
        first=np.unique(index,return_index=True)[1]
        y=np.column_stack([np.bincount(index,weights=v)/n for v in good.T])
        recognized=lo[r[first]]
        blocks=x.g[recognized]if name=='same'else None
        sheet,parts=summary(y,h,blocks)
        u=y[:,0]-y[:,2:].mean(1)
        sheet.update(omit_one(u,x.t[recognized],x.t[hi[r[first]]],'drop_target'))
        sheet.update(met.omit(u,pair[r[first]],'drop_pair'))
        sheet.update(omit_one(u,x.component[recognized],x.component[hi[r[first]]],'drop_component'))
        wins=int((scores[:,0]>0).sum());loss=int((scores[:,0]<0).sum())
        base.update(**sheet,wins_raw=wins,losses_raw=loss,ties_raw=len(r)-wins-loss,
           weighted=float(good[:,0].mean()),control_weighted=float(good[:,2:].mean()),
           molecules=len(np.unique(two)),proteins=len(np.unique(x.t[cells])),max_size=int(n.max()),
           pairs=len(np.unique(pair[r])),groups=len(np.unique(x.g[np.r_[lo[r],lo[t]]])))
        out['quartets'].append(base)
        out['replicates'].extend(parts)

def fixture():
    q=np.repeat(np.arange(4),2);y=np.array([1,-1,-1,1,1,-1,-1,1])
    t=np.tile([8,14],4);g=np.repeat([31,31,2,1],2)
    scores=np.stack([y,-y,q*6.+t,q-t],axis=1)
    x=NS(q=q,t=t,g=g,y=y,component=t+15,scores=scores)
    out=dict(quartets=[],preference=[],replicates=[])
    quad(x,{},out);dichotomy(x,{},out)
    a,b=out['quartets']
    if a['quartets']!=4 or b['quartets']!=1:raise ArithmeticError('quartet count')
    for z in (a,b):
        if (z['genuine'],z['matched'],z['protein_swap'])!=(1.,.5,0.):raise ArithmeticError('score')
    rng=np.random.default_rng(901)
    for _ in range(40):
        left=rng.integers(0,6,16);right=rng.integers(0,6,16);z=rng.normal(size=16)
        ref=min(z[(left!=v)&(right!=v)].mean()for v in np.unique(np.r_[left,right]))
        if abs(omit_one(z,left,right,'drop')['drop_minimum']-ref)>1.e-10:raise ArithmeticError('omission')
    return dict(quartets=a['quartets'],same=b['quartets'],deletions=40)
