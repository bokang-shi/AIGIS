"""Post-issue comparison of two ten-target slates on identical queries.

Arguments are numeric arrays supplied by an evaluator. No data source or
model is opened. Use 1 for measured active, -1 for measured weak and 0
for unreported. The active/weak denominators cover the complete target
axis. A missed opposing pair at a given cutoff receives half credit.
"""
import numpy as np
from scipy.special import stdtrit

N_RESAMPLES=4096
N_FLIPS=32768
def per_query(slates,positive,negative):
    y=np.asarray(slates)
    p=np.asarray(positive).reshape(-1)
    n=np.asarray(negative).reshape(-1)
    if y.shape!=(len(p),10)or n.shape!=p.shape or not np.isin(y,(-1,0,1)).all():
        raise ValueError('expected ten signed calls per query')
    a=y==1;w=y==-1
    if np.any(a.sum(1)>p)or np.any(w.sum(1)>n):
        raise ValueError('slate inconsistent with measured counts')
    hits=a.cumsum(1);miss=w.cumsum(1)
    denominator=np.maximum(1,p[:,None])
    ap=(a*hits/np.arange(1,11)).cumsum(1)/denominator
    choice=((a*(n[:,None]-miss)).cumsum(1)+.5*(p[:,None]-hits)*(n[:,None]-miss))/np.maximum(1,p*n)[:,None]
    return dict(ap=ap,choice=choice,active=hits,weak=miss,hit=(hits>0).astype('f8'),recall=hits/denominator)
def paired(first,second,groups):
    x=np.asarray(first,'f8');z=np.asarray(second,'f8')-x
    if z.ndim!=1 or len(groups)!=len(z)or not len(z)or not np.isfinite(z).all():raise ValueError('cohort')
    codes,i,n=np.unique(groups,return_inverse=True,return_counts=True)
    totals=np.bincount(i.ravel(),weights=z)
    m=len(codes);change=z.mean()
    result=dict(first=x.mean(),second=x.mean()+change,delta=change,n=len(z),groups=m,net=z.sum(),
       up=int((z>1.e-10).sum()),down=int((z< -1.e-10).sum()),gain=z.clip(min=0).sum(),loss=(-z).clip(min=0).sum(),
       positive=int((totals>1.e-10).sum()),negative=int((totals< -1.e-10).sum()),equal_group=(totals/n).mean())
    if m>1:
        radius=stdtrit(m-1,.975)*np.sqrt(m/(m-1))*np.linalg.norm(totals-n*change)/len(z)
        result.update(lo=change-radius,hi=change+radius)
        by=np.argsort(-totals,kind='stable')
        for count in (1,3):
            select=by[min(m-1,count):]
            result['remove'+str(count)]=totals[select].sum()/n[select].sum()
    return result
def resample(first,second,groups,names,allowed):
    # A common cluster sample is used across all candidate methods.
    unique,i=np.unique(groups,return_inverse=True);i=i.ravel();m=len(unique)
    if m<2:raise ValueError('too few groups')
    total=lambda x:np.bincount(i,weights=x,minlength=m)
    value=np.column_stack([total((second[key]-first[key])*allowed[key])for key in names])
    count=np.column_stack([total(allowed[key].astype('f8'))for key in names])
    combined=np.column_stack([value,count])
    rng=np.random.default_rng(4738297+m)
    out=[];k=len(names)
    for start in range(0,N_RESAMPLES,64):
        pick=rng.integers(m,size=(64,m),dtype='i4')
        w=np.bincount((pick+(np.arange(64)*m)[:,None]).ravel(),minlength=64*m).reshape(64,m)
        z=w@combined
        if np.any(z[:,k:]<=0):raise ValueError('empty metric draw')
        out.append(z[:,:k]/z[:,k:])
    lo,hi=np.quantile(np.vstack(out),(.025,.975),axis=0)
    # Symmetric-null sign flips are a sensitivity analysis on the fixed
    # forecasts. They do not recreate a fresh training or model search.
    rng=np.random.default_rng(585443+m);count_flips=np.zeros(k,'i8')
    for start in range(0,N_FLIPS,256):
        w=rng.integers(2,size=(256,m),dtype='i1')*2-1
        count_flips+=(np.abs(w@value)>=(np.abs(value.sum(0))-1.e-10)).sum(0)
    return {key:dict(lower=lo[j],upper=hi[j],draws=N_RESAMPLES,flips=N_FLIPS,
              p=(count_flips[j]+1)/(N_FLIPS+1))for j,key in enumerate(names)}
def compare(before,after,positive,negative,cluster,variants=None):
    y=np.asarray(before);z=np.asarray(after)
    p=np.asarray(positive);n=np.asarray(negative);g=np.asarray(cluster)
    if not np.array_equal(np.sort(y),np.sort(z))or not np.array_equal(y[:,0],z[:,0]):raise ValueError('changed list or leader')
    a,b=(per_query(u,p,n)for u in (y,z))
    eligible=p>0;mixed=eligible&(n>0)
    masks=dict(ap=eligible,choice=mixed,active=np.ones(len(p),bool),weak=np.ones(len(p),bool),hit=eligible,recall=eligible)
    subset=dict(all=np.ones(len(p),bool),multiple=p>1,mixed=mixed)
    if variants:subset.update(variants)
    profiles={}
    for name,rows in subset.items():
        effects={}
        for key,allowed in masks.items():
            mask=rows&allowed
            if not mask.any():continue
            for rank in range(1,11):
                if name!='all'and not ((rank==10 and key in ('ap','choice'))or(rank==3 and key in ('active','weak'))):continue
                effects[key+str(rank)]=paired(a[key][mask,rank-1],b[key][mask,rank-1],g[mask])
        profiles[name]=effects
    fields=dict(ap10=('ap',9),choice10=('choice',9),active3=('active',2),weak3=('weak',2))
    x,h=[{key:series[v][:,j]for key,(v,j)in fields.items()}for series in (a,b)]
    boot=resample(x,h,g,list(fields),{k:masks[v]for k,(v,j)in fields.items()})
    return dict(contrasts=profiles,resampled=boot)
def validate():
    observed=np.array([[1,0,-1,0,1,0,0,0,0,0],[0,-1,0,0,0,0,0,0,0,0]])
    out=per_query(observed,[2,1],[1,2])
    assert np.isclose(out['ap'][0,-1],.7)and out['choice'][0,-1]==.5
    assert out['choice'][1,-1]==.25 and out['choice'][1,0]==.5
    assert out['active'][0,2]==1 and out['weak'][0,1]==0
    return True
if __name__=='__main__':print('Verified',validate())
