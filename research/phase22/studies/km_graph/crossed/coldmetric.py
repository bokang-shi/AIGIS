import numpy as np
def axis_pairs(y,x,axis):
    order=np.argsort(axis,kind='stable')
    groups,begin,count=np.unique(axis[order],return_index=True,return_counts=True)
    a=y[order]
    pos=np.add.reduceat(a.astype('i8'),begin)
    hits=pos*(count-pos)
    both=np.flatnonzero(hits>0)
    if not len(both):return np.full((2,x.shape[1]),np.nan)
    left=[];right=[]
    for idx in both:
        rows=order[begin[idx]:begin[idx]+count[idx]]
        p=rows[y[rows]==1];n=rows[y[rows]==0]
        left.append(np.repeat(p,len(n)));right.append(np.tile(n,len(p)))
    l=np.concatenate(left);r=np.concatenate(right)
    values=np.sign(x[l]-x[r])*.5+.5
    counts=hits[both]
    macro=np.add.reduceat(values,np.cumsum(counts)-counts,axis=0)/counts[:,None]
    return np.stack((macro.mean(0),values.mean(0)))
def curves(y,x):
    if y.min()==y.max():return np.full((2,x.shape[1]),np.nan)
    order=np.argsort(-x,axis=0,kind='stable')
    ys=y[order].astype(float)
    values=np.take_along_axis(x,order,axis=0)
    edges=np.vstack((values[:-1]!=values[1:],np.ones(x.shape[1],bool)))
    # End-of-tie true/false positives and change in both counts.
    n,m=x.shape
    i,j=np.where(edges.T)
    tp=ys.cumsum(0)[j,i]
    fp=j+1-tp
    start=j==n-1
    prev=np.roll(tp,1)
    prev[np.roll(start,1)]=0.
    negprev=np.roll(fp,1)
    negprev[np.roll(start,1)]=0.
    diff=np.bincount(i,(fp-negprev)*(tp+prev)*.5,minlength=m)
    ap=np.bincount(i,(tp-prev)*tp/(j+1),minlength=m)
    return np.vstack((diff/(y.sum()*(n-y.sum())),ap/y.sum()))
METRICS=('auroc','ap','preference','weighted','ligand','weighted_ligand')
def stats(y,x,d,t):
    if x.ndim==1:x=x[:,None]
    out=[]
    for start in range(0,x.shape[1],96):
        sl=x[:,start:start+96]
        out.append(np.vstack([curves(y,sl),axis_pairs(y,sl,d),axis_pairs(y,sl,t)]))
    return np.concatenate(out,1).T
def assess(z,x,ids=None,seed=18331):
    if ids is None:ids=fold_id(z,seed=seed)
    metrics=[]
    assert len(z['y'])==len(x) and np.isfinite(x).all()
    for j in np.unique(ids):
        r=ids==j
        metrics.append(stats(z['y'][r],x[r],z['drug'][:len(x)][r],z['t'][:len(x)][r]))
    return np.stack(metrics)
