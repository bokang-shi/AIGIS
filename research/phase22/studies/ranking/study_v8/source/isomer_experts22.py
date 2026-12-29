"""Pair-conditioned selectivity regression over unfolded molecular counts.

All training comparisons are historical active versus measured weak on the
same compound. A block deletion identity gives held-scaffold residuals.
Only molecular and historical measurements influence a fit. A sparse
representation of all requested molecules shares no fitted information.
"""
from isomer_panels22 import *
from isomer_vocabulary22 import DESCRIPTORS,STEP
from scipy.linalg import cho_factor,cho_solve,solve
from scipy.stats import rankdata
import argparse
def inputs():
    p=LOCATION/'panel.json'
    card=file(p)
    for key,name in [('issuer','isomer_panels22.py'),('entry','extended_offer22.py'),('ledger','extended_pairs22.py')]:
        check(HERE/name,card[key])
    v=read(check(p.with_suffix('.npz'),card['slots']))
    for k,h in card['data'].items():assert sig(v[k])==h
    d=NS(**v)
    assert not np.any(d.training==len(d.address))
    assert np.all(d.address[d.training]<HISTORICAL)
    eq(d.address[d.probe],d.query+HISTORICAL)
    return d,sha(p)
def vectors(series,n):
    directory=LOCATION/'fingerprints'
    doc=file(directory/'complete.json')
    check(HERE/'isomer_vocabulary22.py',doc['config']['code'])
    assert doc['config']['addresses']==series and doc['config']['fields']==list(DESCRIPTORS)
    items=[]
    for j,k in enumerate(sorted(doc['files'])):
        header=directory/k
        info=file(check(header,doc['files'][k]))
        assert info['config']['parameters']==doc['config']and info['config']['start']==j*STEP
        items.append(check(header.with_suffix('.npz'),info['arrays']))
    all_={}
    for label in ('paths','stereo','family','torsions'):
        count=doc['counts'][label]
        sizes=np.empty(n,'i4')
        index=np.empty(count,'u8'if label=='torsions'else'u4')
        value=np.empty(count,'u2')
        j=0
        for i,f in enumerate(items):
            t=read(f,label+'_size',label+'_index',label+'_count')
            x,a,b=list(t.values())
            assert int(x.sum())==len(a)==len(b)
            sizes[i*STEP:i*STEP+len(x)]=x
            index[j:j+len(a)]=a
            eq(index[j:j+len(a)],a)
            value[j:j+len(a)]=b
            j+=len(a)
        assert j==count
        # An exact bijection on descriptor identifiers. The kernel never
        # uses document frequency, receptor IDs or the total dimension.
        vocabulary=np.unique(index)
        dst=np.empty(count,'i4')if index.dtype.itemsize==8 else index.view('i4')
        for i in range(0,len(index),262144):
            sl=slice(i,i+262144)
            col=np.searchsorted(vocabulary,index[sl])
            dst[sl]=col
        ptr=np.r_[0,sizes.cumsum()].astype('i4')
        arr=csr_matrix((value,dst,ptr),shape=(n,len(vocabulary)),copy=False)
        assert arr.nnz==count and arr.has_canonical_format
        all_[label]=arr
        del value,index,dst,ptr,vocabulary
        gc.collect();memory('loaded '+label)
    atoms=np.vstack([read(f,'atoms')['atoms']for f in items]).astype('f')
    assert len(atoms)==n
    return all_,atoms,sha(directory/'complete.json')
def gram(data,atoms,both,n):
    # The denominator corresponds to the Tanimoto kernel of square-rooted
    # count vectors, including molecular chirality in all four channels.
    us=dict()
    for key,bank in data.items():
        x=bank[both]
        ids,back=np.unique(x.indices,return_inverse=True)
        x=csr_matrix((np.sqrt(x.data,dtype='f'),back.ravel().astype('i4'),x.indptr),shape=(len(both),len(ids)))
        z=np.asarray(x.multiply(x).sum(1)).ravel()
        p=(x@x[:n].T).toarray()
        p/=(z[:,None]+z[None,:n]-p).clip(min=.00001)
        np.clip(p,0.,1.,out=p)
        # A missing torsion has no query-to-donor mass. The default
        # diagonal still yields the unit variance of the unobserved term.
        np.fill_diagonal(p,1.)
        us[key]=p
    from scipy.spatial.distance import cdist
    values=atoms[both]
    scale=np.array([7.,8.,1.25,.23,37.,1.6,2.2,1.5,3.5,1.8,2.,1.5,1.75,24.],'f')
    u=values/scale
    g=cdist(u,u[:n],metric='sqeuclidean').astype('f')
    us['descriptors']=np.exp(-.115*g)
    return us
def kernel(terms,powers):
    out=None
    for field,weight in zip(('stereo','family','paths','torsions','descriptors'),powers):
        if out is None:out=terms[field]*weight
        else:out+=terms[field]*weight
    assert abs(sum(powers)-1.)<1.e-5
    return out
def agreement(y,x):
    n=(y>0).sum()
    h=len(y)-n
    if not n or not h:return .5
    rank=rankdata(x)
    return float((rank[y>0].sum()-n*(n+1.)/2.)/(n*h))
def groups(x):
    tags,ix,num=np.unique(x,return_inverse=True,return_counts=True)
    return ix.ravel(),num
def inverse(g,weight,lamb):
    h=g.copy()
    h.flat[::len(h)+1]+=lamb/weight
    factor=cho_factor(h,lower=True,overwrite_a=True,check_finite=False)
    inv=cho_solve(factor,np.eye(len(h),dtype='f'),overwrite_b=True,check_finite=False)
    return inv
def blocked(inv,solution,y,ix,num):
    # Removing each complete block is exact with fixed kernel, penalty and
    # per-example weights. No evaluation label enters the diagnostic.
    resid=solution/np.diag(inv)
    for g in np.flatnonzero(num>1):
        ids=np.flatnonzero(ix==g)
        if len(ids)==len(y):return np.zeros_like(y)
        matrix=inv[np.ix_(ids,ids)]
        resid[ids]=solve(matrix,solution[ids],assume_a='pos',check_finite=False)
    return y-resid
def fit(y,scaffold,g,weighted=False,quality=False):
    n=len(y);ix,num=groups(scaffold)
    # A nonzero intercept kernel allows asymmetric historical prevalence.
    x=g+.16
    prior=(1.+(y>0).sum())/(2.+n)
    w=(np.maximum(1,num[ix])**(-.55)).astype('f')if weighted else np.ones(n,'f')
    inv=inverse(x[:n],w,.13 if not weighted else .075)
    solution=inv@y
    prob=x[n:]@solution
    if not quality:return prob
    left=blocked(inv,solution,y,ix,num)
    quality=agreement(y,left)
    # Held-scaffold diagnostic. Receiver alignment never affects the fit.
    brier=np.mean((left.clip(-1.,1.)-y)**2/4.)
    mean=np.full(len(prob),2.*prior-1.)
    var=(1.16-np.sum((x[n:]@inv)*x[n:],axis=1)).clip(0.,1.16)
    return NS(forecast=prob,auc=quality,brier=brier,mean=mean,variance=var,cv=left)
def restrict(y,scaffold,g,mask):
    if mask.sum()<LOWER or min((y[mask]>0).sum(),(y[mask]<0).sum())<MINORITY:
        return np.zeros(len(g)-len(y),'f'),False
    h=g[np.r_[mask,np.ones(len(g)-len(y),bool)]][:,mask]
    return fit(y[mask],scaffold[mask],h),True
def predict(data,atoms,train,test,y,scaffold,mask):
    n=len(y)
    assert len(train)==len(y)and (np.abs(y)==1).all()
    assert len(test)>0 and not np.intersect1d(train,test).size
    both=np.r_[train,test]
    c=gram(data,atoms,both,n)
    primary=kernel(c,[.41,.15,.18,.17,.09])
    core=fit(y,scaffold,primary,quality=True)
    focal=kernel(c,[.12,.26,.31,.06,.25])
    shape=fit(y,scaffold,focal)
    balanced=fit(y,scaffold,primary,weighted=True)
    sensitive,valid=restrict(y,scaffold,primary,mask)
    # Compact summary of the observed near class. Receptor-pair labels
    # are never inferred where an assay is missing.
    values=dict(regression=core.forecast,balanced=balanced,shape=shape,strict=sensitive,
                  uncertainty=core.variance,history=core.mean)
    measure={}
    for key,block in [('ensemble',primary),*c.items()]:
        b=block[n:]
        mean=b.mean(1)
        high=b.max(1);low=np.max(b[:,y<0],axis=1)
        upper=np.max(b[:,y>0],axis=1)
        weight=np.exp(21.*(b-high[:,None]))
        weight=weight/weight.sum(1,keepdims=True)
        values[key+'_closest']=high
        values[key+'_margin']=upper-low
        values[key+'_average']=weight@y
        if key=='ensemble':
            values['effective']=1./np.sum(weight**2,axis=1)
            values['peak_above_average']=high-mean
            values['signed_peak']=y[np.argmax(b,axis=1)]
    ix,num=groups(scaffold)
    quality=dict(n=n,positive=int((y>0).sum()),strict=int(mask.sum()),strict_valid=int(valid),
            blocks=len(num),maximum=int(num.max()),auc=core.auc,brier=core.brier)
    assert np.isfinite(np.stack(list(values.values()))).all()
    return values,quality,core.cv
def task(d,features,atoms,i):
    lo=slice(*d.ptr[i:i+2]);hi=slice(*d.requests[i:i+2])
    return predict(features,atoms,d.training[lo],d.probe[hi],d.polarity[lo].astype('f'),d.scaffold[lo],d.strict[lo])
def run(quick):
    d,manifest=inputs()
    v,atoms,stamp=vectors(manifest,len(d.address))
    n=len(d.pair)
    block=192
    ref=dict(program=sha(Path(__file__)),vocabulary=stamp,panel=manifest,training='historic_CP_disjoint',
             query_independent=True,block=block)
    if quick:
        for i in np.argsort(-np.diff(d.ptr))[:4]:
            a,b,c=task(d,v,atoms,i)
            log('dry',i,b);memory('dry')
        return
    part={};start=time.time()
    for j in range(0,n,block):
        p=LOCATION/'experts'/f'blk{j:06}.npz'
        file0=p.with_suffix('.json')
        last=min(n,j+block)
        if file0.exists():
            old=file(file0);assert old['description']==ref
            check(p,old['metrics']);part[file0.name]=sha(file0);continue
        values=defaultdict(list);stats=defaultdict(list);cv=[]
        for i in range(j,last):
            payload,quality,held=task(d,v,atoms,i)
            for f,a in payload.items():values[f].append(a)
            for f,b in quality.items():stats[f].append(b)
            cv.append(held)
        ix=slice(d.requests[j],d.requests[last])
        tr=slice(d.ptr[j],d.ptr[last])
        main=np.column_stack([np.concatenate(a)for a in values.values()]).astype('f')
        aux=np.column_stack([a for a in stats.values()]).astype('f')
        assert len(main)==ix.stop-ix.start and len(aux)==last-j
        npz(p,active=main,diagnosis=aux,held=np.concatenate(cv),labels=np.asarray(list(values)),metrics=np.asarray(list(stats)))
        report(file0,dict(description=ref,metrics=sha(p),interval=[j,last],predict=[ix.start,ix.stop],historical=[tr.start,tr.stop]))
        part[file0.name]=sha(file0)
        log('block',last,round(time.time()-start,2));memory()
    report(LOCATION/'experts/complete.json',dict(description=ref,files=part,calls=len(d.query),pairs=n))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--quick',action='store_true')
    run(p.parse_args().quick)
