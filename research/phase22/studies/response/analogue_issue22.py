"""Transfer observed historical assay contrasts to the complete common receptor axis."""
from pathlib import Path
import time,os,json,sys
import numpy as np
from scipy.special import expit
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits
from concurrent.futures import ThreadPoolExecutor
import analogue22 as origin
from analogue22 import Q,T,sha,OUT,SCR,PLAN,SOURCE,THREADS,bank,log,note
METHODS=('local','consensus','short','first')
ENDPOINTS=('Ki','Kd','IC50','Mix')
VIEWS=('chemical','potency','target','ligand','joint','receptor','relabel','activity','shuffle','opposite')
def source(unit):
    n,pin,read=bank()
    path=OUT/unit/'verified.json';m=json.loads(path.read_bytes())
    assert m['config']==dict(code=sha(Path(origin.__file__)),cpp=sha(SOURCE),source=pin,plan=sha(PLAN),held_labels=0)
    def mapped(name):
        p=SCR/unit/name
        assert sha(p)==m['files'][name]
        return np.load(p,mmap_mode='r',allow_pickle=False)
    return read,n,sha(path),mapped('count.npy'),mapped('size.npy')
def similarity(method,n,dot,size):
    ans=np.empty((Q,n),'f')
    assert dot.shape==(Q,n,5) and size.shape==(n+Q,5)
    def work(first):
        end=min(first+8,Q)
        x=dot[first:end].astype('f')
        j=x/(size[None,:n,:]+size[n+first:n+end,None,:]-x).clip(1.)
        avg=j.mean(axis=2);lo=j.min(axis=2);hi=j.max(axis=2)
        if method=='first':
            v=j[:,:,0];k=18.
        elif method=='consensus':
            v=.50*avg+.35*lo+.15*hi;k=24.
        else:
            v=.42*avg+.26*j[:,:,0]+.19*j[:,:,1]+.13*hi
            k=18. if method=='local'else 37.
        ans[first:end]=np.exp(np.clip(k*(v-.5),-28.,20.))
    with ThreadPoolExecutor(max_workers=min(THREADS,8))as workers:list(workers.map(work,range(0,Q,8)))
    assert np.isfinite(ans).all() and (ans>0).all()
    return ans
def kernels(read):
    b=read('biology').astype('f')
    assert b.shape==(T,192)
    b=(b-b.mean(0))/b.std(0).clip(.0001)
    b/=np.linalg.norm(b,axis=1,keepdims=True).clip(.0001)
    x=b@b.T
    def graph(c,valid=None):
        z=c.copy();np.fill_diagonal(z,-np.inf)
        ix=np.argsort(-z,axis=1,kind='stable')[:,:24]
        u=np.take_along_axis(z,ix,1)
        w=np.exp(10.*(u-u.max(1,keepdims=True)))*np.clip(u,0.,1.)**2
        w=w/(w.sum(1,keepdims=True)+.05)
        if valid is not None:w[~valid]=0.
        return csr_matrix((w.ravel(),ix.ravel(),np.arange(0,ix.size+1,24)),shape=(T,T))
    out={'receptor':graph(x)}
    move=np.random.default_rng(703981).permutation(T)
    out['relabel']=graph(x[np.ix_(move,move)])
    k=read('pkind')==1
    # Compare the two historical concentrations on the same inhibition panel.
    t=read('pt')[k]
    desc=np.stack([read(key)[k]for key in ['pm','pdoc','amount','pk']],axis=1)
    _,addr=np.unique(desc,axis=0,return_inverse=True);addr=addr.ravel()
    for name,label in [('activity','inhibition'),('shuffle','shuffle')]:
        score=read(label)[k].astype('f')
        z=csr_matrix((score,(t,addr)),shape=(T,addr.max()+1)).toarray()
        c=csr_matrix((np.ones_like(score),(t,addr)),shape=z.shape).toarray()
        z=z/c.clip(1.)
        valid=c>0
        a=(z-z.sum(0)/valid.sum(0).clip(1))*valid
        a=(a-a.sum(1,keepdims=True)/valid.sum(1,keepdims=True).clip(1))*valid
        a=a/np.linalg.norm(a,axis=1,keepdims=True).clip(.0001)
        corr=a@a.T;overlap=valid.astype('f')@valid.T.astype('f')
        corr*=overlap/(overlap+32.)
        out[name]=graph(corr.astype('f'),valid.sum(1)>=12)
    return out
def centre(values,valid,g,precision):
    _,j=np.unique(g,return_inverse=True);j=j.ravel()
    w=precision*valid
    avg=np.bincount(j,weights=w*values)/np.bincount(j,weights=w).clip(1.e-9)
    n=np.bincount(j,weights=w)
    return ((values-avg[j])*np.sqrt(np.maximum(0.,n[j]-w)/(n[j]+.5))*valid).astype('f')
def data(read):
    m,t,d,e=[read(key).astype('i8')for key in ('m','target','doc','endpoint')]
    value=read('value').astype('f').clip(-4.,5.)
    sign=read('activity').astype('f')
    limit=read('limit')
    assert np.isin(sign,[-1,0,1]).all()and np.isin(limit,[-1,0,1]).all()
    valid=(limit==0)|(sign!=0)
    assert ((limit[~valid]*sign[~valid])==0).all()
    key=(d*4+e)*(len(np.unique(m))+len(m))+m
    assert m.max()<len(np.unique(m))+len(m)
    cell=key*T+t
    _,rev,c=np.unique(cell,return_counts=True,return_inverse=True)
    weight=1./c[rev.ravel()]
    prot=(d*4+e)*T+t
    a=centre(value,valid,key,weight);b=centre(value,valid,prot,weight)
    # Repeated measurements from one source share one unit of mass.
    precision=weight*np.where(limit==0,1.,.55)
    power=np.bincount(m,weights=precision)[m]
    precision*=np.power(1.+power/16.,-.38)
    # A second outcome intentionally strips broad effects from both partners.
    centred=centre(b,valid,key,weight)
    centered2=centre(a,valid,prot,weight)
    residual=.5*(centred+centered2)
    assert np.isfinite(residual).all()and np.any(residual)
    cols=np.stack([sign!=0,sign,valid,value*valid,b,a,residual],1).astype('f')
    return m,t,e,precision.astype('f'),cols
def issue(key,read,n,weights,raw,graphs):
    m,t,e,precision,cols=raw
    if key=='Mix':p=np.asarray([.87,1.,1.,.42],dtype='f')[e]
    else:
        # Borrow across the endpoints where a target would be unsupported.
        p=np.where(e==ENDPOINTS.index(key),1.,.135).astype('f')
    z=precision*p
    mass=np.bincount(t,weights=z*cols[:,2],minlength=T).astype('f')
    norm=np.bincount(t,weights=z*cols[:,0],minlength=T).astype('f')
    mean=np.bincount(t,weights=z*cols[:,3],minlength=T)/(mass+4.)
    odds=np.bincount(t,weights=z*cols[:,1],minlength=T)/(norm+4.)
    sums=[]
    # Sparse historical observations, dense query grid. No missing measurement
    # becomes a negative example, even if the receiving protein has no reports.
    for r in cols.T:
        design=csr_matrix((z*r,(t,m)),shape=(T,n))
        design.eliminate_zeros()
        a=np.empty((Q,T),'f')
        def local(first):
            block=slice(first,min(first+32,Q))
            a[block]=(design@np.ascontiguousarray(weights[block].T)).T
        with ThreadPoolExecutor(max_workers=min(THREADS,6))as pool:
            list(pool.map(local,range(0,Q,32)))
        sums.append(a)
    seen,votes,exposure,quantity,target,ligand,opposed=sums
    # A learned endpoint-specific background. The concept of a unit vote is
    # tied to a chemical similarity of .5 on the registered scale.
    ref=1.+.08*np.sqrt(mass)
    base=(quantity+ref*mean)/(exposure+ref)
    binary=(votes+ref*odds)/(seen+ref)
    amount=.72*base+.52*binary
    target_delta=target/(exposure+.45*ref)
    ligand_delta=ligand/(exposure+.45*ref)
    both=amount+.45*target_delta+.65*ligand_delta
    change=opposed/(exposure+.12*ref)
    forecasts=dict(chemical=binary,potency=amount,target=amount+.65*target_delta,
        ligand=amount+.65*ligand_delta,joint=both,opposite=both+1.6*change)
    for label,op in graphs.items():
        evidence=(quantity+.45*target+.65*ligand+.80*opposed)
        delta=(op@(evidence-exposure*mean).T).T
        support=(op@exposure.T).T
        forecasts[label]=both+.55*delta/(support+.6*ref)
    x=np.stack([forecasts[label]for label in VIEWS],axis=2).astype('f')
    assert x.shape==(Q,T,len(VIEWS)) and np.isfinite(x).all()
    return x
def run(unit,src,slot):
    start=time.monotonic();method=METHODS[slot]
    read,n,pin,dot,size=source(src)
    root=OUT/unit/method;root.mkdir(exist_ok=True,parents=True)
    fast=SCR/unit/method;fast.mkdir(exist_ok=True,parents=True)
    config=dict(chemistry=method,input=pin,plan=sha(PLAN),code=sha(Path(__file__)),labels=False,
                receptors=list(VIEWS),endpoints=list(ENDPOINTS))
    final=root/'verified.json'
    if final.exists():
        f=json.loads(final.read_bytes())
        assert f['config']==config and all(sha(fast/k)==h for k,h in f['files'].items());return
    weights=similarity(method,n,dot,size)
    log('KERNEL',method,time.monotonic()-start)
    matrices=data(read);relations=kernels(read)
    log('GROUPED',method,time.monotonic()-start)
    files={}
    for endpoint in ENDPOINTS:
        out=fast/(endpoint+'.npy')
        f=root/(endpoint+'.json')
        if f.exists():
            rec=json.loads(f.read_bytes())
            assert rec['config']==config and rec['output']==sha(out)
        else:
            x=issue(endpoint,read,n,weights,matrices,relations)
            with out.open('wb')as z:np.save(z,x,allow_pickle=False)
            note(f,dict(config=config,output=sha(out),elapsed=time.monotonic()-start))
        files[out.name]=sha(out)
        log('ISSUED',method,endpoint,round(time.monotonic()-start,2))
    m=note(final,dict(config=config,files=files,job=os.environ['PBS_JOBID'],release=os.environ['REL'],seconds=time.monotonic()-start))
    log('SEALED',method,m)
if __name__=='__main__':
    with threadpool_limits(min(THREADS,6)):run(sys.argv[1],sys.argv[2],int(sys.argv[3])-1)
