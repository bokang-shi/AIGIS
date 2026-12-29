"""Historical molecular analogues for six development screens.

Compare typed distance profiles in graph space, two deterministic ETKDG
draws, their coordinate permutation and a residual shape component.
No query activity, study identifier or comparator is used to build a bank.
"""
import ctypes as ct
from pathlib import Path
import numpy as np
import os,sys,json,time,subprocess
from types import SimpleNamespace as Box
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'native'))
from io22 import sha,load,log,note,save,HOME,SCR,THREADS
from gather22 import SOLVER,FIELDS,AXES
HERE=Path(__file__).resolve().parent
SOURCE=Path(os.environ['XIX'])/'inputs'
PERSIST=HOME/'results/geometry'
FAST=Path(os.environ['SCR'])/'geometry'
HISTORY='e730212662b879168782fd214a986139660125e5119e78836754d28052da3e19'
SHAPE='e65e86b085fcc709dc24f173d8996ebacffd987bed9db28c02ca5f5d9c13694f'
CONTRAST='e6a57cb96fc3d2613d9fdf2206d760f6b7b465eb94972fcf947e3e8fbe9e16cf'
N=658360
Q=1329
SIM=['closest_active','closest_weak','nearest_sign','support']
LAYERS=['potency','potency_excess','relative','adjusted','active','weak','specific','specific_excess','concentration','effective']
DIM=SIM+[a+'_'+b for a in ['broad','narrow'] for b in LAYERS]

def build():
    src=HERE/'pool22.cpp'
    out=Path(os.environ['TMPDIR'])/'libpool22.so'
    subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-Wall','-Wextra','-fopenmp',
                    '-march=native','-fPIC','-shared',str(src),'-o',str(out)],check=True)
    fn=ct.CDLL(str(out)).apply22
    f=lambda d:np.ctypeslib.ndpointer(dtype=d,flags=('C_CONTIGUOUS','ALIGNED'))
    fn.argtypes=[ct.c_int]*6+[f(np.int32)]*2+[f(np.float32)]*3
    fn.restype=ct.c_int
    return fn

def pool(fn,bank,sim):
    ptr,index,obs=bank
    n,m=sim.shape;t=len(ptr)-1
    assert obs.shape==(len(index),4) and len(ptr)==t+1 and sim.dtype==np.float32
    result=np.empty((n,t,len(DIM)),np.float32)
    rc=fn(THREADS,n,m,t,len(DIM),len(index),ptr,index,obs,sim,result)
    assert rc==0 and np.isfinite(result).all(),rc
    return result

def history():
    h=Box(**load(SOURCE/'choiceLandmark/history.npz',HISTORY,['query','count','lane','deci','sign','packed']))
    z=Box(**load(SOURCE/'choiceBCP/shape19.npz',SHAPE,['fp','q','t','query','site','esm','seq','family','mf','pathway']))
    np.testing.assert_array_equal(z.q,h.query)
    np.testing.assert_array_equal(z.fp,h.packed)
    assert len(z.t)==396 and len(z.q)==Q and np.all(np.diff(z.t)>0)
    assert h.count.shape==(N,) and h.count.min()>0 and int(h.count.sum())==len(h.lane)==1453140
    assert h.lane.min()>=0 and h.lane.max()<3*2637 and (np.abs(h.sign)==1).all()
    return h,z

def bank(h,z):
    # Excess over the molecule's OTHER measurements at the same endpoint.
    # Include all targets of historical molecules to define selectivity.
    m=np.repeat(np.arange(N,dtype='i4'),h.count)
    e=(h.lane//2637).astype('i4')
    t=(h.lane%2637).astype('i4')
    key=m*3+e
    contrast=np.where(h.deci==-128,.85*h.sign,.4*h.sign+.60*np.clip(h.deci/14.,-2.,2.))
    mass=np.bincount(key)[key]
    base=np.bincount(key,weights=contrast)[key]
    mixed=(mass>1)&(e<2)
    select=np.where(mixed,contrast-(base-contrast)/np.maximum(mass-1,1),0)
    values=np.column_stack([h.sign,contrast,select,mixed]).astype('f')
    reverse=np.full(2637,-1,'i4');reverse[z.t]=np.arange(len(z.t))
    valid=reverse[t]>=0
    index=e*len(z.t)+reverse[t]
    order=np.flatnonzero(valid)
    order=order[np.argsort(index[order],kind='stable')]
    loc=np.bincount(index[order],minlength=3*len(z.t))
    ptr=np.r_[0,loc.cumsum()].astype('i4')
    ref,at=np.unique(m[order],return_inverse=True)
    np.testing.assert_array_equal(ref[at.ravel()],m[order])
    assert ((values[order,0]>0)|(e[order]!=2)).all()
    return ref,(ptr,at.ravel().astype('i4'),np.ascontiguousarray(values[order]))

def matrix(tag):
    p=PERSIST/tag
    card=json.loads((p/'verified.json').read_bytes())
    assert card['solver']==SOLVER and card['source']['history']==HISTORY
    assert card['fields']=={k:list(v)for k,v in FIELDS.items()} and card['axes']=={k:list(v)for k,v in AXES.items()}
    f=FAST/tag/'bank.npy'
    assert sha(f)==card['digest']
    data=np.load(f,mmap_mode='r',allow_pickle=False)
    info=load(p/'axis.npz',card['axis'])
    return data,info['reason'],sha(p/'verified.json')

def unit(a):
    return np.ascontiguousarray(a/np.sqrt((a*a).sum(1,keepdims=True)).clip(.00001),'f')

def transform(x,ok,m,mode):
    # All fitting, including scales of sparse site-specific channels, uses
    # historical molecules alone. A missing representation receives zero weight.
    sub=ok[:m]
    if mode=='moment':
        x=np.arcsinh(x)
    elif mode=='pair':
        x=unit(x)
    fit=x[:m][sub]
    mu=fit.mean(0,dtype='f8').astype('f')
    sd=fit.std(0,dtype='f8').astype('f')
    a=(x-mu)/np.sqrt(np.maximum(sd,.001))
    a[~ok]=0
    return unit(a)

def feature(data,r,rows,m,kind):
    def part(k):
        a,b=FIELDS[k]
        return data[rows,a:b].astype('f')
    code=r[rows]
    ok=(code==0)|(code==7)
    graph=(code!=1)&(code!=2)
    if kind=='matched':
        return transform(part('topology'),ok,m,'pair'),ok
    if kind=='graph':
        return transform(part('topology'),graph,m,'pair'),graph
    if kind=='moments':
        a=part('moment0');b=part('moment1')
        a[code==0]=.5*(a[code==0]+b[code==0])
        return transform(a,ok,m,'moment'),ok
    if kind in ('single','permute'):
        a=part('permuted'if kind=='permute'else'shape0')
        return transform(a,ok,m,'pair'),ok
    a=part('shape0');b=part('shape1')
    a[code==0]=.5*(a[code==0]+b[code==0])
    x=transform(a,ok,m,'pair')
    if kind=='shape':return x,ok
    top=transform(part('topology'),ok,m,'pair')
    if kind=='joint':
        return np.ascontiguousarray(np.column_stack([x,top])*.70710678,'f'),ok
    if kind=='residual':
        # Project out the linear component predictable from graph distances.
        a=top[:m];b=x[:m]
        cov=(a.T@a).astype('d')
        lam=0.0002*np.trace(cov)
        coefficient=np.linalg.solve(cov+lam*np.eye(cov.shape[0]),a.T@b)
        return unit(x-top@coefficient.astype('f')),ok
    raise KeyError(kind)

def standardize(sim,keep,eligible):
    assert sim.dtype==np.float32 and sim.shape==(len(eligible),len(keep))
    mu=sim.mean(1,dtype='f8',keepdims=True)/keep.mean()
    var=(sim*sim).mean(1,keepdims=True,dtype='f8')/keep.mean()-mu*mu
    sim-=mu.astype('f')
    sim/=np.sqrt(var.clip(1.e-9)).astype('f')
    sim[:,~keep]=-30
    sim[~eligible]=-30
    return sim

def check(fn,idx,v):
    start,p,y=idx
    results=pool(fn,idx,v)
    for c in [0,len(start)//3,2*len(start)//3,len(start)-2,*np.argsort(np.diff(start))[-4:]]:
        a,b=start[c:c+2]
        for i in (0,len(v)-1):
            s=v[i,p[a:b]]
            z=y[a:b]
            peak=lambda where:max(0.,float(s[where].max(initial=-4)))
            x=peak(z[:,0]>0);w=peak(z[:,0]<0)
            ref=[x,w,x-w,np.log1p(b-a)]
            for tau in [1.7,4.]:
                weight=np.exp(tau*np.minimum(s.astype('d'),9)-tau*tau/2)
                n=len(s);dose=z[:,1].astype('d');d=dose.mean() if n else 0.
                a0=2+.001*np.sqrt(n)
                mass=weight.sum()
                ref.extend([(weight@dose+a0*d)/(mass+a0),(weight@(dose-d))/(mass+a0)])
            np.testing.assert_allclose(results[i,c,[0,1,2,3,4,5,14,15]],ref,atol=3.e-6)
    return results

def probes(z):
    # Read only the requested molecular ids, receptor ids and endpoint.
    f=load(SOURCE/'choiceBCP/source.npz',CONTRAST,['sample','left','right','ep'])
    q=z.query.astype('i8')
    np.testing.assert_array_equal(z.q[q],f['sample'])
    pair=np.stack([f['left'],f['right']],1)
    index=np.searchsorted(z.t,pair)
    np.testing.assert_array_equal(z.t[index],pair)
    assert np.isin(f['ep'],[0,1]).all()
    key=(2*q[:,None]+f['ep'][:,None])*len(z.t)+index
    values,which=np.unique(key,return_inverse=True)
    which=which.reshape(key.shape)
    np.testing.assert_array_equal(values[which],key)
    assert len(which)==84842 and len(values)==27338
    return values,which.astype('i4')

def priors(z):
    def sym(k):
        n=len(k)
        assert k.shape==(n,n) and np.isfinite(k).all()
        v=k.copy().astype('f')
        np.fill_diagonal(v,-np.inf)
        v=np.exp(11.*(v-v.max(1,keepdims=True)))
        return v/v.sum(1,keepdims=True)
    # Off-diagonal transfer, with neither label nor learned assay weight.
    p=.42*z.site+.2*z.esm+.16*z.seq+.1*z.family+.06*z.mf+.06*z.pathway
    align=sym(p)
    ix=np.random.default_rng(38726).permutation(len(p))
    return dict(protein=align,reassigned=align[ix][:,ix],site=sym(z.site))

def save_slices(dest,raw,z,queries,kind,obs,record):
    # Gather after issuing the entire matrix. Keep the matched endpoint, the
    # other endpoint, the positive-only lane and three protein controls.
    loc,which=queries
    t=loc%len(z.t);ep=(loc//len(z.t))%2;q=loc//(len(z.t)*2)
    assert q.min()>=0 and q.max()<Q
    keep=[0,2,4,5,6,7,8,10,11,14,15,16,17,20,21]
    alt=raw[q,1-ep,t].copy()
    parts=dict(direct=raw[q,ep,t],alternative=alt,positive=raw[q,2,t])
    cols={}
    for k,op in priors(z).items():
        out=np.zeros((len(loc),len(keep)),np.float32)
        for j in range(0,len(q),3072):
            i=slice(j,min(j+3072,len(q)))
            # Smooth only already issued structure-specific summaries.
            arr=raw[q[i],ep[i]][:,:,keep]
            out[i]=np.einsum('ijk,ij->ik',arr,op[t[i]])
        parts[k]=out
        cols[k]=[DIM[i]for i in keep]
    for k in ['direct','alternative','positive']:cols[k]=DIM
    assert all(np.isfinite(v).all()for v in parts.values())
    h=save(dest/(kind+'.npz'),location=loc,which=which,eligible=obs,**parts)
    note(dest/(kind+'.json'),dict(inputs=record,channel=kind,keys=cols,count=len(loc),digest=h,
                                  missing=int((~obs).sum())))
    return h

def main(tag,out,keys,smoke=False):
    t=time.monotonic()
    fn=build();h,z=history()
    ref,idx=bank(h,z)
    rows=np.r_[ref,N+np.arange(Q)]
    m=len(ref)
    loc=probes(z)
    log('HISTORICAL',len(ref),len(idx[1]),np.diff(idx[0]).max(),len(loc[0]))
    destination=PERSIST/out
    destination.mkdir(parents=True,exist_ok=True)
    if smoke:
        rng=np.random.default_rng(596551)
        v=rng.normal(size=(6,m)).astype('f')
        u=check(fn,idx,v)
        test=u[np.arange(Q)%6].reshape(Q,3,len(z.t),len(DIM))
        log('NEUTRAL TEST',test.shape,save_slices(destination,test,z,loc,'dummy',np.ones(Q,bool),{}))
        return
    data,r,stamp=matrix(tag)
    code=dict(history=HISTORY,shape=SHAPE,request=CONTRAST,geometry=stamp,
              code=sha(Path(__file__)),pool=sha(HERE/'pool22.cpp'))
    log('START',keys,code,round(time.monotonic()-t,1))
    for kind in keys.split(','):
        card=destination/(kind+'.json')
        if card.exists():
            status=json.loads(card.read_bytes())
            assert status['inputs']==code and sha(card.with_suffix('.npz'))==status['digest']
            log('CACHED',kind,status['digest']);continue
        vec,ok=feature(data,r,rows,m,kind)
        raw=np.empty((Q,3,len(z.t),len(DIM)),'f')
        for j in range(0,Q,96):
            l=min(j+96,Q)
            # Historical centring makes the direction comparable across queries;
            # no ranks or standardisation depend on the other query molecules.
            v=standardize(vec[m+j:m+l]@vec[:m].T,ok[:m],ok[m+j:m+l])
            vals=check(fn,idx,v) if j==0 else pool(fn,idx,v)
            raw[j:l]=vals.reshape(l-j,3,len(z.t),len(DIM))
            if j%480==0:log('PROGRESS',kind,j,l,round(time.monotonic()-t,1))
            del v,vals
        raw[~ok[m:]]=0
        h0=save_slices(destination,raw,z,loc,kind,ok[m:],code)
        log('SAVED',kind,h0[:12],int(ok[m:].sum()),round(time.monotonic()-t,1))
        del raw,vec
if __name__=='__main__':main(*sys.argv[1:])
