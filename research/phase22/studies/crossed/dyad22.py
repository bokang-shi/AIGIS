"""Select and regularise individual fingerprint by protein-word rules.

All dictionary pruning, co-occurrence screens, main-effect estimates,
crossed comparisons, degree corrections and calibration use the training
rectangle alone. No held responder counts are passed to a fit.
"""
from pathlib import Path
import os,sys,math,json,time
import numpy as np
from types import SimpleNamespace as NS
from scipy.sparse import load_npz,hstack,csr_matrix
from scipy.optimize import minimize
from scipy.special import expit
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
import base20 as b

HOME=Path(os.environ['XXII'])
SHARED=HOME/'results/crossed'
BANK=HOME/'models/crossed'
FEATURES='530f9038d41a347c4f560882048233760de6d53f95c7638686f82dee230f6252'
ROOTS=['environment','electronic','stereo_pair','path','torsion']
TYPES=['triplet','long_word','reduced','reduced_pattern']
RECIPES={
 'short':(['electronic','stereo_pair'],['triplet','reduced_pattern']),
 'long':(['environment','torsion'],['long_word','reduced']),
 'paths':(['path','stereo_pair','environment'],['triplet','long_word','reduced']),
 'mixed':(ROOTS,TYPES)}
DIM=(1520,2000)
LEVELS=[.05,.15,.5,1.]
def load(tag,name,seal):
    folder=SHARED/name/tag
    p=folder/'signed.json'
    assert b.sha(p)==seal
    d=b.get(p)
    assert not d['outcomes'] and d['code']==FEATURES and d['dataset']==tag
    assert d['source']==b.get(Path(__file__).with_name('manifest.json'))[tag+'.npz']['sha256']
    assert b.sha(folder/'axes.npz')==d['axes']
    axes=b.array(folder/'axes.npz')
    arrays={}
    for key in ROOTS+TYPES:
        f=folder/(key+'.npz');card=d['tables'][key]
        assert b.sha(f)==card['matrix']
        a=load_npz(f)
        assert a.has_canonical_format and a.data.min()>=1 and list(a.shape)==card['form']
        a.data.fill(1.)
        arrays[key]=a
    return NS(raw=arrays,drug=axes['drug'],t=axes['protein'],n=d['n'])

def sample(features,names,u,clusters,take,rng,threshold):
    # Require diversity on the original training axis, not just many rows.
    keep,ii=np.unique(u,return_index=True)
    uniq,idx,n=np.unique(clusters[ii],return_inverse=True,return_counts=True)
    idx=idx.ravel()
    group=csr_matrix((np.ones(len(idx),'f'),(idx,np.arange(len(idx)))),shape=(len(uniq),len(idx)))
    choices={}
    for name in names:
        x=features.raw[name][keep]
        freq=np.bincount(x.indices,minlength=x.shape[1])
        presence=group@x
        count=np.bincount(presence.indices,minlength=x.shape[1])
        ok=(freq<=len(keep)*threshold)&(count>=4)
        candidates=np.flatnonzero(ok)
        assert len(candidates)>=20,(name,len(candidates))
        # Sample tokens at several frequencies, tempering redundancy from
        # single historical families and ubiquitous short descriptors.
        rating=(1.+np.log1p(count[candidates]))**1.4/(2.+freq[candidates]/count[candidates])**.65
        chosen=rng.choice(candidates,size=min(len(candidates),take//len(names)),replace=False,p=rating/rating.sum())
        choices[name]=np.sort(chosen)
    return choices

def construct(features,keys,ix):
    return hstack([features.raw[label][:,k]for label,k in keys.items()],format='csr',dtype='f')[ix]
def incidence(col):
    axis,inv,n=np.unique(col,return_inverse=True,return_counts=True)
    label=inv.ravel()
    return NS(id=label,n=n,mean=lambda v:np.bincount(label,weights=v)/n)

def deviations(y,a):
    q=a.mean(y)[a.id]
    return (y-q)*np.power(2./a.n[a.id],.3)
def evidence(y,dr,pt):
    y=y.astype('d')
    a=incidence(dr);u=incidence(pt)
    # Cross-fitted by the parent rectangle. Here the residual and ranking
    # objectives intentionally use only the internal training outcomes.
    r=float(y.mean())
    d=np.zeros(len(a.n));p=np.zeros(len(u.n))
    for _ in range(6):
        d=(a.mean(y-r-p[u.id]))*(a.n/(a.n+2.0))
        p=(u.mean(y-r-d[a.id]))*(u.n/(u.n+4.0))
    centered=y-r
    residual=centered-d[a.id]-p[u.id]
    one=deviations(y,a);two=deviations(y,u)
    scale=lambda x:x/max(.02,x.std())
    return np.column_stack([scale(residual),scale(centered),scale(one)+scale(two)]).astype('f')

def scan(d,p,i,signal,limit=6600):
    a=d[i];v=p[i]
    # Keep every possible intersection of the sampled dictionaries until
    # the training-only sign screen. No negative examples are inferred for
    # absent combinations.
    joint=(a.T@v).toarray()
    denom=np.sqrt(joint+24.)
    scores=np.zeros_like(joint)
    for k,w in enumerate([1.,.44,.55]):
        u=a.copy()
        u.data*=np.repeat(signal[:,k],np.diff(u.indptr))
        tab=(u.T@v).toarray()
        if k==0:
            # Remove the projected contribution of each bit in isolation.
            m=(u.sum(0).A1/(a.sum(0).A1+20.))
            n=np.asarray((v.T@signal[:,k])).ravel()/(v.sum(0).A1+20.)
            tab-=.65*joint*(m[:,None]+n[None,:])
        scores+=w*np.square(tab/denom)
    scores[joint<5]=-1.
    s=scores.ravel()
    n=min(limit,np.count_nonzero(s>0))
    assert n>10
    ids=np.argpartition(-s,n-1)[:n]
    ids=ids[np.lexsort((ids,-s[ids]))]
    a,b0=np.unravel_index(ids,joint.shape)
    return a,b0,np.column_stack([joint[a,b0],scores[a,b0]])

def pack(d,p,l,r):
    # Sparse paired columns. Blocks bound memory when there are long proteins.
    chunks=[]
    for start in range(0,len(l),600):
        k=slice(start,start+600)
        pair=d[:,l[k]].multiply(p[:,r[k]])
        chunks.append(pair)
    return hstack(chunks,format='csr',dtype='f')

def draws(x,y,rng,maxper=7):
    keys,index,n=np.unique(x,return_inverse=True,return_counts=True)
    m=np.bincount(index.ravel(),weights=y)
    a=[];q=[]
    for key in keys[(m>0)&(m<n)]:
        at=np.flatnonzero(x==key)
        pos=at[y[at]==1];neg=at[y[at]==0]
        count=len(pos)*len(neg)
        if count<=maxper:
            a.extend(np.repeat(pos,len(neg)));q.extend(np.tile(neg,len(pos)))
        else:
            sample=rng.choice(count,size=maxper,replace=False)
            a.extend(pos[sample//len(neg)]);q.extend(neg[sample%len(neg)])
    assert len(a)>0
    return np.asarray(a),np.asarray(q)
def loss_linear(x,y,drug,target,gamma,warm=None):
    # Shared intercept and three additive contributions. The two ranking
    # terms compare actual opposite signs only at an identical fixed axis.
    y=y.astype('d');n=len(y)
    x=x.astype('d');m=x.shape[1]
    xt=x.T
    def obj(u):
        z=x@u[:-1]+u[-1]
        g=expit(z)-y
        ll=np.logaddexp(0.,z).sum()-np.dot(y,z)
        if gamma:
            for group,ww in zip([drug,target],gamma):
                a,c=group
                if not ww:continue
                q=z[c]-z[a]
                strength=ww*n/len(a)
                ll+=strength*np.logaddexp(0.,q).sum()
                v=strength*expit(q)
                g+=np.bincount(c,weights=v,minlength=n)-np.bincount(a,weights=v,minlength=n)
        lam=3.5
        return ll+lam*.5*np.dot(u[:-1],u[:-1]),np.r_[xt@g+lam*u[:-1],g.sum()]
    start=np.zeros(m+1)if warm is None else warm.copy()
    init=obj(start)[0]
    model=minimize(obj,start,jac=True,method='L-BFGS-B',options=dict(maxiter=47,ftol=1.e-7,maxcor=7))
    assert np.isfinite(model.x).all() and model.fun<=init+.00001
    return model.x,[float(init),float(model.fun),int(model.nit)]
def norm(x,i):
    degree=np.asarray(x[i].sum(0)).ravel()
    raw=(degree+24.)**(-.24)
    # Fit scale by mean squared length across training observations.
    size=np.sqrt((degree*raw**2).sum()/len(i))
    return raw/size.clip(.001)
def scale(x,s):
    xf=x.copy()
    xf.data*=s[xf.indices]
    return xf
def predict(v,xx,j):
    cuts=np.cumsum([a.shape[1]for a in xx])
    pieces=np.split(v[:-1],cuts[:-1])
    terms=np.column_stack([x[j]@u for x,u in zip(xx,pieces)])
    return np.column_stack([terms,terms.sum(1)+v[-1]]).astype('f')

def task(arg):
    sd,cell,recipe,rep=arg
    dest=OUT/f'{sd}_{cell:02d}_{recipe}_{rep}.npz'
    rec=dest.with_suffix('.json')
    z=DATA[sd][0]
    i,j=b.cut(z['fold'],cell);b.disjoint(z,i,j)
    dr,pt=[np.searchsorted(getattr(AXES,key),z[key])for key in ('drug','t')]
    np.testing.assert_array_equal(AXES.drug[dr],z['drug'])
    np.testing.assert_array_equal(AXES.t[pt],z['t'])
    assert len(dr)==len(pt)==len(z['y'])==AXES.n
    seed=(sd*13+cell*95371+list(RECIPES).index(recipe)*81931+rep*731239)%2147483647
    cfg=dict(seed=seed,series=sd,cell=cell,recipe=recipe,repeat=rep,source=CODE,data=PIN,
             training=b.digest(i),forecast=b.digest(j),labels=b.digest(z['y'][i]))
    if rec.exists():
        card=b.get(rec)
        assert card['cfg']==cfg and card['payload']==b.sha(dest)
        return dest.name,'resume'
    t=time.monotonic()
    y=z['y'][i].astype('d')
    trigger=evidence(y,dr[i],pt[i])
    drug=draws(dr[i],y,np.random.default_rng(seed+35))
    target=draws(pt[i],y,np.random.default_rng(seed+521))
    # Fix the reassignment before selecting any word. Each permanent
    # receptor identity maps to exactly one label-free sequence.
    mixer=np.random.default_rng(35812171+rep*327)
    replacement=mixer.permutation(len(AXES.t))
    dkeys=sample(AXES,RECIPES[recipe][0],dr[i],z['dc'][i],DIM[0],np.random.default_rng(seed),.33)
    dx=construct(AXES,dkeys,dr)
    ds=norm(dx,i)*2.4
    d=scale(dx,ds)
    d0,diag0=loss_linear(d[i],y,drug,target,None)
    result=dict(i=i,j=j,ds=ds,pure=d0,baseline=(d[j]@d0[:-1]+d0[-1]).astype('f'),reassignment=replacement)
    for name,k in dkeys.items():result['drug_'+name]=k.astype('i4')
    summary=dict(main=diag0)
    for family,ids in [('aligned',pt),('rotated',replacement[pt])]:
        pkeys=sample(AXES,RECIPES[recipe][1],ids[i],z['tc'][i],DIM[1],np.random.default_rng(seed+17),.27)
        for name,k in pkeys.items():result[family+'_'+name]=k.astype('i4')
        hx=construct(AXES,pkeys,ids)
        hs=norm(hx,i)*1.6
        p=scale(hx,hs)
        left,right,audit=scan(dx,hx,i,trigger)
        inter=pack(dx,hx,left,right)
        vs=norm(inter,i)*1.8
        interaction=scale(inter,vs)
        xx=[d,p,interaction]
        u=hstack([r[i]for r in xx],format='csr')
        for label,val in [('l',left),('r',right),('screen',audit),('hs',hs),('vs',vs)]:
            result[family+'_'+label]=val
        init=None
        for name,weights in [('plain',None),('paired',(.58,.43))]:
            coef,steps=loss_linear(u,y,drug,target,weights,init)
            key=family+'_'+name
            result[key]=predict(coef,xx,j)
            result[key+'_weights']=coef
            summary[key]=dict(fit=steps,features=int(u.shape[1]),stored=int(u.nnz),rules=len(left))
            init=coef
        del xx,u,hx,inter,p,interaction
    b.save(dest,**result)
    delta=round(time.monotonic()-t,2)
    b.write(rec,dict(cfg=cfg,payload=b.sha(dest),stats=summary,seconds=delta,
          pairs=[len(drug[0]),len(target[0])],read_forecast_labels=False,release=os.environ['REL']))
    b.log('FITTED',dest.name,delta,summary['aligned_plain']['stored'])
    return dest.name,delta

def run(tag,dictionary,pin,out,recipes,rep,first,last):
    global AXES,DATA,CODE,OUT,PIN
    tic=time.monotonic()
    PIN=pin
    AXES=load(tag,dictionary,pin)
    DATA=b.prepare(tag)
    OUT=BANK/out/tag
    OUT.mkdir(exist_ok=True,parents=True)
    CODE=b.sha(Path(__file__))
    args=[(b.SEEDS[k//16],k%16,kind,int(rep))for k in range(int(first),int(last))for kind in recipes.split(',')]
    assert args and len(set(args))==len(args)
    with threadpool_limits(1):
        with ProcessPoolExecutor(max_workers=min(b.THREADS,len(args)),mp_context=mp.get_context('fork'))as pool:
            result=list(pool.map(task,args,chunksize=1))
    b.log('DONE',tag,len(result),round(time.monotonic()-tic,2))
if __name__=='__main__':run(*sys.argv[1:])
