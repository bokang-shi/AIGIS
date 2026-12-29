"""Build importance-sampled receptor lists for dated first-report experiments.

No 2021--23 outcomes enter these functions. The whole risk set, including
proteins absent from an earlier 128-candidate slate, has positive probability.
"""
import hashlib,time,json,sys,os
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
from threadpoolctl import threadpool_limits
from scipy.special import softmax
from concurrent.futures import ThreadPoolExecutor
HOME=Path(os.environ['XXII'])
ROOT=HOME/'results/discovery'
SCR=Path(os.environ['SCR'])/'discovery'
THREADS=int(os.environ['THREADS'])
HISTORY='0864f16d084653c7074be038b75a4445e308edf445f81e8cd99b9d0dc35f4a15'
CLOCK='60e4f9e3deaed4c612a629ce42c83d7ef8105ed8b07c79f528d77c4a9f95ef7c'
MODS=['domain','function','context','words','language','region','cavity','control']
TRAIN=[(y,s) for y in range(2017,2020) for s in range(-1,4)]
OFF=64
DIM=4
def log(*values):print(time.strftime('%FT%TZ',time.gmtime()),*values,flush=True)
def sha(p):
    with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def receipt(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    f=p.with_suffix('.writing')
    f.write_text(json.dumps(v,sort_keys=True,indent=1,allow_nan=False)+'\n')
    f.replace(p)
    return sha(p)
def save(p,compressed=False,**a):
    p.parent.mkdir(parents=True,exist_ok=True)
    f=p.with_suffix('.writing')
    with f.open('wb')as stream:
        fn=np.savez_compressed if compressed else np.savez
        fn(stream,**a)
    f.replace(p)
    return sha(p)
def read(p,stamp):
    assert sha(p)==stamp,p
    with np.load(p,allow_pickle=False) as data:
        return NS(**{k:data[k]for k in data.files})
def original(y,s):
    meta=ROOT/'clockA'/f'{y}_{s}.json'
    h=json.loads(meta.read_bytes())
    stamp=sha(meta)
    assert h['year']==y and h['fold']==s and h['code']==CLOCK and h['assays']==False
    if y<=2020:
        card=ROOT/'historicB/verified.json'
        assert sha(card)==HISTORY
        facts=json.loads(card.read_bytes())
        assert not facts['later_labels'] and stamp==facts['windows'][f'{y}_{s}']['snapshot']
    a=read(SCR/'clockA'/f'{y}_{s}.npz',h['digest'])
    a.stamp=stamp
    assert a.version.tolist()==MODS and not np.intersect1d(a.source,a.risk).size
    assert np.union1d(a.source,a.risk).size==len(a.alias)==20429
    assert np.all(a.index>=0) and a.index.max()<len(a.source)
    assert a.mass.shape==a.index.shape==(len(a.risk),8,10)
    assert np.all(a.mass>=0) and np.isfinite(a.mass).all()
    if y>=2020:
        assert not {'active','event','positive','weak'}&set(vars(a))
    else:
        r=facts['windows'][f'{y}_{s}']
        v=read(SCR/'historicB'/f'{y}_{s}.npz',r['sha'])
        np.testing.assert_array_equal(a.row[a.event],v.row)
        np.testing.assert_array_equal(a.risk[a.positive],v.target)
        assert np.all(v.year==y) and not (v.active&v.weak).any()
        a.active=v.active.astype('i1');a.weak=v.weak.astype('i1')
    return a

def normalize(x):
    assert np.isfinite(x).all()
    u=x.mean(0,dtype='d')
    s=x.std(0,dtype='d').clip(.01)
    return np.clip((x-u)/s,-4,4).astype('f')
def molecule(z,swap):
    # Ligand-specific amplitude, excess over an observation-free reference
    # profile, a centred ridge residual and a selective upper tail.
    c=z.null.mean(0)
    sd=z.null.std(0).clip(.55)
    u=(z.null-c)/sd
    d=((z.donor-c)/sd).clip(-6,14)
    v=(z.donor-z.donor.mean(1,keepdims=True))/z.donor.std(1,keepdims=True).clip(.4)
    # Suppress common responses shared by many donors. Woodbury solve keeps
    # the matrix bounded by the historical null size (384).
    b=u-u.mean(1,keepdims=True)
    w=d-d.mean(1,keepdims=True)
    chol=b@b.T
    ridge=np.trace(chol)*.28/len(chol)
    assert ridge>0
    coeff=np.linalg.solve(chol+np.eye(len(chol))*ridge,b).astype('f')
    noise=w-(w@b.T)@coeff
    noise/=noise.std(1,keepdims=True).clip(.38)
    rare=np.clip(.55*v+.45*d,0.,12.)
    top=np.partition(rare,-20,axis=1)[:,-20:-19]
    score=np.stack((v.clip(-4,12),d,noise.clip(-6,12),np.maximum(rare-top,0)),axis=-1).astype('f')
    if swap:
        k=z.exchange
        assert not (k==np.arange(len(k))).any()
        np.testing.assert_array_equal(np.sort(k),np.arange(len(k)))
        score=score[:,k]
    return np.ascontiguousarray(score)

def edges(z):
    w=z.mass.astype('f')
    a=w.sum(2,keepdims=True)
    # Limit monopoly by one uncertain biological match.
    prop=(w**.85)
    prop/=prop.sum(2,keepdims=True).clip(1.e-8)
    prop*=np.sqrt(w.max(2,keepdims=True).clip(0,1))
    assert not prop[~z.confirmed].any()
    return prop

def traits(z,w):
    # No names, accession numbers or future observation counts.
    h=np.log1p(z.hist[z.index]).astype('f')
    l=np.log1p(z.depth[z.index]).astype('f')
    c=np.column_stack([w.sum(2),w.max(2),np.sqrt((w*w).sum(2)),
                      (w*h).sum(2),(w*l).sum(2),(w>0).sum(2)])
    base=np.column_stack((z.meta,z.extended,np.log1p(np.maximum(z.pdb,0)),z.confirmed,c))
    return normalize(base)
def context(z):
    # Use the single ligand and its eligible donor scores. Fixed transforms,
    # with no scaling on recipients of another query or the study roster.
    a=z.summary.astype('f').copy()
    a[:,:5]*=8.
    a[:,5:]*=.125
    assert np.isfinite(a).all()
    return np.clip(a,0.,5.)

def draw(z,w,x,seed):
    """Uniform, graph-coverage and query-specific reverse-edge proposals."""
    rng=np.random.default_rng(seed)
    n=len(z.event);r=len(w);d=len(z.source)
    row=z.event.astype('i4')
    # Control arm weights and centres must be exchangeable at prediction time.
    # Use the same observed ids and sampling rule in both versions.
    h=w[:,:7]
    prob=np.sqrt(h.max(2)).sum(1)
    prob=prob/prob.sum(dtype='d')
    mix=(.45/r+.55*prob).astype('d')
    mix/=mix.sum()
    reverse=np.zeros((d,r),'f')
    for j in range(7):
        for k in range(h.shape[2]):
            q=z.index[:,j,k]
            reverse[q,np.arange(r)]+=w[:,j,k]
    # Fixed single best donor gives a tractable exact mixture probability.
    best=np.argmax(.6*x[:,:,0]+.4*x[:,:,1],axis=1)[row]
    sample=np.empty((n,OFF+1),'i4')
    logp=np.empty_like(sample,dtype='f')
    sample[:,0]=z.positive
    order=np.argsort(best)
    for group in np.split(order,1+np.flatnonzero(np.diff(best[order]))):
        a=best[group[0]]
        key=reverse[a].astype('d')
        if key.sum()>0:key=.62*mix+.38*key/key.sum()
        else:key=mix
        c=np.cumsum(key);c[-1]=1.
        sample[group,1:]=np.searchsorted(c,rng.random((len(group),OFF)))
        logp[group]=np.log(key[sample[group]]*r)
    assert np.isfinite(logp).all()
    return row,sample,logp

def gather(z,w,x,row,at):
    fields=np.empty((*at.shape,len(MODS),DIM),'f')
    for start in range(0,len(row),96):
        part=slice(start,start+96)
        c=at[part]
        fields[part]=np.einsum('abcd,abcde->abce',w[c],
             x[row[part,None,None,None],z.index[c]],optimize=False)
    assert np.isfinite(fields).all()
    return fields

def design(tag):
    t=time.monotonic()
    folder=ROOT/tag
    folder.mkdir(exist_ok=True,parents=True)
    code=sha(__file__)
    def unit(k):
        y,s=TRAIN[k];name=f'{y}_{s}'
        output=folder/(name+'.json')
        archive=SCR/tag/(name+'.npz')
        if output.exists():
            cert=json.loads(output.read_bytes())
            assert cert['code']==code and cert['digest']==sha(archive)
            return name,sha(output),cert['shape'][0]
        z=original(y,s)
        w=edges(z);m=traits(z,w)
        x=molecule(z,False)
        row,sample,logp=draw(z,w,x,94817+19*k)
        value=gather(z,w,x,row,sample)
        other=gather(z,w,np.ascontiguousarray(x[:,z.exchange]),row,sample)
        # Keep empirical multiplicity of each message for balancing large
        # programmes within a screen. It is never an inference input.
        count=np.bincount(z.positive)[z.positive]
        seen=np.bincount(row)[row]
        assert value.shape==other.shape==(len(row),OFF+1,8,4)
        assert np.abs(value).max()<30 and np.abs(other).max()<30
        digest=save(archive,active=z.active,weak=z.weak,exposure=count,seen=seen,
            context=context(z)[row],traits=m,at=sample.astype('i2'),logp=logp,
            message=value.astype('f2'),swap=other.astype('f2'))
        stamp=receipt(output,dict(code=code,source=z.stamp,digest=digest,year=y,slot=s,bank=HISTORY,
              n=len(z.risk),descriptors=m.shape[1],shape=value.shape,seconds=round(time.monotonic()-t,2)))
        log('UNIT',name,len(row),len(z.risk),m.shape[1],round(time.monotonic()-t,2))
        return name,stamp,len(row)
    with threadpool_limits(limits=1):
        with ThreadPoolExecutor(max_workers=min(THREADS,12))as pool:
            complete=list(pool.map(unit,range(len(TRAIN))))
    assert sum(x[2]for x in complete)==80304
    body=dict(stages={x[0]:x[1]for x in complete},source=HISTORY,
        code=code,negative_draws=OFF,labels_through=2019,seconds=round(time.monotonic()-t,2))
    log('READY',receipt(folder/'design.json',body),body['seconds'])
if __name__=='__main__':design(*sys.argv[1:])
