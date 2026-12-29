"""Historical sign permutations under fixed molecular and pair eligibility.

Unrestricted permutations preserve observed direction counts within each
receptor pair. Restricted permutations also condition on matched assay
endpoint, year or document, which may make a pair non-identifiable.
Serialized outputs contain proposed swaps only. Outcomes are read elsewhere.
"""
from portable import polar22 as engine
from site_sensitivity22 import *
from site_confirm22 import select,baseline
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
from collections import defaultdict
BLOCKS=('shuffle','endpoint','date','paper')
SALT=784385
def matrices(M,train,test):
    A,w,B=engine.expand(M[np.r_[train,test]])
    return A,w
def design(A,w,y,g):
    n=len(y)
    kernel=engine.overlap(engine.weighted(A.copy(),w,y,g),n)
    return kernel[:,y>0].mean(1)-kernel[:,y<0].mean(1)
def permute(k,y,key,trials):
    if key is None:cells=[np.arange(len(y))]
    else:
        v=np.unique(key,return_inverse=True)[1]
        cells=[np.flatnonzero(v==j)for j in range(v.max()+1)]
    mutable=[u for u in cells if np.max(y[u])!=np.min(y[u])]
    arrays=np.tile(y,(trials,1))
    for j in range(trials):
        rng=np.random.default_rng([SALT,int(k),j])
        for u in mutable:arrays[j,u]=rng.permutation(y[u])
    return arrays,sum(map(len,mutable))
def simulate(i,d,t,H,R,ix,n):
    sub=slice(*d.ptr[i:i+2])
    keep=d.strict[sub];tr=d.training[sub][keep];test=d.probe[ix]
    y=d.polarity[sub][keep].astype('f')
    g=d.scaffold[sub][keep]
    x=matrices(H,tr,test);z=matrices(R,tr,test)
    labels=[None,t.e[sub][keep].astype('i8')@np.array([3,1]),
       t.day[sub][keep],t.doc[sub,0][keep].astype('i8')*10**8+t.doc[sub,1][keep]]
    variants=[];movable=[]
    for group in labels:
        scores,mutable=permute(d.pair[i],y,group,n)
        variants.append(scores);movable.append(mutable)
    raw=np.vstack([y,*variants])
    chosen=np.unique(raw,axis=0,return_inverse=True)
    calculate=lambda v:.70*design(*x,v,g)+.30*design(*z,v,g)
    out=np.stack([calculate(v)for v in chosen[0]])
    return out[chosen[1].ravel()],movable
def run(count,threads):
    r=register();baseline(r)
    spec,t=trusted()
    a=select(r,'hetero');b=select(r,'ring');d=r.d
    j=list(r.selected).index('strict')
    expected=.70*a.centred[j]+.30*b.centred[j]
    keep=(a.near[j]>=.38)&r.active[j,r.pairid]
    valid=r.prior[j,r.pairid]
    loc={};probes=[]
    for key,x in r.plans.items():
        use=np.flatnonzero(x['present'])
        p=np.searchsorted(r.requests,x['index'][use])
        mask=keep[p]&(x['orientation'][use]*valid[p]<0.)
        loc[key]=(use[mask],p[mask])
        probes.append(p[mask])
    probe=np.unique(np.concatenate(probes))
    H=matrix(inventory(),'hetero',len(d.address));R=matrix(inventory(),'ring',len(d.address))
    jobs=np.unique(r.pairid[probe])
    card={}
    start=time.time()
    margins=np.zeros((count*len(BLOCKS)+1,len(r.requests)),'f')
    with threadpool_limits(limits=1),ThreadPoolExecutor(max_workers=threads)as pool:
        actions=[]
        for i in jobs:
            p=probe[r.pairid[probe]==i]
            req=r.requests[p]
            actions.append((int(i),p,pool.submit(simulate,int(i),d,spec,H,R,req,count)))
        for k,(i,p,f)in enumerate(actions):
            values,size=f.result()
            np.testing.assert_allclose(values[0],expected[p],atol=3.e-6,rtol=3.e-6)
            margins[:,p]=values
            card[str(int(d.pair[i]))]=dict(requests=len(p),movable=list(map(int,size)))
            if k%20==0:log('permute',k,len(jobs),round(time.time()-start,1))
    masks={};checks={}
    for key,(use,p)in loc.items():
        ok=margins[:,p]*r.plans[key]['orientation'][use]>.20
        selection=np.zeros((len(margins),len(r.q)),bool)
        selection[:,use]=ok
        masks[key]=np.packbits(selection,axis=-1,bitorder='little')
        checks[key]=sig(selection)
    path=PATH/'shuffled.npz';assert not path.exists()
    npz(path,q=r.q,**masks)
    report(path.with_suffix('.json'),dict(code=sha(Path(__file__)),portable=sha(HERE/'portable/polar22.py'),design=t,
          source=r.source,eligible=card,trials=count,filters=list(BLOCKS),salt=SALT,
          channels=[a.receipt,b.receipt],rows=checks,packet=sha(path)))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--n',type=int,default=49)
    parser.add_argument('--threads',type=int,default=3);opts=parser.parse_args()
    run(opts.n,opts.threads)
