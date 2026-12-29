"""Attach annual and receptor-conditional support to fixed 96-candidate slates."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
import time,sys,os
import numpy as np
from risk22 import ROOT,SCR,HOME,THREADS,log,read,receipt,save,sha
from compare22 import SET,historical,pin
from support22 import stamp,WIDTH,roster,INVENTORY
from support_read22 import KNOWN,prices
PLAN=Path(__file__).with_name('DEPTH.md')
ISSUE='6f7843f252767f70548feead27efe44255f650119eb55793843f831c1ee24f7c'
CARDS=('33c24bc829c1675016deb94f08cef5e873a15b0fbc730cd026d62acd72ef7f2a',
       '8f6a709b6c4ba594b43cf3d636c1bbef01bae839b5571eee2f513ba4a4db7819',
       '516b5d1b746777ea43bc2e34aa0a8cc615429ee33bac94a4d68be6d12ed42519')
COUNT=96
NAMES=('annual','duet','prior','registration','active','coverage','regional','sequence','all',
       'price','excess','static','control','rewired','mutual_corrected','mutual_annual',
       'exact_excess','exact_corrected','twostep_corrected','small_corrected',
       'first_corrected','mutual_balanced','mutual_convergence','moved_corrected')
def assemble(orders):
    # Build a common candidate set in rank-weighted order. The first two lists
    # are guaranteed full representation. Compact missing cells have no vote.
    all_keys=list(orders)
    data=np.stack([orders[k]for k in all_keys],axis=1).astype('i4')
    assert data.min()>=0 and data.max()<WIDTH and data.shape[2]==32
    assert (np.diff(np.sort(data,axis=2),axis=2)>0).all()
    primary=[all_keys.index(k)for k in ['annual','mutual_corrected']]
    views=np.array([all_keys.index(k)for k in NAMES])
    use=np.array([not k.startswith(('moved_','static','control','rewired')) for k in all_keys])
    kernels=np.array([k.startswith(('mutual_','first_','small_','twostep_','exact_'))for k in all_keys])
    rv=(1./np.sqrt(np.arange(1,33))).astype('f')
    rv2=np.arange(32,0,-1,dtype='u1')
    def score(i):
        a=data[i:i+80]
        n=len(a);idx=np.arange(n)
        x=idx[:,None,None]
        s=np.zeros((n,WIDTH),'f')
        np.add.at(s,(x,a[:,use]),rv)
        s[x,a[:,primary]]+=1000.
        threshold=np.partition(s,-COUNT,axis=1)[:,-COUNT:-COUNT+1]
        vals=np.argpartition(-s,COUNT-1,axis=1)[:,:COUNT]
        ties=np.flatnonzero((s>=threshold).sum(1)>COUNT)
        if len(ties):vals[ties]=np.argsort(-s[ties],axis=1,kind='stable')[:,:COUNT]
        valid=s[idx[:,None],vals]>0
        vals[~valid]=0
        grid=np.zeros((n,WIDTH),'u1')
        z=np.empty((n,COUNT,len(views)),'u1')
        for j,k in enumerate(views):
            grid[idx[:,None],a[:,k]]=rv2
            z[:,:,j]=grid[idx[:,None],vals]
            grid[idx[:,None],a[:,k]]=0
        z[~valid]=0
        attrs=[]
        for active in [use,kernels]:
            for weight in [rv,(rv2>=23).astype('f'),(rv2==32).astype('f')]:
                s.fill(0.)
                np.add.at(s,(x,a[:,active]),weight)
                attrs.append(s[idx[:,None],vals]/active.sum())
        both=np.stack(attrs,2).astype('f')
        both[~valid]=0.
        assert (valid.sum(1)>=32).all() and (z[:,:,[0,14]]>0).sum()==n*64
        return vals.astype('i2'),valid,z,both
    with ThreadPoolExecutor(max_workers=min(THREADS,16))as pool:
        output=list(pool.map(score,range(0,len(data),80)))
    return tuple(np.concatenate(a)for a in zip(*output))
def describe(ids,valid,ranks,votes,link):
    n=len(ids)
    t=ids[valid].astype('i4')
    rows=np.bincount(t,minlength=WIDTH)
    denom=rows.astype('d').clip(1.)
    rank=np.where(ranks>0,(33.-ranks.astype('f'))**(-.62),0.)
    # Receptor and receptor-by-ligand evidence are stored separately.
    context=[np.log1p(rows).astype('f')[:,None],link.astype('f')]
    evidence=[rank,votes]
    def relative(x):
        v=x[valid]
        mean=np.bincount(t,weights=v,minlength=WIDTH)/denom
        sq=np.bincount(t,weights=v*v,minlength=WIDTH)/denom
        sd=np.maximum(sq-mean*mean,0.)**.5
        hi=np.zeros(WIDTH);np.maximum.at(hi,t,v)
        below=(x-mean[ids])/(.06+sd[ids])
        return np.stack((mean,sd,hi),axis=1).astype('f'),np.stack([below,x/(.08+hi[ids])],axis=2).astype('f')
    with ThreadPoolExecutor(max_workers=min(THREADS,12))as pool:
        for a,b in pool.map(relative,[rank[:,:,k]for k in [0,1,2,3,4,5,6,7,8,12,13,14,19,23]]+
                                      [votes[:,:,j]for j in (0,1,2,3,4)]):
            context.append(a);evidence.append(b)
    contrasts=np.stack((rank[:,:,14]-rank[:,:,23],rank[:,:,7]-rank[:,:,13],
                        rank[:,:,6]-rank[:,:,11],rank[:,:,8]-rank[:,:,12],
                        np.sqrt(rank[:,:,0]*rank[:,:,4]),np.sqrt(rank[:,:,14]*rank[:,:,3])),2)
    evidence.append(contrasts)
    features=np.concatenate(evidence,2).astype('f2')
    features[~valid]=0.
    receptor=np.concatenate(context,1).astype('f')
    assert np.isfinite(features).all() and np.isfinite(receptor).all()
    return features,receptor
def run(unit,year):
    start=time.monotonic()
    h=historical()
    use=h.year==year;rows=h.row[use];key=year-2021
    signature=CARDS[key];a=ROOT/'seriesM'/f'{year}.json';m=pin(a,signature)
    assert m['plan']['workers']==ISSUE and not m['plan']['labels']
    z=read(a.with_suffix('.npz'),m['output'])
    np.testing.assert_array_equal(rows,z.row)
    p=ROOT/unit/f'{year}.json'
    dest=SCR/unit/f'{year}.npz'
    cfg=dict(plan=sha(PLAN),annual=SET,code=sha(__file__),transfer=signature,biology=INVENTORY,
             price=KNOWN,year=year,labels=False,receivers=stamp(rows),views=list(NAMES))
    if p.exists():
        r=pin(p,sha(p));assert r['config']==cfg and sha(dest)==r['features'];return
    orders={k:x[use]for k,x in roster(h).items()}
    for j,name in enumerate(z.names):
        if name in orders:np.testing.assert_array_equal(orders[name],z.ids[:,j])
        orders[str(name)]=z.ids[:,j]
    assert all(k in orders for k in NAMES)
    ids,valid,data,votes=assemble(orders)
    panel=h.dated[key];risk=panel['risk']
    ok=np.zeros(WIDTH,'?');ok[risk]=True
    # Some fixed rank lists extend beyond the dated risk set. Score eligible
    # addresses only. The two complete source lists must still be present.
    valid=valid&ok[ids]
    assert (valid.sum(1)>=32).all() and (data[valid][:,[0,14]]>0).sum()==len(rows)*64
    link=np.zeros((WIDTH,4),'f');link[risk]=panel['link'].astype('f')
    values,static=describe(ids,valid,data,votes,link)
    a,w=prices(h)
    log('FEATURES',year,ids.shape,valid.sum(),values.shape,static.shape)
    digest=save(dest,False,row=rows,ids=ids,valid=valid,x=values,lookup=static,
                risk=risk,annual=orders['annual'],mutual=orders['mutual_corrected'],
                prior=orders['duet'],resident=h.known[use],cost=a[use],penalty=w[use])
    stamp0=receipt(p,dict(config=cfg,features=digest,bytes=dest.stat().st_size,counts=int(valid.sum()),
                         records=len(rows),job=os.environ['PBS_JOBID'],release=os.environ['REL'],
                         seconds=time.monotonic()-start))
    log('SAVED',year,stamp0)
if __name__=='__main__':
    with threadpool_limits(1):run(sys.argv[1],2020+int(sys.argv[2]))
