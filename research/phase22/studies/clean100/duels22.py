"""Paired competing reports. No outcome from any benchmark is read here."""
from core22 import *
from fit22 import SEEDS,ROLES
from local22 import register

SIDE=10
U,V=np.triu_indices(SIDE,1)
SIZE=len(U)
assert SIZE==45
SETTINGS=("historical","contrast")
HEADS=("uniform","emphasised")
PANELS=("original","diagonal")
FIELDS=N/"duel_fields"
FITS=N/"duel_fits"
FILES=("duels22.py","CONTEST.md","local22.py","fit22.py")
ROUNDS=128

def readnear(a):
    paths=[C/f"D/fit/d_{lo:06d}.npz" for lo in range(0,a.n,256)] if a.stage==FIT else [C/"clean100/near.npz"]
    bundles=[]
    for p in paths:
        register(a.paths,p)
        bundles.append(read(p,"index","sim"))
    idx,sim=[np.concatenate([b[k]for b in bundles])for k in ("index","sim")]
    assert idx.shape==sim.shape==(a.n,224)
    assert 0<=idx.min() and idx.max()<a.ref.shape[0] and np.isfinite(sim).all()
    assert sim.max()<1.00001 and sim.min()>=0
    for q in (slice(0,192),slice(192,224)):
        assert np.all(np.diff(np.sort(idx[:,q],1),axis=1)>0) and np.all(np.diff(sim[:,q],axis=1)<=0)
    return idx,sim

def orientations(x):
    return (x[:,U]-x[:,V],(x[:,U]+x[:,V])*.5)

def scaffold(a,f):
    ids=a.ids[np.arange(a.n)[:,None],f]
    shape=(a.n,SIZE)
    stats=prior.basic(a)[np.arange(a.n)[:,None],f]
    broad=np.bincount(a.ref[np.diff(a.ref.indptr)>=5].indices,minlength=len(a.axis))
    strength=np.log((broad[ids]+.5)/(a.freq[ids]+1.)).astype("f")
    z=np.concatenate([stats,strength[:,:,None]],axis=2)
    del stats
    assert z.shape==(a.n,SIDE,30) and np.isfinite(z).all()
    difference,mean=orientations(z)
    core=np.concatenate([difference,mean],axis=-1)
    assert core.shape==shape+(60,)
    return ids,core

def co_membership(Y,j,targets):
    n=len(j);width=j.shape[1]
    z=Y[j.ravel()]
    positions=np.repeat(np.arange(n*width),np.diff(z.indptr))
    rows,u=np.where(z.indices[:,None]==targets[positions//width])
    x=np.zeros((n*width,SIDE),"f")
    x[positions[rows],u]=1.
    return x.reshape(n,width,SIDE),np.diff(z.indptr).reshape(n,width)

def mechanism(a,j,s,candidate,check=False):
    y,deg=co_membership(a.ref,j,candidate)
    if check:
        for b in (0,len(j)-1):
            truth=a.ref[j[b]][:,candidate[b]].toarray()
            assert np.array_equal(y[b],truth)
            assert np.array_equal(deg[b],np.diff(a.ref[j[b]].indptr))
    delta=[]
    same=[]
    names=[]
    def add(name,one,two,shared):
        assert one.shape==two.shape==shared.shape==(len(j),SIZE)
        assert min(one.min(),two.min(),shared.min())>=-2.e-4
        one=np.maximum(0.,one);two=np.maximum(0.,two)
        total=one+two
        delta.extend([one-two,np.log1p(one)-np.log1p(two),(one-two)/(total+.5)])
        same.extend([total,np.log1p(shared),shared/(total+shared+.5)])
        names.append(name)
    for view,col in (("joint",slice(0,192)),("morgan",slice(192,224))):
        x=y[:,col];near=s[:,col]
        degree=deg[:,col]
        power=near-near[:,:1]
        settings={"uniform":np.ones_like(near),"local":np.exp(15*power),
                  "close":np.exp(45*power),"broad":np.exp(18*power)*(degree>=5)}
        for label,weight in settings.items():
            # Pairwise intersections and exclusive supports for all 45 rival pairs.
            weighted=x*weight[:,:,None]
            hits=weighted.sum(axis=1)
            joint=(weighted.swapaxes(1,2)@x)[:,U,V]
            if check:
                for k in (0,7,44):
                    i,t=U[k],V[k]
                    np.testing.assert_allclose(joint[:,k],np.sum(weight*x[:,:,i]*x[:,:,t],axis=1),
                             atol=1.e-4,rtol=1.e-5)
            add(view+"_"+label,hits[:,U]-joint,hits[:,V]-joint,joint)
        # Nearest truly exclusive donor for either rival, and nearest joint hit.
        u=x[:,:,U];v=x[:,:,V];q=near[:,:,None]
        top_u=(q*u*(1.-v)).max(axis=1);top_v=(q*v*(1.-u)).max(axis=1)
        top_tie=(q*v*u).max(axis=1)
        delta.extend([top_u-top_v, (top_u>0.).astype("f")-(top_v>0.).astype("f")])
        same.extend([np.maximum(top_u,top_v),top_tie])
    assert len(delta)==len(same)==28 and len(names)==8
    w=np.stack(delta+same,axis=2).astype("f")
    assert np.isfinite(w).all()
    return w

def construct(stage,panel):
    assert panel in PANELS
    FIELDS.mkdir(parents=True,exist_ok=True)
    path=FIELDS/f"{stage}_{panel}.json";packet=path.with_suffix(".npz")
    expected=signed(*FILES)
    if path.exists():
        card=get(path)
        assert card["program"]==expected and card["features"]==sha(packet)
        return
    a=source(stage)
    ids,core=scaffold(a,a.order if panel=="original"else a.diag)
    idx,s=readnear(a)
    features=np.empty((a.n,SIZE,56),"f")
    for lo in range(0,a.n,128):
        sl=slice(lo,lo+128)
        features[sl]=mechanism(a,idx[sl],s[sl],ids[sl],lo==0 or lo+128>=a.n)
    assert np.isfinite(features).all()
    save(packet,core=core,extra=features,ids=ids)
    js(path,dict(packet=stage,panel=panel,program=expected,features=sha(packet),sources=a.paths,
          rows=a.n,roles=SIZE,slots=SIDE,geometry=["historical 30 differences and 30 means",
              "28 additional differences and 28 symmetric summaries"],
          uses_application_labels=False,reads_alternative_training=False))
    log("fields",stage,panel,sha(path),round(packet.stat().st_size/2**20,2))

def matrix(stage,panel,variant,index=None):
    assert variant in SETTINGS
    path=FIELDS/f"{stage}_{panel}.json";packet=path.with_suffix(".npz")
    card=get(path)
    assert card["program"]==signed(*FILES) and card["features"]==sha(packet)
    assert not card["uses_application_labels"]
    with np.load(packet)as z:
        sl=slice(None)if index is None else index
        base=z["core"][sl];ids=z["ids"][sl]
        if variant=="contrast":
            aux=z["extra"][sl]
            x=np.concatenate([base,aux],axis=2)
        else:
            x=base
    sign=np.ones(x.shape[2],"f")
    sign[:30]=-1
    if variant=="contrast":
        sign[60:88]=-1
    return x,sign,ids

if __name__=="__main__":
    with threadpool_limits(1):
        for stage in (FIT,APPLY):
            for panel in PANELS:
                construct(stage,panel)
                gc.collect()
