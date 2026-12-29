"""Geometry conditional on the 48 closest reference ligands. No outcome reads."""
from core22 import *

K=48
BATCH=32
SCALES=[(1,.1),(4,.05)]
PATCH=N/"fields"
MAP=O/"cache/D_fp.npy"
DIGEST="21c724af5cee8af03425f1c9f9ede6b828710fc502595c9d52eaf56acdedd632"
VIEW="a8ca68ad27e2de0a8d6084d189327880689c392fc0971edc409e83e45b8dbe88"
ENCODE="D joint Dice, first 48 unique neighbours, five 2048-bit views"
FIELDSETS=("ligand","projected","reassigned")

def register(paths,f):
    name=f.relative_to(R).as_posix()
    value=sha(f)
    if name in paths:
        assert paths[name]==value
    paths[name]=value
    return value

def references(a,fp):
    z=read(C/"D/index.npz","ref","dev","groups")
    assert len(z["ref"])==848253 and len(z["dev"])==13824
    assert len(np.unique(np.concatenate([z["ref"],z["dev"]])))==862077
    assert not np.intersect1d(z["groups"][z["dev"]],z["groups"][z["ref"]]).size
    if a.stage==FIT:
        assert np.array_equal(z["groups"][z["dev"]],a.groups)
        names=[C/f"D/fit/d_{k:06d}.npz" for k in range(0,a.n,256)]
        probes=fp[z["dev"]]
        group=z["ref"]
    else:
        names=[C/"clean100/near.npz"]
        assert register(a.paths,C/"probes.npz")==VIEW
        probes=read(C/"probes.npz","x")["x"]
        group=np.arange(862077)
    cuts=[]
    for name in names:
        register(a.paths,name)
        cuts.append(read(name,"index","sim"))
    idx,similarity=[np.concatenate([s[k][:,:K]for s in cuts]) for k in ("index","sim")]
    assert idx.shape==similarity.shape==(a.n,K)
    assert 0<=idx.min() and idx.max()<len(group)
    assert np.all(np.diff(np.sort(idx,1),1,1)>0)
    assert np.all(np.diff(similarity,1,1)<=0)
    assert probes.shape==(a.n,5,256) and probes.dtype==np.uint8
    return probes,idx,group,similarity

def geometry(q,X):
    """Return per-view query-to-ligand affinity and mean ligand kernel."""
    n=len(q)
    views=np.empty((n,K,5),"f")
    gram=np.zeros((n,K,K),"f")
    for view in range(5):
        z=np.unpackbits(X[:,:,view],axis=-1).astype("f")
        p=np.unpackbits(q[:,None,view,:],axis=-1).astype("f")
        degree=z.sum(-1)
        values=z@z.swapaxes(-1,-2)
        denom=degree[:,:,None]+degree[:,None,:]
        score=(z@p.swapaxes(-1,-2)).squeeze(-1)
        views[:,:,view]=2*score/np.maximum(degree+p.sum(-1),1.)
        gram+=2*values/np.maximum(denom,1.)
        del z,values,denom,p
    gram/=5
    assert np.isfinite(views).all() and np.isfinite(gram).all()
    assert np.allclose(gram,gram.swapaxes(1,2))
    return views,gram

def records(a,local,candidates):
    """Compact indicator for same target on each of the selected local rows."""
    n=len(local)
    b=a.ref[local.ravel()]
    ii=np.repeat(np.arange(n*K),np.diff(b.indptr))
    members=(b.indices[:,None]==candidates[ii//K])
    out=np.zeros((n*K,64),np.float32)
    ij,c=np.where(members)
    out[ii[ij],c]=1.
    assert np.all(b.data==1)
    degree=np.diff(b.indptr).reshape(n,K).astype("f")
    return out.reshape(n,K,64),degree

def collect(votes,scale):
    return (scale[:,None,:]@votes).squeeze(1)

def absolute_fields(Y,s,views,degree):
    """Control fields do not use the geometry between any two neighbours."""
    x={};n=len(s)
    count=Y.sum(1)
    x["log_48_votes"]=np.log1p(count)
    x["log_8_votes"]=np.log1p(Y[:,:8].sum(1))
    x["log_1to2"]=np.log1p(collect(Y,(degree<=2).astype("f")))
    x["log_5plus"]=np.log1p(collect(Y,(degree>=5).astype("f")))
    x["nearest"]=(Y*s[:,:,None]).max(1)
    x["gap"]=s[:,:1]-x["nearest"]
    x["breadth_total"]=np.log1p(collect(Y,degree))
    x["breadth_mean"]=x["breadth_total"]-x["log_48_votes"]
    peak=np.stack([(Y*v[:,:,None]).max(1) for v in np.moveaxis(views,2,0)],2)
    for k in range(5):
        x[f"max_{k}"]=peak[:,:,k]
    x["max_all_views"]=peak.min(2)
    x["view_std"]=peak.std(2)
    x["common_all_views"]=(Y*views.min(2)[:,:,None]).max(1)
    x["view_corroboration"]=x["max_all_views"]-x["common_all_views"]
    for p in (1,4,16):
        raw=np.power(s,p)
        x[f"mass_{p}"]=collect(Y,raw)/np.maximum(raw.sum(1,keepdims=True),1.e-10)
        x[f"specific_{p}"]=collect(Y,raw/np.maximum(degree,1.))/np.maximum(raw.sum(1,keepdims=True),1.e-10)
    return x

def projections(Y,s,gram,degree,check=False):
    """Signed fitted components and diversity of participating support."""
    x={}
    eye=np.eye(K)[None,:,:]
    for p,ridge in SCALES:
        G=np.power(gram.astype("d"),p)
        v=np.power(s.astype("d"),p)
        w=np.linalg.solve(G+ridge*eye,v[:,:,None])[:,:,0]
        if check:
            for i in (0,len(Y)-1):
                np.testing.assert_allclose((G[i]+ridge*eye[0])@w[i],v[i],atol=1.e-10)
        a=collect(Y,w)
        denom=collect(Y,abs(w))
        z=np.maximum(w,0.)
        mass=collect(Y,z)
        agrees=collect(Y,v)
        correl=np.sum((G@(Y*v[:,:,None]))*Y*v[:,:,None],1)
        delta=correl-collect(Y,v*v)
        distinct=agrees**2/np.maximum(correl,1.e-8)
        isolated=z/np.maximum(1.,(G@v[:,:,None])[:,:,0])
        info=np.sum(v*w,1,keepdims=True)
        common=np.sum(w<0,axis=1,keepdims=True)/K
        fields=dict(prediction=a,positive=mass,negative=mass-a,
            supported=a/np.maximum(denom,.01),fraction=mass/np.maximum(z.sum(1,keepdims=True),.01),
            specific=collect(Y,w/np.maximum(1,degree)),
            broad=collect(Y,w*(degree>=5)),
            max_positive=(Y*z[:,:,None]).max(1),
            max_negative=(Y*(z-w)[:,:,None]).max(1),
            distinct=distinct,correlated=delta/np.maximum(agrees**2,.01),
            isolated=collect(Y,isolated),
            energy=np.broadcast_to(info,a.shape),
            inhibition=np.broadcast_to(common,a.shape))
        x.update({k+"_"+str(p):arr for k,arr in fields.items()})
    return x

def stack(fields):
    x=np.stack(list(fields.values()),axis=2).astype("f")
    assert np.isfinite(x).all()
    return x

def generate(stage,fp):
    card=PATCH/(stage+".json");binary=card.with_suffix(".npz")
    code=signed("local22.py")
    if card.exists():
        obj=get(card)
        assert obj["program"]==code and obj["packet"]==sha(binary)
        log("existing",stage,sha(card))
        return
    clock=time.time()
    a=source(stage)
    probes,idx,ref,sim=references(a,fp)
    a.paths[MAP.relative_to(R).as_posix()]=DIGEST
    rng=np.random.default_rng(412309)
    order=np.arange(K).reshape(-1,8)[None,:,:]
    perm=(np.argsort(rng.random((a.n,K//8,8)),axis=2)+order[:,:,:1]).reshape(a.n,K)
    assert np.all(np.sort(perm,1)==np.arange(K))
    results={}
    max_error=0;names={}
    for lo in range(0,a.n,BATCH):
        sl=slice(lo,lo+BATCH)
        local=idx[sl];n=len(local)
        X=fp[ref[local]]
        views,G=geometry(probes[sl],X)
        s=views.mean(2)
        err=abs(s-sim[sl]).max()
        max_error=max(max_error,float(err))
        assert err<2.e-6,(lo,err)
        Y,deg=records(a,local,a.ids[sl])
        j=perm[sl]
        Q=G[np.arange(n)[:,None,None],j[:,:,None],j[:,None,:]]
        if lo==0 or lo+BATCH>=a.n:
            for i in (0,n-1):
                verify=a.ref[local[i]][:,a.ids[sl][i]].toarray()
                assert np.array_equal(Y[i],verify)
                np.testing.assert_allclose(np.linalg.eigvalsh(G[i]),np.linalg.eigvalsh(Q[i]),atol=1.e-5)
        blocks=(absolute_fields(Y,s,views,deg),
                projections(Y,s,G,deg,lo==0),
                projections(Y,s,Q,deg,lo==0))
        for key,items in zip(FIELDSETS,blocks,strict=True):
            vals=stack(items)
            if key not in results:
                results[key]=np.empty((a.n,64,vals.shape[2]),"f")
                names[key]=list(items)
            assert names[key]==list(items)
            results[key][sl]=vals
        if lo%1024==0:
            log("geometries",stage,lo+n,round(time.time()-clock,1),max_error)
    save(binary,ids=a.ids,**results)
    assert names["projected"]==names["reassigned"]
    js(card,dict(stage=stage,rows=a.n,reference=a.ref.shape[0],targets=len(a.axis),ligands=K,views=5,fields=names,
         code="Local treatment of training ligands only",program=code,inputs=a.paths,packet=sha(binary),
         unfitted_application=True,reassignment_seed=412309,nearest=ENCODE,max_similarity_error=max_error,
         refit_stage=stage,reference_contacts=int(a.ref.nnz),uses_application_labels=False,seconds=time.time()-clock))
    log("verified",stage,round(time.time()-clock,1),sha(card),round(binary.stat().st_size/2**20,3))

if __name__=="__main__":
    with threadpool_limits(1):
        assert sha(MAP)==DIGEST
        memory=np.load(MAP,mmap_mode="r")
        assert memory.shape==(862077,5,256) and memory.dtype==np.uint8
        for stage in (FIT,APPLY):
            generate(stage,memory)
