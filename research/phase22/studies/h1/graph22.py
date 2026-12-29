"""Construct common temporal supplies, excluding aliases and guarded inputs.

This experiment uses only fingerprints, historical molecular predictions and
the pre-existing safety mask. Full graph contacts are independently checked.
No test outcome file is available to either stage of issue.
"""
from pathlib import Path
import os,json,sys,hashlib,time,subprocess,ctypes as ct
import numpy as np
ROOT=Path(os.environ['XXII'])
INPUT=ROOT/'inputs/joint/h1A'
OUT=ROOT/'results/h1'
SCR=Path(os.environ['SCR'])/'h1'
PUBLIC=Path(os.environ['XX'])/'inputs/competition/response_a/public.npz'
HEADER='aff425ceaa2fc08a9d658244340f3f692f8b817e6182c12b0318b888b166a0f4'
UPLOAD='70088e42bfd144b0efc4b1ca0154fd8053e970ebb47aa95c10f656027b1f0b6b'
GRAPH='a59d5b5302d8dc5a4b6b1492ccf3d0a6d7194b89b6cf7b4219ebb2cac9505ef7'
CPP=Path(__file__).with_name('library22.cpp')
N=107869
L=['full','different_core','random16','random128','random1024','related16','related128','related1024',
   'mixed128','mixed1024']
WEIGHT=[.46,.18,.14,.12,.10]
THREADS=int(os.environ['THREADS'])
def sha(f):
    with f.open('rb')as h:return hashlib.file_digest(h,'sha256').hexdigest()
def write(p,x):
    p.parent.mkdir(exist_ok=True,parents=True)
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(x,sort_keys=True,indent=1,allow_nan=False)+'\n')
    t.replace(p)
def prepare():
    file=ROOT/'receipts'/('joint22menusA-'+UPLOAD[:16]+'.json')
    assert sha(file)==UPLOAD
    r=json.loads(file.read_bytes())
    assert set(r)=={'inputs/joint/h1A/menus.json','inputs/joint/h1A/menus.npz'}
    for k,m in r.items():
        f=ROOT/k
        assert f.stat().st_size==m['bytes']and sha(f)==m['sha256']
    meta=json.loads((INPUT/'menus.json').read_bytes())
    assert sha(PUBLIC)==meta['public']==HEADER and not meta['receiving_outcomes']
    with np.load(INPUT/'menus.npz')as f:return {k:f[k] for k in f.files}

def engine():
    assert sha(CPP)==GRAPH
    so=Path(os.environ['TMPDIR'])/'graph.so'
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-mpopcnt','-fPIC','-shared','-fopenmp',
                    str(CPP),'-o',str(so)],check=True)
    m=ct.CDLL(str(so))
    m.cluster.argtypes=[ct.c_int]*3+[ct.c_void_p]*5
    m.cluster.restype=None
    m.build.argtypes=[ct.c_int]*3+[ct.c_void_p]*8
    m.build.restype=None
    return m
def ptr(*arr):
    assert all(a.flags.c_contiguous and a.flags.aligned for a in arr)
    return [a.ctypes.data for a in arr]
def validate(x,c,v,keep,owners,g,idx,w):
    # Distinct random probes include fully eligible, fragmented and duplicate contexts.
    rng=np.random.default_rng(675)
    probes=np.r_[rng.choice(v,8,replace=False),np.flatnonzero(keep&(owners!=np.arange(N)))[:2]]
    bits=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(1).astype('u1')
    for q in probes:
        allowed=v[owners[v]!=owners[q]]
        a,b,d,e=g[allowed].T
        vq=g[q]
        masks=[np.ones(len(a),bool),a!=vq[0],b//16==vq[1]//16,b//128==vq[1]//128,b//1024==vq[1]//1024,
               d//16==vq[2]//16,d//128==vq[2]//128,d//1024==vq[2]//1024,e//8==vq[3]//8,e//64==vq[3]//64]
        z=np.zeros(len(allowed))
        for j,wt in enumerate(WEIGHT):
            s=bits[x[allowed,j]&x[q,j]].sum(1).astype('i4')
            z+=wt*s/np.maximum(1,c[q,j]+c[allowed,j]-s)
        for j,mask in enumerate(masks):
            voters=idx[q,j]
            sel=voters>=0
            candidates=allowed[mask]
            assert sel.sum()==min(32,len(candidates))
            assert np.isin(voters[sel],candidates).all()and len(set(voters[sel]))==sel.sum()
            np.testing.assert_allclose(w[q,j,sel],np.sort(z[mask])[::-1][:32],atol=3.e-7)
            np.testing.assert_allclose(w[q,j,sel],z[np.searchsorted(allowed,voters[sel])],atol=3.e-7)
    return len(probes)
def run(tag):
    start=time.monotonic()
    z=prepare()
    clean=z['clean'].astype('i4');owners=z['owner']
    assert clean.sum()==107767 and owners.dtype==np.int32
    with np.load(PUBLIC)as f:
        np.testing.assert_array_equal(clean,f['no_fp']&~f['guard'])
        x=np.ascontiguousarray(f['x'])
    assert x.dtype==np.uint8 and x.shape==(N,5,256)
    indices=np.flatnonzero(clean)
    live,initial,back=np.unique(owners[indices],return_index=True,return_inverse=True)
    speaker=indices[initial].astype('i4')
    v=np.sort(speaker)
    count=len(v)
    bits=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(1).astype('u1')
    c=np.ascontiguousarray(bits[x].sum(2,dtype='i4'))
    assert (c[:,0]>0).all()
    rng=np.random.default_rng(190427)
    m=engine()
    pivot=rng.choice(v,1792,replace=False).astype('i4')
    labels=np.empty((N,3),'i4');near=np.empty((N,3),'f4')
    m.cluster(N,len(pivot),THREADS,*ptr(x,c,pivot,labels,near))
    order=np.lexsort((speaker,-near[speaker,0],labels[speaker,2],labels[speaker,1],labels[speaker,0]))
    related=np.argsort(order)
    mixed=rng.permutation((count+15)//16)[related//16]
    plans=np.column_stack((rng.permutation(count),related,mixed)).astype('i4')
    group=np.zeros((N,4),'i4')
    group[:,0]=z['scaffold']
    group[indices,1:]=plans[back.ravel()]
    assert np.unique(owners[v]).size==count and np.all(owners[indices]==owners[speaker[back.ravel()]])
    idx=np.full((N,len(L),32),-1,'i4');w=np.zeros_like(idx,dtype='f4')
    print('GRAPH START',N,count,THREADS,float(near[:,0].mean()),flush=True)
    m.build(N,count,THREADS,*ptr(x,c,v,clean,owners,group,idx,w))
    assert (idx[clean==0]==-1).all() and np.all(np.diff(w,axis=2)<=0)
    assert not ((idx>=0)&(owners[:,None,None]==owners[idx])).any()
    print('BUILT',time.monotonic()-start,flush=True)
    checks=validate(x,c,v,clean.astype(bool),owners,group,idx,w)
    file=SCR/tag/'peers.npz';file.parent.mkdir(exist_ok=True,parents=True)
    with file.open('wb')as f:np.savez(f,idx=idx,weight=w,group=group,labels=np.asarray(L),speaker=v,clean=clean)
    report=OUT/tag/'verified.json'
    rec=dict(speakers=count,eligible=len(indices),queries=N,graphs=L,source=sha(Path(__file__)),kernel=GRAPH,
           beta=WEIGHT,upload=UPLOAD,fingerprints=HEADER,asset=sha(file),checks=int(checks*len(L)),outcomes=False,
           avg_top=np.mean(w[indices,:,0],axis=0,dtype='d').tolist(),seconds=round(time.monotonic()-start,2),
           job=os.environ['PBS_JOBID'],version=os.environ['REL'])
    write(report,rec)
    print('VERIFIED',sha(report),rec['seconds'],rec['avg_top'],flush=True)
if __name__=='__main__':run(sys.argv[1])
