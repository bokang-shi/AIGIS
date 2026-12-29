"""Fit each historical receptor on its own finite chemical basis."""
import json,os,sys,time,ctypes,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.linalg import solve
from threadpoolctl import threadpool_limits
from analogue_issue22 import source,data,kernels,ENDPOINTS,Q,T,sha,OUT,SCR,THREADS,log,note
from slice22 import HERE,CELLS
PLAN=HERE/'RIDGE.md'
CPP=HERE/'ridge22.cpp'
VIEWS=('Mean','Amount','Select','Profile','Shuffle','Receptor','Reassign')
WIDTH=768


def compile_basis():
    lib=Path(os.environ['TMPDIR'])/'ridge_kernel.so'
    subprocess.run(['g++','-std=c++17','-march=native','-fPIC','-shared','-O3',
                    str(CPP),'-o',str(lib)],check=True)
    fn=ctypes.CDLL(str(lib)).historical
    fn.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*5+[ctypes.c_int]
    fn.restype=None
    return fn


def ridge(X,gram,query,w,Y,lam):
    # Equivalent to a penalised RKHS fit restricted to the historical basis.
    # Diagonal jitter makes repeated fingerprints safe. Penalise the intercept
    # weakly to shrink very small panels towards a neutral forecast.
    C=X.T*w
    mass=C.sum(1)
    base=w@Y
    total=w.sum()+4.
    L=C@X+lam*gram-np.outer(mass,mass)/total
    L.flat[::len(L)+1]+=.0001
    V=C@Y-np.outer(mass,base)/total
    B=solve(L,V,assume_a='pos',check_finite=False)
    return query@B+(base-mass@B)/total


def run(key,power):
    assert power in (1,2) and __debug__
    start=time.monotonic()
    home=OUT/key;home.mkdir(parents=True,exist_ok=True)
    dest=SCR/key;dest.mkdir(parents=True,exist_ok=True)
    read,n,pin,dot,size=source('frExactBank')
    paths=[Path(__file__),CPP,PLAN,HERE/'analogue_issue22.py',HERE/'analogue22.py',HERE/'slice22.py']
    cfg=dict(power=power,source=pin,width=WIDTH,code={p.name:sha(p)for p in paths},labels=False)
    assert not (home/'issued.json').exists()
    final=home/'complete.json'
    if not final.exists():
        x=read('x')
        assert (x.shape,x.dtype,x.flags.c_contiguous)==((n+Q,5,256),np.uint8,True)
        assert size.dtype==np.uint16 and size.flags.c_contiguous
        fn=compile_basis()
        m,t,e,precision,cols=data(read)
        m=np.ascontiguousarray(m,dtype='i4')
        count=np.bincount(t,minlength=T)
        seq=np.argsort(t,kind='stable')
        cuts=np.r_[0,count.cumsum()]
        g=kernels(read)
        # Verify the C++ training map against the independently tabulated
        # query intersections on an exact subset before fitting.
        def basis(ids,reference):
            assert ids.flags.c_contiguous and reference.flags.c_contiguous
            assert ids.dtype==reference.dtype==np.int32
            y=np.empty((len(ids),len(reference)),dtype='d')
            fn(len(ids),len(reference),x.ctypes.data,size.ctypes.data,ids.ctypes.data,
               reference.ctypes.data,y.ctypes.data,power)
            return y
        def receiving(landmarks):
            y=dot[:,landmarks,:].astype('d')
            den=size[n:,None,:]+size[None,landmarks,:]-y
            return np.mean((y/den.clip(1.))**power,axis=2)
        small=np.arange(0,n,2567,dtype='i4')
        np.testing.assert_allclose(basis(np.arange(n,n+Q,dtype='i4'),small),
                                   receiving(small),atol=1.e-12,rtol=1.e-12)
        outputs=np.zeros((4,Q,T,5),dtype='f')
        unique=np.zeros(T,dtype='i4')
        used=np.zeros(T,dtype='i4')
        def fit(j):
            ids=seq[cuts[j]:cuts[j+1]]
            z=ids[cols[ids,2]>0]
            if not len(z):return
            rng=np.random.default_rng(83123+j)
            a,index=np.unique(m[z],return_inverse=True)
            index=index.ravel()
            a=np.ascontiguousarray(a,dtype='i4')
            chosen=np.sort(rng.choice(len(a),size=min(WIDTH,len(a)),replace=False))
            landmarks=np.ascontiguousarray(a[chosen])
            unique[j]=len(a);used[j]=len(z)
            K=basis(a,landmarks)
            gram=K[chosen]
            assert np.allclose(gram,gram.T,rtol=1.e-10,atol=1.e-10)
            X=K[index]
            Z=receiving(landmarks)
            chem=cols[z].astype('d')
            potency=.72*chem[:,3]+.52*chem[:,1]
            contrast=.45*chem[:,4]+.65*chem[:,5]+.80*chem[:,6]
            Y=np.stack([potency,contrast,potency+contrast],axis=1)
            mix=Y[:,2].copy()
            for ep in np.unique(e[z]):
                ix=np.flatnonzero(e[z]==ep)
                mix[ix]=mix[rng.permutation(ix)]
            Y=np.column_stack((Y,mix))
            # Aggregate at the ligand first to treat every historical
            # observation under identical weights for both estimators.
            R=Z if len(a)==len(chosen) else np.hstack([receiving(a[k:k+640])for k in range(0,len(a),640)])
            R=R**(6 if power==1 else 3)
            for k in range(4):
                ww=(np.where(e[z]==k,1.,.135) if k<3 else np.asarray([.87,1.,1.,.42])[e[z]])
                w=ww*precision[z]
                pred=ridge(X,gram,Z,w,Y,.5)
                mass=np.bincount(index,weights=w,minlength=len(a))
                signal=np.bincount(index,weights=w*potency,minlength=len(a))
                intercept=(w@potency)/(w.sum()+4.)
                control=(R@signal+.015*intercept)/(R@mass+.015)
                np.testing.assert_allclose(pred[:,2],pred[:,0]+pred[:,1],atol=1.e-6,rtol=1.e-6)
                outputs[k,:,j,:]=np.column_stack((control,pred))
        log('PANELS',len(seq),count.max(),int((count>0).sum()))
        with ThreadPoolExecutor(max_workers=min(THREADS,16))as pool:
            for v,_ in enumerate(pool.map(fit,np.argsort(-count))):
                if not v%300:log('progress',v,round(time.monotonic()-start,2))
        assert used.sum()==int(cols[:,2].sum()) and np.isfinite(outputs).all()
        parts={}
        for k,ep in enumerate(ENDPOINTS):
            values=outputs[k]
            y=values[:,:,3]
            joined=[.75*y+.25*(g[name]@y.T).T for name in ('receptor','relabel')]
            p=dest/(ep+'.npy')
            with p.open('wb')as stream:np.save(stream,np.dstack([values]+joined),allow_pickle=False)
            parts[ep]=sha(p)
        note(final,dict(config=cfg,files=parts,targets=int((used>0).sum()),records=int(used.sum()),
             capped=int((unique>WIDTH).sum()),ligand_pairs=int(unique.sum()),
             seconds=time.monotonic()-start,job=os.environ['PBS_JOBID'],release=os.environ['REL']))
    meta=json.loads(final.read_bytes())
    assert meta['config']==cfg and set(meta['files'])==set(ENDPOINTS)
    for ep in ENDPOINTS:assert sha(dest/(ep+'.npy'))==meta['files'][ep]
    # Only after sealing all matrices, extract the registered cells.
    assert sha(HERE/'grade_cells.npz')==CELLS
    with np.load(HERE/'grade_cells.npz')as f:i,j=f['i'],f['j']
    assert i.shape==j.shape==(9837,)
    measurements={}
    for ep in ENDPOINTS:
        block=np.load(dest/(ep+'.npy'),mmap_mode='r',allow_pickle=False)
        assert block.shape==(Q,T,len(VIEWS)) and np.isfinite(block).all()
        for r,what in enumerate(VIEWS):
            name='ridge'+str(power)+what+ep
            scores=block[:,:,r].astype('d')
            v=scores[i,j]
            measurements[name]=v
            measurements[name+'__global']=(v-scores.mean())/max(scores.std(),1.e-7)
            measurements[name+'__std']=(v-scores.mean(1)[i])/scores.std(1)[i].clip(1.e-7)
    assert len(measurements)==84 and all(np.isfinite(x).all()for x in measurements.values())
    p=home/'issued.npz'
    np.savez_compressed(p,**measurements)
    h=note(home/'issued.json',dict(index=CELLS,source=sha(final),sha=sha(p),count=len(measurements),
                  config=cfg,job=os.environ['PBS_JOBID']))
    log('ISSUED',h,round(time.monotonic()-start,2))


if __name__=='__main__':
    with threadpool_limits(1):run(sys.argv[1],int(sys.argv[2]))
