"""Historical examples for the blocked development panel.

Select prior events separately for every molecular structure and kinase from
the permitted 60,130 donor molecules. Rank by chemistry before reading signs.
This stage never reads outcomes from the receiving panel.
"""
import ctypes as ct
import os,sys,time,subprocess,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits
import approved22 as u
from io22 import sha,signed,note,log,THREADS,save,provenance
SRC=u.KIN/'results/kinase/analogue_a'
ARCH=Path(os.environ['XX_SCR'])/'kinase/analogue_a'
TMP=Path(os.environ['SCR'])/'kinase'
INDEX='5c2b5d1652837718098f09f5dd6c724e3a826e78608445d7a9be19f7e186395f'
LIG='1a2c0be8702012f2aaf8f20b4e8b051a8bb1fb1a29025896c8eef526dba8fc18'
BASIS='44864da570c7701ca94691d95e502b7d5fa3df7f1680da2a70878cce57a48731'
H=60130
Q=947
T=424
K=16
CHANNELS=['circular','stereo','feature','pairs','torsions','triples','stereo_rare','feature_rare','language']
SOURCE=Path(__file__).with_name('match22.cpp')

def axes():
    doc=signed(SRC/'index.json',INDEX)
    assert sha(SRC/'index.npz')==doc['index']
    with np.load(SRC/'index.npz')as z:
        ref=z['ref'];frame=z['frame'];stereo=z['stereo']
    assert len(ref)==H and len(frame)==len(stereo)==H+Q
    assert sha(u.b.FILES/'ligands.npz')==LIG and sha(u.b.FILES/'surface.npz')==u.SCREEN
    with np.load(u.b.FILES/'ligands.npz')as z:forbidden=z['exclude']
    with np.load(u.b.FILES/'surface.npz')as z:
        valid=~forbidden[z['evidence_lig']]
        assert valid.sum()==114796 and forbidden.sum()==22
        ev={k[9:]:z[k][valid]for k in z.files if k.startswith('evidence_')}
    origins=np.searchsorted(ref,ev['lig']).astype('i4')
    np.testing.assert_array_equal(ref[origins],ev['lig'])
    assert np.unique(origins).size==H and np.unique(ev['target']).size==407
    return doc,ref,frame,stereo,ev,origins

def scores(doc,ref,dest):
    def run(j):
        since=time.monotonic()
        field=CHANNELS[j].split('_')[0]
        path=ARCH/(field+'.npz')
        assert sha(path)==doc['keys'][field]['file']
        with np.load(path)as f:
            x=csr_matrix((f['x'],f['col'],f['ptr']),shape=(H+Q,len(f['keys'])))
        x.sort_indices()
        x.data=np.sqrt(np.clip(x.data,0,12)).astype('f')
        if '_rare'in CHANNELS[j]:
            freq=np.bincount(x[:H].indices,minlength=x.shape[1])
            idf=np.log((H+8.)/(freq+8.)).clip(.12)**.38
            x.data*=idf[x.indices].astype('f')
        norm=np.asarray(x.multiply(x).sum(1)).ravel()
        train=x[:H].T.tocsr()
        for i in range(0,Q,32):
            e=min(i+32,Q)
            z=(x[H+i:H+e]@train).toarray()
            dest[j,i:e]=z/(norm[H+i:H+e,None]+norm[None,:H]-z).clip(1.e-7)
        assert np.min(dest[j])>=0 and np.max(dest[j])<=1.0002
        log('CHEM',field,j,round(time.monotonic()-since,2))
    with ThreadPoolExecutor(max_workers=8)as pool:
        work=[pool.submit(run,j)for j in range(8)]
        assert sha(u.b.FILES/'basis.npz')==BASIS
        with np.load(u.b.FILES/'basis.npz')as f:
            ix=np.r_[ref,63869+np.arange(Q)]
            v=f['features'][ix].astype('f')
            keep=f['valid'][ix].astype(bool)
        x=v[:H][keep[:H]]
        v-=x.mean(0,dtype='d').astype('f')
        v/=x.std(0,dtype='d').astype('f').clip(.003)
        v[~keep]=0
        v=v.clip(-6,6).reshape(H+Q,-1)
        v/=np.linalg.norm(v,axis=1,keepdims=True).clip(.0001)
        with threadpool_limits(limits=max(1,THREADS-8),user_api='blas'):
            dest[8]=v[H:]@v[:H].T
        for w in work:w.result()
    assert np.isfinite(dest).all()

def events(ev,origin,frame):
    t=ev['target'];c=ev['channel']
    # Include context in the original assay, conditional on prior measurements.
    # Assignments use no panel labels or modality selection from the receiver.
    def context(key,signal):
        _,inv,count=np.unique(key,return_inverse=True,return_counts=True)
        inv=inv.ravel()
        total=np.bincount(inv,weights=signal)
        n=count[inv]
        return np.log1p(n),(total[inv]-signal)/np.maximum(1,n-1)
    dose=ev['dose'];value=ev['value'];sign=ev['sign']
    count,background=context(origin*2+c,dose)
    _,bulk=context(origin*2+c,sign)
    frequency,profile=context(2*t+c,dose)
    _,balance=context(2*t+c,sign)
    frame_n,near=context((frame[origin].astype('i8')*T+t)*2+c,dose)
    _,near_y=context((frame[origin].astype('i8')*T+t)*2+c,sign)
    prior=np.column_stack([c,np.log1p(ev['count']),ev['exact'],count,frequency,frame_n])
    bio=np.column_stack([value,sign,dose,ev['panel_center'],background,bulk,profile,balance,near,
                         near_y,dose-near,sign-near_y,dose-background,sign-bulk])
    rng=np.random.default_rng(17639)
    keys=t*2+c
    p=np.arange(len(keys))
    for g in np.unique(keys):
        keep=np.flatnonzero(keys==g)
        p[keep]=rng.permutation(keep)
    np.testing.assert_array_equal(keys[p],keys)
    return prior.astype('f'),bio.astype('f'),p

def generate(label):
    since=time.monotonic()
    dest=u.OUTPUT/label
    scratch=TMP/label
    dest.mkdir(exist_ok=True,parents=True);scratch.mkdir(exist_ok=True,parents=True)
    doc,ref,frame,stereo,ev,origin=axes()
    sims=np.empty((len(CHANNELS),Q,H),'f')
    scores(doc,ref,sims)
    loc=Path(os.environ['TMPDIR'])/'match.so'
    subprocess.run(['g++','-O3','-march=native','-shared','-fopenmp','-fPIC','-std=c++17',str(SOURCE),'-o',str(loc)],check=True)
    fn=ct.CDLL(str(loc)).match
    fn.argtypes=[ct.c_int]+[ct.c_void_p]*6;fn.restype=None
    order=np.argsort(ev['target'],kind='stable').astype('i4')
    cuts=np.r_[0,np.cumsum(np.bincount(ev['target'],minlength=T))].astype('i4')
    ids=np.full((Q,T,K),-1,'i4')
    a=np.ascontiguousarray(frame,'i4')
    values=[sims,origin,a,cuts,order,ids]
    assert all(x.flags.c_contiguous and x.itemsize==4 for x in values)
    fn(THREADS,*[x.ctypes.data for x in values])
    valid=ids>=0
    assert np.max(ids)<len(origin)
    expected=np.broadcast_to(np.minimum(np.diff(cuts),K),(Q,T))
    np.testing.assert_array_equal(valid.sum(2),expected)
    assert (ev['target'][ids][valid]==np.broadcast_to(np.arange(T)[None,:,None],ids.shape)[valid]).all()
    sort=np.sort(ids,axis=2)
    assert not ((np.diff(sort,axis=2)==0)&(sort[:,:,:-1]>=0)).any()
    # Independent maximum checks across receptors of different sizes.
    rng=np.random.default_rng(6713)
    for q in rng.integers(0,Q,8):
        s=np.einsum('v,vl->l',[.16,.22,.12,.12,.08,.04,.12,.08,.06],sims[:,q])
        for t in np.flatnonzero(np.diff(cuts)):
            m=s[origin[order[cuts[t]:cuts[t+1]]]].max()
            assert m-s[origin[ids[q,t,0]]]<2.e-6
    prior,bio,perm=events(ev,origin,frame)
    sim=np.empty((Q,T,K,len(CHANNELS)+3),'f2')
    for q in range(Q):
        near=origin[ids[q]]
        sim[q,:,:,:-3]=sims[:,q].T[near]
        sim[q,:,:,-3]=frame[H+q]==frame[near]
        sim[q,:,:,-2]=stereo[H+q]>0
        sim[q,:,:,-1]=stereo[near]>0
    sim[~valid]=0.
    assert np.isfinite(sim).all()
    fs=save(scratch/'evidence.npz',sim=sim,ids=ids,metadata=prior,signs=bio,permutation=perm)
    ix=save(dest/'supports.npz',ids=ids,metadata=prior,signs=bio,permutation=perm)
    log('VERIFIED',note(dest/'verified.json',dict(**provenance(__file__),cpp=sha(SOURCE),surface=u.SCREEN,
        axis=INDEX,chemistry=LIG,molecular=BASIS,fields=CHANNELS,history=H,receivers=Q,targets=T,
        observed_targets=407,events=len(origin),evidence=fs,supports=ix,panels_read=False,checks=8*407,
        seconds=round(time.monotonic()-since,2))))
if __name__=='__main__':generate(sys.argv[1])
