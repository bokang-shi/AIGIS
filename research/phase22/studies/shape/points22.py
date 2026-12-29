"""Two-seed pharmacophore centroids on the previously approved chemical axes."""
from pathlib import Path
import os,sys,time,hashlib,json,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from threadpoolctl import threadpool_limits
import spatial22 as g
from spatial22 import Chem,geo,desc,rdBase,N,Q,R,O,K,sha,save,signed,note,log,THREADS,SCR,ROOT
PLAN=Path(__file__).with_name('TRIANGLES.md')
SPATIAL='787ee8c3c19cae92ed46bdf9f6daa2de8f82de16600368aa31ca17589e7dc6fb'
HIST='e730212662b879168782fd214a986139660125e5119e78836754d28052da3e19'
AXIS='e65e86b085fcc709dc24f173d8996ebacffd987bed9db28c02ca5f5d9c13694f'
INDEX='5c2b5d1652837718098f09f5dd6c724e3a826e78608445d7a9be19f7e186395f'
KIN=N+Q+O
BASE=None
def inputs():
    assert sha(g.__file__)==SPATIAL and g.H1==HIST
    v=g.load(g.PREV/'inputs/choiceBCP/shape19.npz',AXIS,['q','t'])
    a=g.load(g.PREV/'inputs/choiceLandmark/history.npz',HIST,['count','lane','query'])
    assert len(v['t'])==396 and len(v['q'])==Q and (np.diff(v['t'])>0).all()
    np.testing.assert_array_equal(v['q'],np.sort(a['query']))
    sources=np.repeat(np.arange(N),a['count'])
    ix=np.unique(sources[np.isin(a['lane'].astype('i8')%2637,v['t'])])
    assert len(ix)>10000 and ix[-1]<N
    d=Path(os.environ['XX'])/'results/kinase/analogue_a'
    h=signed(d/'index.json',INDEX);ref=g.load(d/'index.npz',h['index'],['ref'])['ref']
    assert len(ref)==60130 and (np.diff(ref)>0).all()and ref[0]>=0 and ref[-1]<R
    assert sha(g.PREV/'inputs/kinase/ligands.npz')==g.KINASE
    with np.load(g.PREV/'inputs/kinase/ligands.npz')as book:
        assert not book['exclude'][ref].any()
    ids=np.r_[ix,N+np.arange(Q),KIN+ref,KIN+R+np.arange(K)].astype('i4')
    assert len(np.unique(ids))==len(ids)and ids[-1]==g.TOTAL-1 and (np.diff(ids)>0).all()
    return ids
def unit(x):
    denom=np.linalg.norm(x,axis=-1,keepdims=True)
    return np.where(denom>.07,x/np.maximum(denom,1.e-10),0.)
def marks(m):
    features=desc.GetFeatureInvariants(m)
    atom=[];kinds=[]
    for i,(a,code) in enumerate(zip(m.GetAtoms(),features)):
        for k in (0,1,3,4,5):
            if code&(1<<k):atom.append(i);kinds.append(k)
        if a.GetAtomicNum()==6 and not a.GetIsAromatic() and a.GetDegree()==1 and a.GetTotalNumHs()>=2:
            atom.append(i);kinds.append(6)
    ring=[tuple(r) for r in m.GetRingInfo().AtomRings() if len(r)in (5,6) and all(m.GetAtomWithIdx(j).GetIsAromatic()for j in r)]
    edge=np.array([(a.GetIdx(),b.GetIdx()) for a in m.GetAtoms() for b in a.GetNeighbors()],dtype='i4').reshape(-1,2)
    return np.asarray(atom,'i4'),edge,ring,np.asarray(kinds+[2]*len(ring),'u1')
def project(rec,pos):
    atom,edge,ring,k=rec
    a,b=edge.T
    direct=np.zeros_like(pos)
    np.add.at(direct,a,unit(pos[a]-pos[b]))
    x=np.concatenate((pos[atom],unit(direct[atom])),axis=1)
    if ring:
        more=[]
        for r in ring:
            z=pos[list(r)]
            center=z.mean(0)
            # Either sign of a least-squares normal gives the same oriented features.
            n=np.linalg.eigh((z-center).T@(z-center))[1][:,0]
            more.append(np.r_[center,n])
        x=np.vstack((x,more))
    assert x.shape==(len(k),6)
    return x
def describe(i):
    seq,fp=BASE;text=seq[i]
    m=Chem.MolFromSmiles(text.decode('utf8'))
    if m is None:
        assert i>=KIN
        return np.empty(0,'u1'),np.empty((0,2,6),'f'),0,1
    if i<N+Q:
        np.testing.assert_array_equal(np.packbits(g.FPS.GetFingerprintAsNumPy(m),bitorder='little'),fp[i])
    m=Chem.RemoveHs(max(Chem.GetMolFrags(m,asMols=True),key=lambda a:a.GetNumHeavyAtoms()))
    n=m.GetNumAtoms()
    if n<4 or n>110:return np.empty(0,'u1'),np.empty((0,2,6),'f'),0,2
    rec=marks(m);k=rec[-1]
    if len(k)<2:return np.empty(0,'u1'),np.empty((0,2,6),'f'),0,3
    params=geo.ETKDGv3()
    init=1+int.from_bytes(hashlib.sha256(text).digest()[:4],'little')%2147483646
    params.maxIterations=18
    params.numThreads=1;params.enforceChirality=True
    if hasattr(params,'timeout'):params.timeout=4
    try:h=Chem.AddHs(m)
    except (RuntimeError,ValueError,OverflowError):return np.empty(0,'u1'),np.empty((0,2,6),'f'),0,4
    x=np.zeros((len(k),2,6),'f')
    count=0
    for turn in range(2):
        try:
            params.randomSeed=1+(init+476902323*turn)%2147483646
            params.useRandomCoords=False
            cid=geo.EmbedMolecule(h,params)
            if cid<0:
                params.useRandomCoords=True
                cid=geo.EmbedMolecule(h,params)
            if cid<0:continue
            crop=Chem.RemoveHs(h)
            if crop.GetNumAtoms()!=n:continue
            y=project(rec,crop.GetConformer().GetPositions())
            if not np.isfinite(y).all():continue
            x[:,count]=y;count+=1
        except (RuntimeError,ValueError,OverflowError,np.linalg.LinAlgError):continue
    return k,x,count,0 if count else 5
def block(batch):
    with g.rdBase.BlockLogs():
        data=[describe(int(k))for k in batch]
    kinds,coords,counts,reasons=zip(*data)
    return (np.asarray([len(k)for k in kinds],'i4'),np.concatenate(kinds),np.concatenate(coords),
            np.asarray(counts,'u1'),np.asarray(reasons,'u1'))
def atoms(pool,indices):
    batches=list(pool.map(block,[indices[i:i+8]for i in range(0,len(indices),8)]))
    size,kinds,points,n,reason=[np.concatenate(v)for v in zip(*batches)]
    assert sum(size)==len(kinds)==len(points) and len(n)==len(indices)
    assert np.isfinite(points).all()and (n<=2).all()
    return dict(centres=kinds,space=points,rows=size,valid=n,reason=reason,ids=indices)
def config(groups,width,ids):
    return dict(source=sha(__file__),parent=SPATIAL,plan=sha(PLAN),axes=[HIST,AXIS,INDEX,g.KINASE],
            mapping=hashlib.sha256(ids.tobytes()).hexdigest(),entries=len(ids),shards=groups,width=width,
            historical=len(ids)-Q-60130-K,views=2,rdkit=g.rdkit.__version__,labels=False)
def run(label,slot,groups,width):
    global BASE
    since=time.monotonic()
    ids=inputs();assert len(ids)==306883+Q+60130+K
    cfg=config(groups,width,ids)
    root=ROOT/label;root.mkdir(exist_ok=True,parents=True)
    BASE=g.gather()
    log('INITIAL',slot,cfg,round(time.monotonic()-since,2))
    parts={}
    with threadpool_limits(1),ProcessPoolExecutor(THREADS,mp_context=mp.get_context('fork'))as pool:
        for b in range(slot-1,(len(ids)+width-1)//width,groups):
            a=root/f'points{b}.json';x=a.with_suffix('.npz')
            if a.is_file():
                card=signed(a,sha(a));assert card['config']==cfg and card['points']==sha(x)and card['index']==b
                parts[b]=sha(a);continue
            first=time.monotonic()
            keys=ids[b*width:(b+1)*width]
            values=atoms(pool,keys)
            if b==slot-1:
                again=atoms(pool,keys[:16])
                for name,v in again.items():np.testing.assert_array_equal(v,values[name][:len(v)])
            h=save(x,**values)
            info=dict(config=cfg,index=b,points=h,rows=len(keys),sites=len(values['centres']),
                   coverage=np.bincount(values['valid'],minlength=3).tolist(),
                   failures=np.bincount(values['reason'],minlength=6).tolist(),
                   job=os.environ['PBS_JOBID'],release=os.environ['REL'],seconds=round(time.monotonic()-first,3))
            parts[b]=note(a,info)
            log('BLOCK',b,info['coverage'],info['sites'],info['seconds'])
    log('COMPLETE',slot,note(root/f'group{slot}.json',dict(group=slot,config=cfg,parts=parts)))
if __name__=='__main__':run(sys.argv[1],*map(int,sys.argv[2:]))
