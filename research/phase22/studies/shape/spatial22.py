"""Chemical geometry on fixed, permitted prediction axes.

The job sees molecular strings and fingerprints. Prediction outcomes and study
labels are unnecessary. The descriptor is a shape hypothesis, not a bound pose.
The two distance banks differ only by the definition of distance.
"""
from concurrent.futures import ProcessPoolExecutor
import hashlib,os,sys,time,json,multiprocessing as mp
from pathlib import Path
from functools import lru_cache
import numpy as np
from threadpoolctl import threadpool_limits
import rdkit
from rdkit import Chem,rdBase
from rdkit.Chem import rdFingerprintGenerator as fp,rdMolDescriptors as desc,rdDistGeom as geo
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'native'))
from io22 import HOME,THREADS,log,load,save,signed,note,sha,provenance

GATE='198a08bc979bab9ac57e5f45e0810d171e8b30da60dc5767c93ac2a3ed9bab4c'
PACK='43c583fc86b7d68de74a3c023297d17ef860ef0636a8f7ec21dd4bcdec902a2c'
WIDE='cab585ee49067bb234f1c82e3d1673f3d128de82159b1afb6bca2670b37d7ff1'
EXTEND='45d00364a6152a26bf07782520be1ea819878bf01432ee19ce1bcbfd375ee1a5'
PERMITTED='dc51a40172bbaa1c384a58765395f9c6d407a9c24aa33b3293e19c81280d7107'
H1='e730212662b879168782fd214a986139660125e5119e78836754d28052da3e19'
KINASE='1a2c0be8702012f2aaf8f20b4e8b051a8bb1fb1a29025896c8eef526dba8fc18'
PREV=Path(os.environ['XIX'])
EIGHT=Path(os.environ['XVIII'])
ROOT=HOME/'results/geometry'
SCR=Path(os.environ['SCR'])/'geometry'
N=658360
Q=1329
O=21856
R=63869
K=947
TOTAL=N+Q+O+R+K
BLOCK=2048
FPS=fp.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
COLS=28*12
BASE=None

def strings(buf,i):
    p=buf.tobytes()
    assert i[0]==0 and i[-1]==len(p) and (np.diff(i)>0).all()
    return [p[a:b] for a,b in zip(i,i[1:])]

def gather():
    # No molecular structure from an additional panel may be scored in this study.
    cfg=signed(HOME/'receipts'/('geoContextA-'+GATE[:16]+'.json'),GATE)
    assert cfg['inputs/geo/approved.npz']['sha256']==PERMITTED
    own=load(HOME/'inputs/geo/approved.npz',PERMITTED,['original'])['original'].tolist()
    assert len(own)==O
    src=PREV/'inputs/choicePath'
    h=signed(src/'extra.json',EXTEND)
    more=load(src/'extra.npz',h['sha'],['q','extra','words','ptr'])
    other=strings(more['words'],more['ptr'])
    assert len(other)==177316+Q
    ref=load(EIGHT/'inputs/fixed/series_wide.npz',WIDE,['smiles_bytes','smiles_offset','broad_index'])
    idx=ref['broad_index']
    items=strings(ref['smiles_bytes'],ref['smiles_offset'])
    assert len(items)==len(idx)==481044
    np.testing.assert_array_equal(np.sort(np.r_[idx,more['extra']]),np.arange(N))
    seq=[None]*N
    for i,j in zip(idx,items):seq[i]=j
    for i,j in zip(more['extra'],other[:177316]):seq[i]=j
    a=load(PREV/'inputs/choiceLandmark/history.npz',H1,['query','packed'])
    np.testing.assert_array_equal(more['q'],a['query'])
    f=Path(os.environ['WORK'])/'phase17/input/measured.npy'
    assert sha(f)==PACK
    bits=np.load(f,allow_pickle=False,mmap_mode='r')
    assert bits.shape==(N,5,256)and bits.dtype==np.uint8
    check=np.concatenate([bits[:,0],a['packed'][:,0]])
    extra=PREV/'inputs/kinase/ligands.npz'
    assert sha(extra)==KINASE
    with np.load(extra,allow_pickle=False)as book:
        lines=book['text'][:R+K]
    kin=[k.encode('utf8')for k in lines]
    assert len(kin)==R+K
    seq=seq+other[177316:]+own+kin
    assert len(seq)==TOTAL and all(seq)
    return seq,check

@lru_cache(150)
def atom_pairs(n):
    return np.triu_indices(n,1)
@lru_cache(1)
def axis():
    a,b=atom_pairs(8)
    z=np.empty((7,7),np.int32)
    for i,(j,k)in enumerate(zip(a,b)):z[j,k-1]=z[k-1,j]=i
    return z

def distribution(d,idx):
    ij,c=idx
    if not len(c):return np.zeros(COLS,'f')
    r=np.clip(d[ij]/1.35,0,10.995)
    start=r.astype('i4')
    p=r-start
    x=c*12+start
    h=np.bincount(x,weights=1.-p,minlength=COLS)+np.bincount(x+1,weights=p,minlength=COLS)
    return np.sqrt(h).astype('f')

def centers(m):
    code=np.asarray(desc.GetFeatureInvariants(m),'i4')
    # All heavy atoms plus six RDKit chemical feature classes.
    sel=np.where(np.column_stack([np.ones(len(code),bool),(code[:,None]&(1<<np.arange(6)))!=0]))
    atom,typ=sel
    a,b=atom_pairs(len(atom))
    take=atom[a]!=atom[b]
    a=a[take];b=b[take]
    return (atom[a],atom[b]),axis()[typ[a],typ[b]]

def describe(i,style):
    seq,primary=BASE
    text=seq[i]
    result=np.zeros((4*COLS+120) if style in ('dual','paired') else 2*COLS+60,'f')
    raw=Chem.MolFromSmiles(text.decode('utf8'))
    if raw is None:
        if i<N+Q:raise ValueError('primary parse '+str(i))
        return result,1,0
    if i<N+Q:
        bits=np.packbits(FPS.GetFingerprintAsNumPy(raw),bitorder='little')
        if not np.array_equal(bits,primary[i]):raise ValueError('primary index '+str(i))
    pieces=Chem.GetMolFrags(raw,asMols=True)
    m=max(pieces,key=lambda a:a.GetNumHeavyAtoms())
    m=Chem.RemoveHs(m)
    n=m.GetNumAtoms()
    if n<4 or n>110:return result,2,n
    ids=centers(m)
    graph=Chem.GetDistanceMatrix(m)
    result[:COLS]=distribution(graph*1.1,ids)
    p=geo.ETKDGv3()
    p.randomSeed=1+int.from_bytes(hashlib.sha256(text).digest()[:4],'little')%2147483646
    p.maxIterations=18 if style in ('dual','paired') else 6
    p.numThreads=1
    p.enforceChirality=True
    if hasattr(p,'timeout'):p.timeout=4
    if style in ('dual','paired'):
        # Two independent stochastic shape hypotheses. All comparisons retain
        # a count of the usable draws and never treat a failed shape as evidence.
        init=p.randomSeed
        try:mh=Chem.AddHs(m)
        except (RuntimeError,ValueError,OverflowError):return result,6,n
        valid=0
        for turn in range(2):
            try:
                p.randomSeed=1+(init+476902323*turn)%2147483646
                p.useRandomCoords=False
                cid=geo.EmbedMolecule(mh,p)
                if cid<0:
                    p.useRandomCoords=True
                    cid=geo.EmbedMolecule(mh,p)
                if cid<0:continue
                block=Chem.RemoveHs(mh)
                if block.GetNumAtoms()!=n:continue
                pos=block.GetConformer().GetPositions()
                r=np.sqrt(np.square(pos[:,None,:]-pos[None,:,:]).sum(2))
                moment=np.asarray(desc.GetUSRCAT(block),'f')
                if not(np.isfinite(r).all()and np.isfinite(moment).all()):continue
                lower=COLS+(COLS+60)*valid
                result[lower:lower+COLS]=distribution(r,ids)
                result[lower+COLS:lower+COLS+60]=moment
                if not valid:
                    rng=np.random.default_rng(init)
                    j=rng.permutation(n)
                    result[-COLS:]=distribution(r[j][:,j],ids)
                valid+=1
            except (RuntimeError,ValueError,OverflowError):continue
        return result,[3,7,0][valid],n
    if style=='hydrogen':m=Chem.AddHs(m)
    elif style!='heavy':raise ValueError(style)
    try:
        cid=geo.EmbedMolecule(m,p)
        if cid<0:return result,3,n
        if style=='hydrogen':m=Chem.RemoveHs(m)
        if m.GetNumAtoms()!=n:return result,4,n
        pos=m.GetConformer().GetPositions()
        r=np.sqrt(np.square(pos[:,None,:]-pos[None,:,:]).sum(2))
        moment=np.asarray(desc.GetUSRCAT(m),'f')
        if not(np.isfinite(r).all()and np.isfinite(moment).all()):return result,5,n
        result[COLS:COLS*2]=distribution(r,ids)
        result[-60:]=moment
        return result,0,n
    except (RuntimeError,ValueError,OverflowError):
        return result,6,n

def block(job):
    idx,style=job
    with rdBase.BlockLogs():rows=[describe(int(i),style)for i in idx]
    return tuple(np.asarray(x)for x in zip(*rows))

def many(pool,ids,style,step=16):
    jobs=[(ids[k:k+step],style)for k in range(0,len(ids),step)]
    batches=list(pool.map(block,jobs))
    x,code,n=[np.concatenate(b)for b in zip(*batches)]
    assert x.shape==(len(ids),1464 if style in ('dual','paired')else 732)and np.isfinite(x).all()
    return x,code,n

def pilot(pool,dest):
    rng=np.random.default_rng(509561)
    ix=np.r_[rng.choice(N,1280,replace=False),N+rng.choice(Q,128,replace=False),
             N+Q+rng.choice(O,256,replace=False),N+Q+O+rng.choice(R,256,replace=False),
             N+Q+O+R+rng.choice(K,128,replace=False)]
    assert len(ix)==BLOCK
    proof={}
    for style in ['heavy','hydrogen']:
        start=time.monotonic()
        x,code,n=many(pool,ix,style,6)
        elapsed=time.monotonic()-start
        v=code==0
        sig=save(dest/(style+'.npz'),ids=ix,feat=x,code=code,atoms=n)
        # Exact replay on fixed queries in separate process batches.
        dx,c,_=many(pool,ix[:48],style,2)
        np.testing.assert_array_equal(dx,x[:48]);np.testing.assert_array_equal(c,code[:48])
        proof[style]=dict(seconds=round(elapsed,3),valid=int(v.sum()),coverage=np.bincount(code,minlength=7).tolist(),
                           feature= sig,heavy_median=int(np.median(n)),queries=len(ix),probes=48)
        log(style,proof[style])
    log('PILOT',note(dest/'pilot.json',dict(**provenance(__file__),proof=proof,rdkit=rdkit.__version__,
             population=TOTAL,input=GATE,threads=THREADS)))

def campaign(pool,dest,style,bucket,groups,blocksize):
    steps=range(bucket,(TOTAL+blocksize-1)//blocksize,groups)
    config=dict(style=style,groups=groups,blocksize=blocksize,code=sha(Path(__file__)),rdkit=rdkit.__version__,
                original=PERMITTED,older=EXTEND,history=H1,measured=PACK,kinase=KINASE,wide=WIDE)
    logs={}
    for k in steps:
        card=dest/f'part{k}.json';path=dest/f'part{k}.npz'
        if card.is_file():
            a=json.loads(card.read_bytes())
            assert a['cfg']==config and a['digest']==sha(path)and a['block']==k
            logs[k]=sha(card);continue
        start=time.monotonic()
        ids=np.arange(k*blocksize,min(TOTAL,(k+1)*blocksize),dtype='i4')
        x,reason,atoms=many(pool,ids,style,8)
        if k==bucket:
            check,rc,_=many(pool,ids[:40],style,2)
            np.testing.assert_array_equal(check,x[:40]);np.testing.assert_array_equal(rc,reason[:40])
        payload=save(path,ids=ids,values=x.astype('f2'),reason=reason.astype('u1'),atoms=atoms)
        stats=np.bincount(reason,minlength=8).tolist()
        result=dict(block=k,digest=payload,rows=len(ids),coverage=stats,cfg=config,job=os.environ['PBS_JOBID'],
                    seconds=round(time.monotonic()-start,2),release=os.environ['REL'])
        logs[k]=note(card,result)
        log('BATCH',k,stats,result['seconds'],logs[k][:12])
    log('COMPLETE',note(dest/f'shard{bucket}.json',dict(cfg=config,shard=bucket,parts=logs)))

def main(label,style='pilot',groups='1',size='4096'):
    global BASE
    since=time.monotonic()
    assert os.environ['PBS_JOBID']
    BASE=gather()
    log('LOADED',len(BASE[0]),style,THREADS,rdkit.__version__,round(time.monotonic()-since,2))
    dest=ROOT/label;dest.mkdir(exist_ok=True,parents=True)
    with threadpool_limits(1),ProcessPoolExecutor(THREADS,mp_context=mp.get_context('fork'))as pool:
        if style=='pilot':pilot(pool,dest)
        else:campaign(pool,dest,style,int(os.environ['SLOT'])-1,int(groups),int(size))
if __name__=='__main__':main(*sys.argv[1:])
