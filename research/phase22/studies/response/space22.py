"""Label-free D molecules for shape- and stereochemistry-conditioned response.

Identities come from the signed historical list. Reuse geometry only for an
identical molecular string. Compute missing descriptors with the same solver.
Additional chiral pharmacophore bits and scalar descriptors are defined here.
"""
import os,sys,time,hashlib,json,gzip,multiprocessing as mp
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
import numpy as np
from rdkit import Chem,rdBase
from rdkit.Chem import rdFingerprintGenerator as fp,rdMolDescriptors as ds,Crippen
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'shape'))
import spatial22 as base
from channels22 import matrix
from io22 import sha,signed,save,load,note,log,HOME,THREADS

N=323810
Q=573
M=N+Q
DESCRIPTOR='787ee8c3c19cae92ed46bdf9f6daa2de8f82de16600368aa31ca17589e7dc6fb'
RECEIPT='7e367ed10e9752ff08a648c762ade2b92785f9694f7c0602481021bc0c1d4f53'
ROSTER='fcd645ef726f9742c2695ca594d573d252c96ce3e8e9bd1be228c54dd074cc14'
INPUT=Path(os.environ['XX'])/'inputs/response/graph_input'
ROOT=HOME/'results/response'
WORK=Path(os.environ['SCR'])/'response'
CHUNK=4096
FP=[fp.GetMorganGenerator(radius=2,includeChirality=True,fpSize=2048),
    fp.GetMorganGenerator(radius=3,includeChirality=True,fpSize=2048,
                          atomInvariantsGenerator=fp.GetMorganFeatureAtomInvGen()),
    fp.GetAtomPairGenerator(includeChirality=True,fpSize=2048)]
COLUMNS=['atoms','mass','charge','logp','mr','tpsa','rings','aromatic','fraction_sp3',
         'rotatable','donor','acceptor','stereo','hetero','amides','bridge','spiro','aliphatic']
def features(s):
    m=Chem.MolFromSmiles(s.decode('ascii'))
    if m is None:return np.zeros(768,'u1'),np.zeros(len(COLUMNS),'f'),False
    mol=Chem.RemoveHs(max(Chem.GetMolFrags(m,asMols=True),key=lambda v:v.GetNumHeavyAtoms()))
    Chem.AssignStereochemistry(mol,cleanIt=True,force=True,flagPossibleStereoCenters=True)
    vec=np.concatenate([np.packbits(g.GetFingerprintAsNumPy(mol),bitorder='little')for g in FP])
    x=[mol.GetNumHeavyAtoms(),ds.CalcExactMolWt(mol),Chem.GetFormalCharge(mol),
       Crippen.MolLogP(mol),Crippen.MolMR(mol),ds.CalcTPSA(mol),ds.CalcNumRings(mol),
       ds.CalcNumAromaticRings(mol),ds.CalcFractionCSP3(mol),ds.CalcNumRotatableBonds(mol),
       ds.CalcNumHBD(mol),ds.CalcNumHBA(mol),sum(a.HasProp('_ChiralityPossible') for a in mol.GetAtoms()),
       ds.CalcNumHeteroatoms(mol),ds.CalcNumAmideBonds(mol),ds.CalcNumBridgeheadAtoms(mol),
       ds.CalcNumSpiroAtoms(mol),ds.CalcNumAliphaticRings(mol)]
    assert len(x)==len(COLUMNS) and np.isfinite(x).all()
    return vec,np.asarray(x,'f'),True
def worker(ids):
    parts=[]
    with rdBase.BlockLogs():
        for i in ids:
            k=indices[i]
            x,c,ok=features(smiles[i])
            if k>=0:
                a=positions[k]
                reason=int(reasons[k])
            else:
                h,reason,n=base.describe(int(i)+base.TOTAL,'dual')
                a=h.astype('f2')
            parts.append((a,reason,x,c,ok))
    return tuple(np.asarray(k)for k in zip(*parts))
def plan(tag,howmany):
    assert sha(base.__file__)==DESCRIPTOR
    root=ROOT/tag;d=WORK/tag
    root.mkdir(exist_ok=True,parents=True);d.mkdir(exist_ok=True,parents=True)
    r=signed(INPUT/'index.json',ROSTER)
    assert r['n']==N and r['m']==Q and sha(INPUT/'roster.smi.gz')==r['file']
    cfg=dict(roster=ROSTER,prior=RECEIPT,source=sha(__file__),fields=COLUMNS,
       chunks=CHUNK,shards=howmany,train=N,application=Q,rdkit=rdBase.rdkitVersion,geometry=DESCRIPTOR)
    return root,d,cfg
def build(tag,part,howmany):
    global positions,reasons,indices,smiles
    start=time.monotonic()
    root,folder,spec=plan(tag,howmany)
    assert 0<=part<howmany
    with gzip.open(INPUT/'roster.smi.gz','rb')as f:smiles=[s.rstrip(b'\r\n')for s in f]
    assert len(smiles)==M and all(smiles)
    positions,reasons,seal=matrix('geoA')
    assert seal==RECEIPT and positions.dtype==np.float16
    seq,_=base.gather()
    ids={s:j for j,s in enumerate(seq)}
    indices=np.array([ids.get(s,-1)for s in smiles],'i4')
    assert all(seq[j]==s for s,j in zip(smiles,indices)if j>=0)
    base.BASE=(seq+smiles,None)
    log('REUSE',int((indices>=0).sum()),M,'receivers',int((indices[N:]>=0).sum()))
    del ids
    ledger={}
    with threadpool_limits(1),ProcessPoolExecutor(max_workers=THREADS,mp_context=mp.get_context('fork'))as pool:
        for m in range(part,(M+CHUNK-1)//CHUNK,howmany):
            a=m*CHUNK;b0=min(a+CHUNK,M)
            p=folder/f'data{m}.npz';header=root/f'data{m}.json'
            if p.is_file()and header.is_file():
                card=json.loads(header.read_bytes())
                assert card['cfg']==spec and card['block']==m and sha(p)==card['sha']
                ledger[m]=sha(header);continue
            records=pool.map(worker,[list(range(k,min(b0,k+12)))for k in range(a,b0,12)])
            f,r,x,c,ok=[np.concatenate(q)for q in zip(*records)]
            assert f.shape==(b0-a,1464)and x.shape==(b0-a,768)and c.shape==(b0-a,len(COLUMNS))
            assert np.isfinite(f).all()and np.isfinite(c).all()and (r>=0).all()and (r<=7).all()
            digest=save(p,shape=f,reason=r.astype('u1'),fp=x,scalar=c,valid=ok,link=indices[a:b0])
            ledger[m]=note(header,dict(cfg=spec,block=m,start=a,end=b0,sha=digest))
            log('BLOCK',m,int((r==0).sum()),int(ok.sum()),round(time.monotonic()-start,2))
    log('SHARD',part,note(root/f'part{part}.json',dict(cfg=spec,files=ledger)))
def finish(tag,howmany):
    root,d,spec=plan(tag,howmany)
    entries={}
    for part in range(howmany):
        record=json.loads((root/f'part{part}.json').read_bytes())
        assert record['cfg']==spec
        for i,h in record['files'].items():
            assert int(i)%howmany==part
            entries[int(i)]=h
    assert set(entries)==set(range((M+CHUNK-1)//CHUNK))
    arrays={}
    for m,h in sorted(entries.items()):
        doc=signed(root/f'data{m}.json',h)
        assert doc['cfg']==spec and doc['block']==m
        block=load(d/f'data{m}.npz',doc['sha'])
        for k,v in block.items():arrays.setdefault(k,[]).append(v)
    saved={}
    for k,arr in arrays.items():
        v=np.concatenate(arr)
        assert len(v)==M
        p=d/(k+'.npy')
        tmp=p.with_suffix('.writing')
        with tmp.open('wb')as f:np.save(f,v,allow_pickle=False)
        tmp.replace(p)
        saved[k]=sha(p)
    v=np.concatenate(arrays['reason'])
    ok=np.concatenate(arrays['valid'])
    used=np.concatenate(arrays['link'])
    counts={}
    for name,t in [('train',slice(None,N)),('receivers',slice(N,None))]:
        counts[name]=dict(total=len(v[t]),complete=int((v[t]==0).sum()),single=int((v[t]==7).sum()),
          reuse=int((used[t]>=0).sum()),chemistry=int(ok[t].sum()))
        assert counts[name]['chemistry']>=.995*len(v[t])
    log('VERIFIED',counts,note(root/'verified.json',dict(cfg=spec,coverage=counts,arrays=saved,entries=entries)))
if __name__=='__main__':
    name,part,n=sys.argv[1:]
    if part=='collect':finish(name,int(n))
    else:build(name,int(part),int(n))
