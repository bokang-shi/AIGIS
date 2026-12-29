"""Historical ligand bases for two sealed transfer studies."""
import hashlib,os,sys,time,multiprocessing as mp
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.sparse import csr_matrix,vstack,save_npz,load_npz
from rdkit import rdBase,Chem
from rdkit.Chem import rdFingerprintGenerator as gen
from threadpoolctl import threadpool_limits
import similar22 as sim
from similar22 import ROOT,SCR,THREADS,sha,signed,note,log,load,pt
PLAN=Path(__file__).with_name('DISCRIMINANT.md')
NAMES=('chiral','achiral','triangle','triangle_null')
FP=None
def angles(ids):
    edges=[];value=[];ip=[0]
    for i in ids:
        seq,check=pt.BASE
        m=Chem.MolFromSmiles(seq[i].decode('utf8'))
        if m is None:
            assert i>=pt.KIN
        else:
            if i<pt.N+pt.Q:
                assert np.array_equal(np.packbits(pt.g.FPS.GetFingerprintAsNumPy(m),bitorder='little'),check[i])
            m=Chem.RemoveHs(max(Chem.GetMolFrags(m,asMols=True),key=lambda a:a.GetNumHeavyAtoms()))
            for index,model in enumerate(FP):
                data=model.GetCountFingerprint(m).GetNonzeroElements()
                edges.extend(np.fromiter(data,dtype='i4')+32768*index)
                value.extend(data.values())
        ip.append(len(edges))
    m=csr_matrix((np.sqrt(np.asarray(value,'f')),np.asarray(edges,'i4'),np.asarray(ip,'i4')),shape=(len(ids),65536))
    m.sort_indices()
    assert m.has_canonical_format
    return m
def two(ids,stereo):
    global FP
    FP=(gen.GetMorganGenerator(radius=3,fpSize=32768,includeChirality=stereo),
        gen.GetAtomPairGenerator(maxDistance=12,fpSize=32768,includeChirality=stereo))
    pt.BASE=pt.g.gather()
    blocks=[ids[i:i+512]for i in range(0,len(ids),512)]
    with mp.get_context('fork').Pool(min(THREADS,24))as pool:
        parts=list(pool.imap(angles,blocks,chunksize=2))
    pt.BASE=None
    return vstack(parts,format='csr')
def three(ids,origin,shift):
    worker=sim.compile_core()
    sim.exam(worker)
    batch,base,proof=sim.schedule(origin)
    np.testing.assert_array_equal(ids,base)
    def construct(i):
        z=load(*batch[i])
        np.testing.assert_array_equal(z['ids'],ids[i*3072:(i+1)*3072])
        return sim.assemble(worker,z,2,2,bool(shift))
    with ThreadPoolExecutor(max_workers=min(8,THREADS))as workers:
        parts=list(workers.map(construct,range(len(batch))))
    return vstack(parts,format='csr'),proof
def main(unit,origin,slot):
    start=time.monotonic()
    ids=pt.inputs()
    tag=NAMES[slot]
    root=ROOT/unit;dst=SCR/unit
    for p in [root,dst]:p.mkdir(parents=True,exist_ok=True)
    target=dst/(tag+'.npz')
    seal=root/(tag+'.json')
    cfg=dict(source=sha(__file__),plan=sha(PLAN),bank=hashlib.sha256(np.asarray(ids,'i8').tobytes()).hexdigest(),
             slot=tag,sample=len(ids),labels=False,spatial=sha(pt.g.__file__),rdkit=rdBase.rdkitVersion,
             points=sha(pt.__file__),geometry=sha(sim.__file__),generator=sha(sim.SOURCE))
    if seal.exists():
        v=signed(seal,sha(seal));assert v['cfg']==cfg and sha(target)==v['output'];return
    if slot<2:mat,proof=two(ids,slot==0),{}
    else:mat,proof=three(ids,origin,slot==3)
    assert len(ids)==mat.shape[0] and mat.has_canonical_format
    assert mat.nnz and np.isfinite(mat.data).all() and mat.data.min()>=0
    log('BASIS',tag,mat.shape,mat.nnz,time.monotonic()-start)
    tmp=target.with_suffix('.temp.npz')
    save_npz(tmp,mat,compressed=False);tmp.replace(target)
    pin=note(seal,dict(cfg=cfg,proof=proof,output=sha(target),bytes=target.stat().st_size,
        job=os.environ['PBS_JOBID'],release=os.environ['REL'],seconds=time.monotonic()-start))
    log('SEALED',tag,pin)
if __name__=='__main__':
    with threadpool_limits(1):
        main(sys.argv[1],sys.argv[2],int(sys.argv[3])-1)
