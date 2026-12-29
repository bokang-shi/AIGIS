"""Build the 4096-bit ECFP4 axis and fold-check every legacy ligand."""
import os,sys,json,time,hashlib,multiprocessing as mp
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from rdkit import Chem,rdBase
from rdkit.Chem import rdFingerprintGenerator as fp
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'shape'))
import spatial22 as g
from io22 import sha,load,log,note,save,HOME,THREADS

N=g.N
Q=g.Q
RAW=None
FOUR=fp.GetMorganGenerator(radius=2,fpSize=4096,includeChirality=False)
def worker(start):
    seq,legacy=RAW
    end=min(start+1024,N+Q)
    packed=np.empty((end-start,512),'u1')
    with rdBase.BlockLogs():
        for ix in range(start,end):
            mol=Chem.MolFromSmiles(seq[ix].decode('utf8'))
            assert mol is not None and mol.GetNumAtoms()>0
            packed[ix-start]=np.packbits(FOUR.GetFingerprintAsNumPy(mol),bitorder='little')
    fold=packed[:,:256]|packed[:,256:]
    assert np.array_equal(fold,legacy[start:end])
    assert packed.any(1).all()
    return start,packed
def prepare(label):
    global RAW
    t=time.monotonic()
    seq,legacy=g.gather()
    RAW=seq[:N+Q],legacy
    assert legacy.shape==(N+Q,256)
    del seq
    loc=HOME/'results/choice'/label
    stamp=loc/'approved.json'
    assert not stamp.exists()
    out=np.empty((N+Q,512),'u1')
    with ProcessPoolExecutor(max_workers=THREADS,mp_context=mp.get_context('fork'))as pool:
        for start,b in pool.map(worker,range(0,N+Q,1024)):
            if start%65536==0:log('CHECK',start,round(time.monotonic()-t,2))
            out[start:start+len(b)]=b
    assert ((out[:,:256]|out[:,256:])==legacy).all()
    h=load(g.PREV/'inputs/choiceLandmark/history.npz',g.H1,['count','lane','sign','deci','query'])
    count=h['count']
    assert count.shape==(N,) and count.min()>=1
    target=h['lane'].astype('i8')%2637;endpoint=h['lane']//2637
    assert np.bincount(endpoint).tolist()==[183877,580074,689189]
    sign=h['sign']
    assert np.all(sign[endpoint==2]==1)
    src=np.repeat(np.arange(N),count)
    assert len(src)==len(target)==1453140 and np.isin(sign,[-1,1]).all()
    all_pairs=src*2637+target
    positive=np.unique(all_pairs[sign==1])
    negative=np.unique(all_pairs[sign==-1])
    # A positive at any eligible endpoint defines a positive in the
    # untyped classification comparator, never both labels on one pair.
    overlap=np.intersect1d(positive,negative)
    weak=np.setdiff1d(negative,positive)
    kept=np.unique(positive//2637)
    assert np.unique(h['query']).size==Q
    assert len(positive)+len(weak)==np.unique(all_pairs).size
    sig=save(loc/'bank.npz',x=out,positive=positive,weak=weak,eligible=kept,**h)
    record=dict(code=sha(__file__),ligands=sha(Path(g.__file__)),history=g.H1,bank=sig,rdkit=rdBase.rdkitVersion,
        historical=N,queries=Q,axis=2637,fold=N+Q,positives=len(positive),weak_only=len(weak),
        opposite_endpoints=len(overlap),nonempty=len(kept),targets=int(np.unique(positive%2637).size),
        milliseconds=round(1000*(time.monotonic()-t)),screen_outcomes=False)
    log('APPROVED',record,note(stamp,record))
if __name__=='__main__':prepare(sys.argv[1])
