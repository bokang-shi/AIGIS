"""Freeze label-free substructure vocabularies on the two development axes.

Read only the authorised row prefix and features of its unique ids. The
vocabularies only index tokens. All counts, rarity weights, label summaries
and learned parameters must be estimated again in each training partition.
"""
import numpy as np
from pathlib import Path
import hashlib,time,json,sys,os,collections
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from rdkit import Chem,rdBase
from rdkit.Chem import rdFingerprintGenerator as fp
from scipy.sparse import csr_matrix,save_npz,load_npz
ROOT=Path(os.environ['XXII'])/'results/crossed'
SOURCE=Path(os.environ['CZ'])/'inputs'
NCPU=int(os.environ['THREADS'])
LOGS={
 'bindingdb':(14928,7476,1231,'6140de30c8c0d34880be13cc5dc4dae1d90f4b4071ff817bd3c89681982db67e'),
 'biosnap':(9766,2541,1279,'6296af6bd1222a351eaea12b827cd7c4298dbdce014371c6ce573f8f9042b11b')}
BACKBONE=['environment','electronic','stereo_pair','path','torsion']
PROTEIN=['triplet','long_word','reduced','reduced_pattern']
def sha(p):
    with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def log(*v):print(time.strftime('%FT%TZ',time.gmtime()),*v,flush=True)
def setup():
    global GEN
    GEN=[fp.GetMorganGenerator(radius=4,includeChirality=True),
         fp.GetMorganGenerator(radius=3,includeChirality=True,atomInvariantsGenerator=fp.GetMorganFeatureAtomInvGen()),
         fp.GetAtomPairGenerator(includeChirality=True,maxDistance=20),
         fp.GetRDKitFPGenerator(minPath=2,maxPath=6,numBitsPerFeature=1),
         fp.GetTopologicalTorsionGenerator(includeChirality=True)]
def molecule(x):
    with rdBase.BlockLogs():
        mol=Chem.MolFromSmiles(x)
    if mol is None or not mol.GetNumAtoms():
        return [({},0)for _ in BACKBONE]
    return [(g.GetSparseCountFingerprint(mol).GetNonzeroElements(),mol.GetNumHeavyAtoms()) for g in GEN]

def protein(x):
    groups=['AVILM','FWY','ST','QN','RK','DE','CG','P','H']
    compress={aa:j for j,t in enumerate(groups)for aa in t}
    a=np.frombuffer(x.encode('ascii'),dtype='u1').astype('i8')
    reduced=np.array([compress.get(y,9)for y in x],dtype='i8')
    fields=[]
    for vector,step,base in [(a,[0,1,2],128),(a,[0,1,2,3],128),
                             (reduced,[0,1,2,3,4],10),(reduced,[0,2,3,5,8],10)]:
        length=len(x)-max(step)
        if length<1:
            fields.append(({},len(x)))
            continue
        z=np.zeros(length,dtype='i8')
        for j in step:z=z*base+vector[j:j+length]
        labels,count=np.unique(z,return_counts=True)
        fields.append((dict(zip(labels.tolist(),count.tolist())),len(x)))
    return fields

def freeze(rows,title,root,k):
    sizes=np.array([len(r[k][0])for r in rows],dtype='i4')
    assert np.mean(sizes>0)>.85
    flat=np.fromiter((v for r in rows for v in r[k][0]),dtype='i8',count=int(sizes.sum()))
    val=np.fromiter((v for r in rows for v in r[k][0].values()),dtype='f4',count=len(flat))
    assert val.min()>=1
    keys,index=np.unique(flat,return_inverse=True)
    a=csr_matrix((val,index.ravel(),np.r_[0,sizes.cumsum()]),shape=(len(rows),len(keys)))
    a.sort_indices()
    assert a.nnz==len(flat)and a.has_canonical_format
    f=root/(title+'.npz')
    tmp=root/(title+'.partial.npz')
    save_npz(tmp,a,compressed=True)
    v=load_npz(tmp)
    assert v.shape==a.shape and (v!=a).nnz==0
    tmp.replace(f)
    key=root/(title+'.npy')
    with key.open('wb')as h:np.save(h,keys)
    card=dict(form=list(a.shape),nonzero=a.nnz,missing=int(np.sum(sizes==0)),matrix=sha(f),keys=sha(key))
    log('SIGNED',title,card['form'],card['nonzero'],card['missing'])
    return card

def run(label,tag):
    t=time.monotonic()
    n,d,p,pin=LOGS[tag]
    file=SOURCE/(tag+'.npz')
    assert sha(file)==pin
    dest=ROOT/label/tag
    dest.mkdir(exist_ok=True,parents=True)
    output=dest/'signed.json'
    assert not output.exists()
    with np.load(file,allow_pickle=False)as z:
        assert len(z['drug'])==len(z['t'])==n
        a=np.unique(z['drug']);b=np.unique(z['t'])
        np.testing.assert_array_equal(a,np.arange(d))
        np.testing.assert_array_equal(b,np.arange(p))
    source=Path(os.environ['XIX'])/'inputs/chemistry'
    drugs=source/'unimol19';protein_source=source/'prott519'
    proof=drugs/'proof.json';record=protein_source/'receipt.json'
    assert sha(proof)=='64279382faa4993c6a7b89f853008511681c6800aea63be225220af0036671f4'
    assert sha(record)=='410ff482cd4c4dfdc23ce09e358e63348c669f47e8108408e0f7abf0618f1e73'
    molfile=drugs/(tag+'_source.npz')
    sequences=protein_source/'roster.npz'
    assert sha(molfile)==json.loads(proof.read_bytes())['cohorts'][tag]['sha']
    roster=json.loads(record.read_bytes())
    assert sha(sequences)==roster['roster']
    with np.load(molfile,allow_pickle=False)as mol,np.load(sequences,allow_pickle=False)as se:
        sm=mol['sm'].tolist();seq=se['text'][se[tag]].tolist()
    assert len(sm)==d and len(seq)==p
    assert hashlib.sha256(chr(10).join(seq).encode()).hexdigest()==roster['cohorts'][tag]['sha']
    assert all(isinstance(x,str)for x in sm+seq)
    tables={}
    with ProcessPoolExecutor(max_workers=NCPU,initializer=setup,mp_context=mp.get_context('fork'))as pool:
        for axis,fn,keys in [(sm,molecule,BACKBONE),(seq,protein,PROTEIN)]:
            rows=list(pool.map(fn,axis,chunksize=14))
            for k,key in enumerate(keys):tables[key]=freeze(rows,key,dest,k)
            del rows
    ids=dest/'axes.npz'
    with ids.open('wb')as f:np.savez(f,drug=a,protein=b)
    r=dict(source=pin,inputs=[sha(molfile),sha(sequences)],dataset=tag,n=n,d=d,p=p,tables=tables,axes=sha(ids),outcomes=False,
           rdkit=rdBase.rdkitVersion,seconds=round(time.monotonic()-t,2),code=sha(__file__))
    output.write_text(json.dumps(r,indent=1,sort_keys=True))
    log('DONE',tag,sha(output),r['seconds'])
if __name__=='__main__':
    for name in sys.argv[2:]:run(sys.argv[1],name)
