"""Remove historical frameworks matching any submitted development framework.

This sensitivity uses only molecular structures. Every historical molecule
is represented by its uncharged largest fragment after standardisation,
its exact Bemis–Murcko framework and a carbon, single-bond scaffold topology
after erasing heteroatoms, bond order, aromaticity and stereochemistry.
"""
from local_environments22 import *
from identify22 import W as OFFSET
from concurrent.futures import ProcessPoolExecutor
FAMILY=LOCATION/'families'
def digest(s):return np.void(hashlib.sha256(s.encode('ascii')).digest())
def compute(task):
    from rdkit import Chem,rdBase
    from rdkit.Chem.MolStandardize.rdMolStandardize import FragmentParent,Uncharger
    from rdkit.Chem.Scaffolds.MurckoScaffold import GetScaffoldForMol,MakeScaffoldGeneric
    i,texts=task
    neutral=Uncharger()
    keys=np.zeros((len(texts),3),'V32');ok=np.zeros(len(texts),bool)
    with rdBase.BlockLogs():
        for j,raw in enumerate(texts):
            try:
                m=Chem.MolFromSmiles(raw.decode())
                assert m is not None
                v=FragmentParent(m,skipStandardize=True)if b'.'in raw else m
                v=neutral.uncharge(v)
                if Chem.SanitizeMol(v,catchErrors=True):continue
                scaffold=GetScaffoldForMol(v)
                if not scaffold.GetNumAtoms():continue
                def signature(m):return digest(Chem.MolToSmiles(m,isomericSmiles=False))
                keys[j,0]=signature(scaffold)
                generic=MakeScaffoldGeneric(scaffold)
                keys[j,1]=signature(generic)
                keys[j,2]=signature(GetScaffoldForMol(generic))
                ok[j]=True
            except (ValueError,RuntimeError,AssertionError):continue
    return i,keys,ok
def run(threads):
    import rdkit
    m=file(check(DATA/'panel.json',ORIGIN))
    a=read(check(DATA/'panel.npz',m['slots']),'address')['address']
    c=DATA/'comparison'
    n=file(c/'panels.json')
    b=read(check(c/'panels.npz',n['columns']),'address')['address']
    assert sig(b)==n['ids'];eq(a,b[:len(a)])
    # Add both clocks, including the vetoed receptor trial solely for
    # rejecting matching training structures. No response fields are read.
    addresses=np.unique(np.r_[b[b<OFFSET],OFFSET+np.arange(FULL)])
    bank=molecules();raw=[bank[v]for v in addresses];del bank
    chunks=list(enumerate([raw[i:i+STEP]for i in range(0,len(raw),STEP)]))
    result=[];checks=[]
    with ProcessPoolExecutor(max_workers=threads)as pool:
        for j,v,valid in pool.map(compute,chunks):
            assert j==len(result)
            result.append(v);checks.append(valid)
            if j%16==0:log('groups',j,len(chunks))
    keys=np.vstack(result);ok=np.concatenate(checks)
    query=addresses>=OFFSET;hits=[]
    for j in range(keys.shape[1]):
        t=query&ok
        overlap=np.isin(keys[:,j],keys[t,j])
        assert overlap[t].all()
        hits.append(overlap)
    membership=np.column_stack(hits)
    # Verify that the exact parent keys reproduce the earlier inventory.
    src=file(OUT/'identity/cohorts.json')
    ref=read(check(OUT/'identity/cohorts.npz',src['output']),'murcko')['murcko'][addresses]
    eq(ref[ok],keys[ok,0])
    output=FAMILY/'index.npz'
    npz(output,address=addresses,scaffold=keys,valid=ok,excluded=membership)
    report(output.with_suffix('.json'),dict(source=sha(Path(__file__)),archive=ORIGIN,supplement=sha(c/'panels.json'),
        reference=src['output'],rdkit=rdkit.__version__,output=sha(output),ligands=len(addresses),
        valid=int(ok.sum()),held=int(query.sum()),shared=np.sum(membership[~query],axis=0).tolist()))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,default=4)
    run(p.parse_args().threads)
