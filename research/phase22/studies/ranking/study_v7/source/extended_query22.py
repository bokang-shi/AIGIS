"""Independent all-clock query keys for a post-fit donor audit.

No assay labels are needed. Include all original submissions, including
those withheld by the transfer guards. Compare recomputed radius-two
fingerprints with the original query records before inspecting any donor.
"""
from extended_identity22 import *
import rdkit
from concurrent.futures import ProcessPoolExecutor
from rdkit import Chem,rdBase
from rdkit.Chem.MolStandardize.rdMolStandardize import Uncharger,FragmentParent
from rdkit.Chem import rdFingerprintGenerator
FOLDER=OUT/'retrospective/inspection'
def derive(rows):
    standard=Uncharger()
    fp=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
    out=[]
    with rdBase.BlockLogs():
        for text in rows:
            mol=Chem.MolFromSmiles(text)
            assert mol is not None
            regular=standard.uncharge(mol)
            legacy=FragmentParent(mol,skipStandardize=True)if '.'in Chem.MolToSmiles(mol)else mol
            parent=standard.uncharge(legacy)
            Chem.SanitizeMol(parent)
            alternate=standard.uncharge(FragmentParent(mol))
            Chem.SanitizeMol(alternate)
            keys=[Chem.MolToInchiKey(m)[:14].encode()for m in (mol,regular,parent,alternate)]
            assert all(len(s)==14 for s in keys)
            data=[np.packbits(fp.GetFingerprintAsNumPy(m),bitorder='little')for m in (mol,parent,alternate)]
            out.append((keys,data))
    return np.asarray([v[0]for v in out],dtype='S14'),np.asarray([v[1]for v in out],'u1')
def main():
    later=check(ROOT/'phase13_2026-12-18/competition/outputs/sets/23.tsv',identities.QUERIES)
    earlier=read(check(EARLY/'earlier/prior_earlier.npz',identities.EARLIER),'sm','fp')
    with later.open()as f:
        rows=list(csv.DictReader(f,delimiter='\t'))
    assert len(rows)==N and [int(d['q'])for d in rows]==list(range(N))
    text=[d['sm']for d in rows]+earlier['sm'].astype(str).tolist()
    assert len(text)==FULL
    part=425
    with ProcessPoolExecutor(max_workers=4)as pool:
        items=list(pool.map(derive,(text[i:i+part]for i in range(0,FULL,part))))
    keys,bits=[np.concatenate([item[j]for item in items])for j in (0,1)]
    prev=read(check(DIRECTORY/'profiles/identity.npz',identities.CONSENT),'fp')['fp']
    eq(prev[:,0],bits[:,0]);eq(earlier['fp'][:,0],bits[N:,0])
    card=file(OUT/'identity/cohorts.json')
    labs=read(check(OUT/'identity/cohorts.npz',card['output']),'parent_conn','morgan','parent_morgan')
    variants=dict(inchi=int(np.sum(keys[:,2]!=keys[:,3])),fingerprints=int(np.any(bits[:,1]!=bits[:,2],axis=1).sum()))
    eq(keys[:,2],labs['parent_conn'][-FULL:])
    for k,tag in enumerate(['morgan','parent_morgan']):
        eq(np.asarray([hashlib.sha256(v).digest()for v in bits[:,k]],'V32'),labs[tag][-FULL:])
    path=FOLDER/'audit_q.npz';npz(path,keys=keys,bits=bits)
    report(path.with_suffix('.json'),dict(program=sha(Path(__file__)),rdkit=rdkit.__version__,later=sha(later),
             earlier=identities.EARLIER,legacy=identities.CONSENT,registered=card['output'],
             variants=variants,rows=len(keys),keys=sig(keys),bits=sig(bits),file=sha(path)))
    log('all query identities verified',len(keys),sig(keys))
if __name__=='__main__':main()
