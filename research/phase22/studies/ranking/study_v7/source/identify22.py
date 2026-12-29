"""Build outcome-free cross-cohort identities from historical and submitted structures."""
from vault import *
from concurrent.futures import ProcessPoolExecutor
import argparse
W=481044
FOLDER=OUT/'identity'
WIDE='cab585ee49067bb234f1c82e3d1673f3d128de82159b1afb6bca2670b37d7ff1'
KEYS='abdc1b8cc8df3279c381382e66b405ed8314431e90128822511f342918078811'
QUERIES='425a2d4f542190708595fd8704dddd1c8777509b4421b44b2b8e775ebec9f3fe'
EARLIER='474a5fb1ad5b0ca79a43e068ec5a3aaeb94d4f709a4158d62caa3490e5e52c2c'
CONSENT='cb122727977864c73d78c0812e3a78efac2c945cd05c8ab5121da224b76a750c'
LOCAL='476e10cfd3421272be361a8930c88c53da627c8cff4f2f5abefec8e61f574110'
def molecules():
    packed=read(check(EARLY/'series/series_wide.npz',WIDE),'smiles_bytes','smiles_offset')
    raw=packed['smiles_bytes'].tobytes()
    ptr=packed['smiles_offset']
    assert len(ptr)==W+1 and ptr[-1]==len(raw)
    donor=[raw[a:b]for a,b in zip(ptr[:-1],ptr[1:])]
    late=check(ROOT/'phase13_2026-12-18/competition/outputs/sets/23.tsv',QUERIES)
    fresh=[]
    with late.open()as f:
        for item in csv.DictReader(f,delimiter='\t'):
            assert len(fresh)==int(item['q'])
            fresh.append(item['sm'].encode())
    original=read(check(EARLY/'earlier/prior_earlier.npz',EARLIER),'sm')['sm'].tolist()
    assert len(fresh)==N and len(original)==FULL-N
    return donor+fresh+original
def md(x):return hashlib.sha256(x).digest()
def panel(req):
    import rdkit
    from rdkit import Chem,rdBase
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.MolStandardize.rdMolStandardize import FragmentParent,Uncharger
    from rdkit.Chem.Scaffolds.MurckoScaffold import GetScaffoldForMol
    start,smiles,digest=req
    file=FOLDER/f'blocks/s{start:06d}.npz'
    neutral=Uncharger();gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
    raw=md(b'\n'.join(smiles))
    if file.exists():
        old=read(file,'stamp','source','library')
        assert old['stamp'].tobytes()==raw and old['source'].item()==digest and old['library'].item()==rdkit.__version__
        return start,sha(file)
    names=('exact','parent','parent_conn','murcko','morgan','parent_morgan','carbon')
    dest={k:np.zeros(len(smiles),dtype='S14'if k=='parent_conn'else 'V32')for k in names}
    def fp(m):return md(np.packbits(gen.GetFingerprintAsNumPy(m),bitorder='little').tobytes())
    dest['resolved']=np.zeros(len(smiles),bool)
    with rdBase.BlockLogs():
        for i,text in enumerate(smiles):
            m=Chem.MolFromSmiles(text.decode())
            if m is None:continue
            canonical=Chem.MolToSmiles(m,isomericSmiles=True)
            # Largest preferred fragment, uncharged. No external coordinate information.
            parent=FragmentParent(m,skipStandardize=True)if '.'in canonical else m
            v=neutral.uncharge(parent)
            if Chem.SanitizeMol(v,catchErrors=True):continue
            con=Chem.MolToInchiKey(v)
            if len(con)!=27:continue
            parent_smiles=Chem.MolToSmiles(v,isomericSmiles=False)
            scaffold=GetScaffoldForMol(v)
            dest['exact'][i]=md(canonical.encode())
            dest['parent'][i]=md(parent_smiles.encode())
            dest['parent_conn'][i]=con[:14].encode()
            dest['morgan'][i]=fp(m)
            dest['parent_morgan'][i]=fp(v)
            if scaffold.GetNumAtoms():
                dest['murcko'][i]=md(Chem.MolToSmiles(scaffold,isomericSmiles=False).encode())
            dest['resolved'][i]=True
            dest['carbon'][i]=md(Chem.MolToSmiles(m,isomericSmiles=False).encode())
    npz(file,stamp=np.void(raw),source=digest,library=rdkit.__version__,**dest)
    return start,sha(file)
def main():
    import rdkit
    stamp=sha(Path(__file__))
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=5)
    opt=parser.parse_args()
    names=molecules()
    log('compound count',len(names),'library',rdkit.__version__)
    runs=[(i,names[i:i+3000],stamp)for i in range(0,len(names),3000)]
    blocks={}
    with ProcessPoolExecutor(max_workers=opt.workers)as pool:
        for i,(address,s)in enumerate(pool.map(panel,runs)):
            blocks[str(address)]=s
            if i%8==0:log('complete',i+1,'of',len(runs))
    merged=collections.defaultdict(list)
    for key,s in blocks.items():
        values=read(check(FOLDER/f'blocks/s{int(key):06d}.npz',s))
        for k,v in values.items():
            if k not in ('stamp','source','library'):merged[k].append(v)
    packet=FOLDER/'cohorts.npz'
    npz(packet,**{k:np.concatenate(v)for k,v in merged.items()})
    note=dict(script=stamp,raw=dict(earlier=EARLIER,later=QUERIES,historical=WIDE),blocks=blocks,output=sha(packet),
        rows=[W,N,FULL-N],version=rdkit.__version__)
    report(FOLDER/'cohorts.json',note)
    log('verified combined',sha(packet))
if __name__=='__main__':main()
