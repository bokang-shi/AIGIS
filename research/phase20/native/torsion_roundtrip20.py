"""Check eight pre-serialization molecules without reading receptor information.

Input archive paths are arguments. The output contains aggregate counts and
source hashes only. Reference orders are sealed independently of this audit.
"""
from pathlib import Path
import argparse
import numpy as np
import gzip
import json
import hashlib
from rdkit import Chem,DataStructs,rdBase,RDLogger
from rdkit.Chem import rdFingerprintGenerator as fg
from rdkit.Chem.Scaffolds.MurckoScaffold import GetScaffoldForMol

FORMS='fa9ea4663253bf268060171ad8928f890f2da1a3c9f8fcab22ee367fcecc6cea'
MAP='483f20daf10499ca4730b64947d4df2d3ba8afe4f73f596230546297b54a6e91'
MOLECULES='e296372a90ddca031797eb800895bd14387d4ecf704e1969ae6e0bfe6f440157'
INPUT='ce74dca860e2dbe21545a147ce43250327b8cfe2a3c9fb791be3dca6cf6821e7'
CONVENTION='07c2d86ac9dd6513bf3df7e1a9a71d7b2873e055f183f73baca291d37f64cd3d'


def require(path,pin):
    with Path(path).open('rb')as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=pin:
            raise ValueError('Unexpected input digest')
    return path


def render(m):
    """Phase XII's ligand generation, including generators and stereo choices."""
    generators=[
        fg.GetMorganGenerator(radius=2,fpSize=2048),
        fg.GetMorganGenerator(radius=2,fpSize=2048,atomInvariantsGenerator=fg.GetMorganFeatureAtomInvGen()),
        fg.GetRDKitFPGenerator(maxPath=6,fpSize=2048),
        fg.GetAtomPairGenerator(fpSize=2048,includeChirality=True),
        fg.GetTopologicalTorsionGenerator(fpSize=2048,includeChirality=True)]
    return np.asarray([np.frombuffer(DataStructs.BitVectToBinaryText(g.GetFingerprint(m)),np.uint8)
                       for g in generators])


def changes(v,w):
    t=np.bitwise_xor(v,w)
    return dict(rows=int(np.count_nonzero(t.any(axis=(1,2)))),
                bytes=(t!=0).sum(axis=(0,2)).tolist(),bits=np.unpackbits(t,axis=2).sum(axis=(0,2)).tolist())


def inspect(root,forms,words,script):
    RDLogger.DisableLog('rdApp.*')
    if not __debug__:
        raise ValueError('Assertions required')
    assert hashlib.sha256(script.read_bytes().replace(b'\r\n',b'\n')).hexdigest()==CONVENTION
    registry=json.loads(require(forms/'summary.json',FORMS).read_text())
    with np.load(require(forms/'changed.npz',registry['private']))as z:
        q=z['q']
        archived=z['archived']
        issued=z['issued']
    with np.load(require(words,MOLECULES))as z:
        ix=np.searchsorted(z['q'],q)
        np.testing.assert_array_equal(z['q'][ix],q)
        plain=z['smiles'][ix].astype('U')
    with np.load(require(root/'phase15_2026-12-19/molecular/mapping.npz',MAP))as z:
        source=z['qid'][q]
    use=set(source.tolist())
    before={}
    archive=require(root/'phase12_expansion_2026-12-16/bdb_lig.tsv.gz',INPUT)
    with gzip.open(archive,'rb')as f:
        keys=next(f).split(b'\t')
        assert keys[0]==b'mid'and keys[2]==b'smiles'
        for line in f:
            idx=int(line.partition(b'\t')[0])
            if idx in use:
                before[idx]=line.split(b'\t',3)[2].decode('utf8')
                if len(before)==len(use):
                    break
    assert set(before)==use and len(q)==8
    from collections import defaultdict
    vectors=defaultdict(list)
    check=dict(refs=len(use),single=0,full_key=0,canonical=0,source_differs=0,
               action=0,canonical_no_chiral=0,unassigned=0)
    for slot,(mid,text)in enumerate(zip(source,plain,strict=True)):
        raw=before[int(mid)]
        m=Chem.MolFromSmiles(raw)
        check['source_differs']+=int(text!=raw)
        if '.' in raw:
            carbon=[f for f in Chem.GetMolFrags(m,asMols=True)if any(a.GetAtomicNum()==6 for a in f.GetAtoms())]
            assert len(carbon)==1
            m=carbon[0]
        else:check['single']+=1
        vectors['source'].append(render(m))
        identity=Chem.MolToInchiKey(m)
        spelling=Chem.MolToSmiles(m)
        Chem.MolToSmiles(GetScaffoldForMol(m),isomericSmiles=False)
        vectors['pre_serialization'].append(render(m))
        check['canonical']+=int(text==spelling)
        p=Chem.MolFromSmiles(text)
        fragment=max(Chem.GetMolFrags(p,asMols=True),key=lambda x:x.GetNumHeavyAtoms())
        c=Chem.MolFromSmiles(Chem.MolToSmiles(fragment,isomericSmiles=True))
        check['full_key']+=int(Chem.MolToInchiKey(c)==identity)
        vectors['saved'].append(render(p))
        vectors['native'].append(render(c))
        # Preserve molecular identity, change only the atom traversal. The
        # serialization-induced output permutation is available from RDKit.
        order=[int(q)for q in m.GetProp('_smilesAtomOutputOrder').strip('[] ,').split(',')]
        shuffled=Chem.RenumberAtoms(m,order)
        assert Chem.MolToSmiles(shuffled)==spelling
        vectors['renumbered_source'].append(render(shuffled))
        vectors['source_order_saved'].append(render(Chem.RenumberAtoms(p,np.argsort(order).tolist())))
        for label,obj in [('source',m),('canonical',p)]:
            s=Chem.Mol(obj)
            Chem.AssignStereochemistry(s,cleanIt=True,force=True)
            vectors['refreshed_'+label].append(render(s))
            no=Chem.Mol(obj)
            Chem.RemoveStereochemistry(no)
            vectors['achiral_'+label].append(render(no))
        check['action']+=int(not np.array_equal(vectors['source'][-1],vectors['renumbered_source'][-1]))
        check['canonical_no_chiral']+=int(not any(a.GetChiralTag()!=Chem.ChiralType.CHI_UNSPECIFIED for a in p.GetAtoms()))
        check['unassigned']+=int(any(t=='?'for _,t in Chem.FindMolChiralCenters(p,includeUnassigned=True)))
    matrix={method:np.stack(items)for method,items in vectors.items()}
    return dict(source=INPUT,convention=CONVENTION,roles=FORMS,toolkit=rdBase.rdkitVersion,
                code=hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n',b'\n')).hexdigest(),
                labels=0,summary=check,
                against_stored={method:changes(v,archived)for method,v in matrix.items()},
                against_live={method:changes(v,issued)for method,v in matrix.items()},
                achiral_difference=changes(matrix['achiral_source'],matrix['achiral_canonical']))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for key in ['root','forms','words','script','output']:
        ap.add_argument(key,type=Path)
    args=ap.parse_args()
    data=inspect(args.root,args.forms,args.words,args.script)
    with args.output.open('x',encoding='utf8',newline='\n')as fp:
        json.dump(data,fp,sort_keys=True,indent=2)
        fp.write('\n')

