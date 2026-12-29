"""Optional Joint challenge peer selector for one eligible library.

Use only sender-approved molecules from a single supplied library. Owner
assignment, abstentions and representative selection are the caller's
responsibility. Pass one explicit row per owner, in stable tie-break order.
The verified variant required 22 distinct other owners.
"""
import numpy as np
from scipy.sparse import csr_matrix
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator as fp

def encode(smiles):
    """One sparse chiral atom-pair set per molecule, without multiplicities."""
    method=fp.GetAtomPairGenerator(includeChirality=True)
    columns={};p=[0];indices=[]
    for row,text in enumerate(smiles):
        m=Chem.MolFromSmiles(text)
        if m is None or m.GetNumHeavyAtoms()==0:raise ValueError('invalid molecule at row '+str(row))
        if len(Chem.GetMolFrags(m))>1:
            def key(x):return x.GetNumHeavyAtoms(),Chem.MolToSmiles(x)
            m=max(Chem.GetMolFrags(m,asMols=True),key=key)
        for bit in method.GetSparseCountFingerprint(m).GetNonzeroElements():
            if bit not in columns:columns[bit]=len(columns)
            indices.append(columns[bit])
        p.append(len(indices))
    a=csr_matrix((np.ones(len(indices),'f'),np.asarray(indices,'i4'),np.asarray(p,'i4')),
                  shape=(len(p)-1,len(columns)))
    a.sort_indices()
    return a

def select(smiles,owners,representatives,*,depth=22,chunk=192):
    """Return local row indices and similarities in descending Jaccard order.

    Resolve ties by the supplied representative ordering after quantizing
    to the same float16 precision used in the archived graph. No library
    merge, automatic shortening or synthetic backfill is performed.
    """
    owners=np.asarray(owners);rep=np.asarray(representatives)
    if (len(smiles)==0 or owners.shape!=(len(smiles),)or rep.ndim!=1 or rep.dtype.kind not in 'iu'
        or (rep<0).any()or (rep>=len(smiles)).any()or len(np.unique(owners))!=len(rep)
        or len(np.unique(owners[rep]))!=len(rep)):
        raise ValueError('provide one valid representative for every eligible owner')
    if not isinstance(depth,int)or depth<1 or depth>=len(rep):raise ValueError('insufficient distinct peer owners')
    if not isinstance(chunk,int)or chunk<1:raise ValueError('invalid chunk size')
    x=encode(smiles)
    bank=x[rep].T.tocsr()
    n=np.diff(x.indptr).astype('f')
    address=np.empty((len(smiles),depth),'i4')
    score=np.empty((len(smiles),depth),'f2')
    for j in range(0,len(smiles),chunk):
        r=slice(j,j+chunk)
        common=(x[r]@bank).toarray()
        joint=n[r,None]+n[rep]-common
        sim=(common/np.maximum(joint,1.)).astype('f2')
        sim[owners[r,None]==owners[rep]]=-1.
        order=np.argsort(-sim.astype('f'),kind='stable',axis=1)[:,:depth]
        address[r]=rep[order]
        score[r]=np.take_along_axis(sim,order,axis=1)
    if np.any(score<0)or np.any(owners[address]==owners[:,None]):
        raise ValueError('invalid owner relation')
    return address,score
