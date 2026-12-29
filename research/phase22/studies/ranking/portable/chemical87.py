"""Private chemistry-only front end for the community Joint operator.
Topology and representation definitions follow series_graph22.py, signature checked in proof87.py.
One eligible library per call. No training, application or assessment lookup tables.
"""
from functools import lru_cache
from rdkit import Chem,rdBase
from rdkit.Chem import rdFingerprintGenerator as fp,rdMMPA
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.sparse import csr_matrix
import hashlib
import numpy as np
VIEWS=('hybrid','pair','atomic','fragments')

PARTS=['one_cut','linker','dual','framework','plain','atoms','pharmacophore','torsions','pairs']
WIDTH=28
@lru_cache(maxsize=1)
def methods():
    return [fp.GetMorganGenerator(radius=3,includeChirality=True),
            fp.GetMorganGenerator(radius=3,includeChirality=True,atomInvariantsGenerator=fp.GetMorganFeatureAtomInvGen()),
            fp.GetTopologicalTorsionGenerator(includeChirality=True),
            fp.GetAtomPairGenerator(includeChirality=True)]
def stable(s):
    return int.from_bytes(hashlib.sha256(s.encode('utf-8')).digest()[:8],'little')
def count(s):
    x=Chem.MolFromSmiles(s,sanitize=False)
    if x is None:return 0
    return x.GetNumHeavyAtoms()
def one(text):
    m=Chem.MolFromSmiles(text)
    if m is None or m.GetNumHeavyAtoms()<1:raise ValueError("Unusable ligand record")
    if len(Chem.GetMolFrags(m))>1:
        def key(x):return (x.GetNumHeavyAtoms(),Chem.MolToSmiles(x))
        m=max(Chem.GetMolFrags(m,asMols=True),key=key)
    n=m.GetNumHeavyAtoms()
    result=[{}for _ in PARTS]
    def add(k,s,z=0):
        if not s:return
        if not z:z=count(s)
        if z<max(7,.22*n):return
        level=np.sqrt(z/max(n,1))
        key=stable(s)
        result[k][key]=max(level,result[k].get(key,0.))
    scaffold=MurckoScaffold.GetScaffoldForMol(m)
    if scaffold.GetNumHeavyAtoms():
        add(3,Chem.MolToSmiles(scaffold,isomericSmiles=False),scaffold.GetNumHeavyAtoms())
        try:
            baseline=MurckoScaffold.MakeScaffoldGeneric(scaffold)
            add(4,Chem.MolToSmiles(baseline),baseline.GetNumHeavyAtoms())
        except (ValueError,RuntimeError):pass
    # One cut captures terminal edits. Two cuts capture either a common
    # pair of ends with different linkers or a framework bearing two edits.
    if n>=8:
        for middle,sides in rdMMPA.FragmentMol(m,maxCuts=2,maxCutBonds=26,resultsAsMols=False):
            if not middle:
                for item in sides.split('.'):add(0,item)
            else:
                add(1,sides)
                add(2,middle.replace('[*:2]','[*:1]'))
    for j,solver in enumerate(methods()):
        result[5+j]={int(a):1. for a in solver.GetSparseCountFingerprint(m).GetNonzeroElements()}
    return n,result
def matrix(data,col):
    n=len(data);vocab={};indices=[];weights=[];ptr=[0]
    for _,row in data:
        for k,w in row[col].items():
            if k not in vocab:vocab[k]=len(vocab)
            indices.append(vocab[k]);weights.append(w)
        ptr.append(len(indices))
    x=csr_matrix((np.asarray(weights,'f'),np.asarray(indices,'i4'),np.asarray(ptr,'i4')),shape=(n,len(vocab)))
    x.sort_indices()
    return x
def policies(values):
    one,link,dual,ring,plain,atom,pharma,tor,pair=values
    signal=.53*atom+.25*pharma+.14*tor+.08*pair
    skeleton=.38*ring+.12*plain+.25*atom+.15*pair+.10*tor
    core=np.maximum(one,np.maximum(.90*dual,.84*link))
    cut=.56*core+.15*ring+.10*plain+.19*signal
    blended=.44*signal+.35*cut+.21*skeleton
    return dict(atomic=atom,pharmacophore=pharma,pair=pair,chemistry=signal,
       scaffold=skeleton,fragments=cut,hybrid=blended)

def _matrix(table,kind,begin,end,rep):
    """Mirror the archival binary16 staging between sparse multiplication and the weighted formulas."""
    left=table[begin:end]
    right=table[rep]
    sim=(left@right.T).toarray()
    if kind<5:
        sim=1.-np.exp(-sim)
    else:
        a=np.diff(left.indptr).astype('f')[:,None]
        b=np.diff(right.indptr).astype('f')[None,:]
        sim/=np.maximum(a+b-sim,1.)
    if sim.dtype!=np.float32 or not np.isfinite(sim).all()or sim.min()<0. or sim.max()>1.:
        raise ArithmeticError('Invalid chemical similarity')
    return sim.astype('f2').astype('f')

def build(smiles,owner,representative,*,width=96,workers=1):
    """Require one identity-resolved whole library and its frozen representative row order.
    Preserve the original release's deterministic row order through every tie.
    No pooling between libraries or replacement of missing inputs.
    """
    if rdBase.rdkitVersion!='2024.03.4':raise RuntimeError('Requires the registered RDKit environment')
    if not isinstance(width,int)or width<1 or width>256:raise ValueError('Invalid row block')
    n=len(smiles);owner=np.asarray(owner);rep=np.asarray(representative)
    if not 29<=n<=5120 or rep.ndim!=1 or not 29<=len(rep)<=n:
        raise ValueError('Requires at least 29 distinct eligible identities in at most 5120 rows')
    if owner.shape!=(n,)or owner.dtype.kind not in 'iu' or rep.dtype.kind not in 'iu':
        raise ValueError('Invalid ownership information')
    if rep.min()<0 or rep.max()>=n or np.unique(owner[rep]).size!=len(rep)or len(np.unique(owner))!=len(rep):
        raise ValueError('Representative set must exactly cover the library')
    if not all(isinstance(s,str)and 0<len(s)<=8192 and s.isascii() for s in smiles):
        raise ValueError('Expected validated SMILES text')
    # A caller could accidentally rank the same input under two owners. The upstream
    # H alias guard handles graph-equivalent alternatives and historical collisions.
    owner_for={}
    for row,s in enumerate(smiles):
        if owner_for.setdefault(s,owner[row])!=owner[row]:raise ValueError('Duplicate sequence crossed owners')
    if workers>1 and n>320:
        from pool90 import parallel
        data=parallel(smiles,workers)
    else:
        with rdBase.BlockLogs():
            data=[one(s)for s in smiles]
    heavy=np.array([k for k,_ in data],'i2')
    banks=[matrix(data,k)for k in range(len(PARTS))]
    del data
    addr={name:np.empty((n,WIDTH),'i2')for name in VIEWS}
    weights={name:np.empty((n,WIDTH),'f2')for name in VIEWS}
    for begin in range(0,n,width):
        end=min(begin+width,n);sl=slice(begin,end)
        valid=owner[sl,None]!=owner[rep]
        source=[_matrix(tab,k,begin,end,rep)for k,tab in enumerate(banks)]
        values=policies(source)
        for name in VIEWS:
            # Sorting all representatives rather than guessing at ties also works
            # for all-zero similarity and repeated owner variants.
            scores=np.where(valid,values[name],-1.)
            order=np.argsort(-scores,kind='stable',axis=1)[:,:WIDTH]
            keep=np.take_along_axis(scores,order,axis=1)
            if keep.min()<0.:raise ArithmeticError('Unexpected owner match')
            addr[name][sl]=rep[order]
            weights[name][sl]=keep
    return heavy,addr,weights
