"""Optional RDKit adapter for isolated direct-site inference. No data dependencies."""
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as rd
NAMES='atoms heavy mass carbon nitrogen oxygen sulfur phosphorus halogen fluorine other aromatic sp3 donors acceptors charge polar_surface logp refraction rotors rings heterorings aromatic_rings fused volume_proxy fraction_polar fraction_cyclic fraction_aromatic donor_ratio acceptor_ratio pos_count neg_count'.split()
def describe(smiles):
 m=Chem.MolFromSmiles(smiles)
 if m is None or not m.GetNumHeavyAtoms():return [0.]*len(NAMES),False
 at=list(m.GetAtoms());num=[a.GetAtomicNum()for a in at]
 ring=sum(int(a.IsInRing())for a in at);arom=sum(int(a.GetIsAromatic())for a in at)
 pos=sum(int(a.GetFormalCharge()>0)for a in at);neg=sum(int(a.GetFormalCharge()<0)for a in at)
 c,n,o,s,p,f=[num.count(t)for t in (6,7,8,16,15,9)]
 hal=f+num.count(17)+num.count(35)+num.count(53);heavy=m.GetNumHeavyAtoms()
 d=rd.CalcNumHBD(m);a=rd.CalcNumHBA(m)
 logp,mr=rd.CalcCrippenDescriptors(m)
 rcount=rd.CalcNumRings(m);mass=rd.CalcExactMolWt(m)
 v=[m.GetNumAtoms(),heavy,mass,c,n,o,s,p,hal,f,heavy-c-n-o-s-p-hal,arom,rd.CalcFractionCSP3(m),
    d,a,Chem.GetFormalCharge(m),rd.CalcTPSA(m),logp,mr,rd.CalcNumRotatableBonds(m),rcount,rd.CalcNumHeterocycles(m),rd.CalcNumAromaticRings(m),
    sum(int(m.GetRingInfo().NumAtomRings(j)>1)for j in range(len(at))),rd.CalcLabuteASA(m),(n+o+s)/heavy,ring/heavy,arom/heavy,d/heavy,a/heavy,pos,neg]
 return v,True

def ligand_array(smiles):
 if isinstance(smiles,str):smiles=[smiles]
 y=[describe(s)for s in smiles]
 if not y or not all(v for a,v in y):raise ValueError('Nonempty valid ligand strings are required')
 out=np.asarray([a for a,_ in y],'f')
 if out.shape!=(len(smiles),32)or not np.isfinite(out).all():raise ValueError('Invalid ligand features')
 return out
