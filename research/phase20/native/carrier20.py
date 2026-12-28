"""Fixed, historical-only carrier evidence. No benchmark labels or old nominations.

The input bank is the deduplicated pre-registration created by the admission
study. None of its learners, assignment scores or historical menus is loaded.
"""
from pathlib import Path
import hashlib,os,sys
import numpy as np
from contract20 import need,check,sha,inputs
SIBLING=Path(__file__).resolve().parents[1]/'admission'
sys.path.insert(0,str(SIBLING))
import admit20 as c
import curve20 as census

ARCHIVE='37adc5530b2df05ef796db6bc855ef8bc448e4cc931914bee7b8711c7076ec0c'
BANK='ee24bdd56652e2d8ea2f79a7f4859572fc878153acc282be56a490945304d311'
FIELDS=('address','ptr','target','roles','primary','eligible')
KERNEL='d7208f979eab92a33ad11a01af04f03d0b6b990b81fa1fdcc82d225d398455f5'
STATIC={'admit20.py':'ef7ae96155ae40bb40cfd10b9eda7aaccf4ec0555d847808586ad36d3e2c92fe',
        'curve20.py':'604e9a0c99d7155df06d48bb3e3508772073f154240a43193685935410668f16',
        'excess20.cpp':'9d5ca9f4fe75435d0b19d0915fb15f65c175cf1652ea9635dc1da239fec54aa8'}
def chemistry(words):
    """Same parent, five generators and bit order as the original encoders."""
    import aigis._molecule as m
    from rdkit import Chem,DataStructs
    check(Path(m.__file__),KERNEL,lf=True)
    packed=[]
    for word in inputs(words):
        mol=Chem.MolFromSmiles(m.clean_smiles(word))
        need(mol is not None and mol.GetNumAtoms()>0,'Invalid structure')
        parent=max(Chem.GetMolFrags(mol,asMols=True),key=lambda x:x.GetNumHeavyAtoms())
        chem=Chem.MolToSmiles(parent,isomericSmiles=True)
        packed.append([np.frombuffer(DataStructs.BitVectToBinaryText(fp),np.uint8)for fp in m.fingerprints(chem)])
    return np.asarray(packed,'u1')

def hash_rows(fp):
    h=np.empty(len(fp),'V32')
    for j,row in enumerate(fp):h[j]=hashlib.sha256(row).digest()
    return h

class Carriers:
    """Require external owner/neutral clearance. Primary identity is checked again."""
    def __init__(self,threads,root=None):
        need(1<=threads<=64,'Invalid threads')
        need(c.HERE==SIBLING and c.code(STATIC)==STATIC,'Unexpected census driver')
        root=c.MODEL/'wave_live_A' if root is None else Path(root)
        cf=c.note(root/'manifest.json',BANK)
        need(not cf['includes_queries']and not cf['includes_labels'],'Invalid bank')
        need(cf['profiles']==c.PROFILES and cf['bank']==census.SIGNED,'Inconsistent library')
        data=c.read(c.pin(root/'library.npz',cf['library']),*FIELDS)
        for k,v in data.items():need(c.sig(v)==cf['fields'][k],'Changed '+k)
        self.threads=threads
        self.primary=data['primary']
        self.eligible=data['eligible']
        self.sc=census.Scanner()
        self.info=self.sc.bind(data,census.bank(data['address']),threads)
        need(self.info.stats['assignment']==cf['assignment'],'Unverified sign rotation')
        c.eq(np.unique(hash_rows(np.ascontiguousarray(self.sc.z[:,0]))),self.primary)
        need(len(self.primary)==len(data['address'])==953394 and len(self.eligible)==2117 and
             (np.diff(self.eligible)>0).all(),'Invalid support')
    def permitted(self,fp,clear):
        need(fp.ndim==3 and fp.dtype==np.uint8 and fp.shape[1:]==(5,256),'Bad views')
        need(isinstance(clear,np.ndarray)and clear.dtype==np.bool_ and clear.shape==(len(fp),),
             'Explicit prior identity clearance required')
        h=hash_rows(np.ascontiguousarray(fp[:,0]))
        ix=np.searchsorted(self.primary,h).clip(0,len(self.primary)-1)
        return clear&(self.primary[ix]!=h)&fp[:,0].any(1)
    def scan(self,fp,clear,threads=None):
        need(self.permitted(fp,clear).all(),'Blocked or undecided input')
        z=self.sc.predict(np.ascontiguousarray(fp),threads or self.threads)
        need(np.isfinite(z).all(), 'Invalid evidence')
        return z.transpose(0,2,1,3).astype('f2')

def destination():
    p=c.XX/'results/native'/os.environ['UNIT']/os.environ['REL']/os.environ['PBS_JOBID']
    p.mkdir(parents=True,exist_ok=False)
    return p

