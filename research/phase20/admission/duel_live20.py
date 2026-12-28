"""Independent forward exchange over all three historical masked proposals."""
from pathlib import Path
from types import SimpleNamespace as NS
import sys
import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator as gen
import admit20 as c
import expert_live20 as live
import duel_model20 as net
import duel_token20 as deep
import duel_policy20 as policy

WEIGHTS={'aligned':'ba3010f9ff5184b474afbb2e0a4743cb009a6d75151ba9cde559b8488d85a78d',
         'classifier':'ea8c19ecb8ee88b3218363b8153f94fc5b8ee7da045571dc6370825f55417214',
         'displaced':'ddf90b0d4c925d1fa6b5fea7adb823f226ee163ae8379b68392d204482310fc6'}
CODE={'geometry_memory19.py':'b0d0b3debed096e76f9cde160871b6cf25e0a6baefd0b256459640fbcb858b87',
      'profiles_model19.py':'e792fe7153d36e8c9c48232c3a2ea429d61571fa90a8683b122af7ccf71e102d'}
PRIMARY=gen.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
GENERATORS=(gen.GetMorganGenerator(radius=3,fpSize=2048,includeChirality=False),
     gen.GetRDKitFPGenerator(maxPath=6,useHs=False,fpSize=2048,branchedPaths=True),
     gen.GetAtomPairGenerator(maxDistance=20,includeChirality=False,fpSize=2048,countSimulation=True))
def pack(obj,view):
    return np.packbits(view.GetFingerprintAsNumPy(obj),bitorder='little')
def dual(smiles,packed):
    raw=Chem.MolFromSmiles(str(smiles))
    if raw is None or not raw.GetNumAtoms():raise ValueError('Missing chemistry')
    if not np.array_equal(pack(raw,PRIMARY),packed[0]):raise ValueError('Primary view disagrees with the molecular packet')
    if raw.GetNumHeavyAtoms()!=raw.GetNumAtoms():
        raw=Chem.RemoveAllHs(raw,sanitize=False)
        raw.UpdatePropertyCache(strict=False);Chem.GetSymmSSSR(raw)
    simple=Chem.RWMol()
    for _ in range(raw.GetNumAtoms()):
        atom=Chem.Atom(6)
        atom.SetNoImplicit(True)
        simple.AddAtom(atom)
    for bond in raw.GetBonds():simple.AddBond(bond.GetBeginAtomIdx(),bond.GetEndAtomIdx(),Chem.BondType.SINGLE)
    simple.UpdatePropertyCache(strict=False)
    Chem.GetSymmSSSR(simple)
    return np.stack([pack(z,g)for z in (raw,simple)for g in GENERATORS]).reshape(2,3,256)
class Encoders:
    """Exact implementations and states of the old 2,117-way encoder."""
    def __init__(self,old,library):
        code=Path(old).resolve();root=Path(library)
        for name,stamp in CODE.items():c.pin(code/name,stamp)
        sys.path.insert(0,str(code))
        try:
            import profiles_model19
            import geometry_memory19
            c.pin(profiles_model19.__file__,CODE['profiles_model19.py'])
            c.pin(geometry_memory19.__file__,CODE['geometry_memory19.py'])
        finally:sys.path.pop(0)
        self.masks=[]
        for name in c.ARMS:
            path=c.pin(root/(name+'.pt'),WEIGHTS[name])
            state=torch.load(path,map_location='cpu',weights_only=True)['parameters']
            model=geometry_memory19.Encoder(state['frequency'])
            model.load_state_dict(state,strict=True)
            self.masks.append(model.eval())
    @torch.inference_mode()
    def raw(self,smiles,fp):
        if not 1<=len(smiles)<=64 or len(smiles)!=len(fp):raise ValueError('Invalid input count')
        packed=torch.from_numpy(np.stack([dual(s,p)for s,p in zip(smiles,fp)]))
        # Preserve the 64-row matrix arithmetic. Padding is replay of the
        # caller's query and is never interpreted as competing suggestions.
        b=packed[torch.arange(64)%len(packed)]
        domain=torch.zeros(64,dtype=torch.long)
        y=[model(b,domain)[1][:len(packed)]for model in self.masks]
        return torch.stack(y,2).float().numpy()
class Challenger(live.Session):
    def __init__(self,gallery,root,stamp,encoders):
        super().__init__(gallery,root,stamp,'duel')
        self.encoders=encoders
    @staticmethod
    def network(mode):return net.Exchange(mode)
    @torch.inference_mode()
    def forecasts(self,ids,tags,x,slot,folds,mode):
        names=torch.from_numpy(ids.astype('i8'))
        raw=torch.from_numpy(x.astype('f2'))
        valid=names[:,:72]>=0
        raw.masked_fill_(~valid[:,:,None],0.)
        if not torch.isfinite(raw).all():raise ValueError('input precision')
        tags=torch.from_numpy(tags)
        seats=torch.from_numpy(slot.astype('i8'))
        results=[]
        for k in folds:
            model,=self.load(k,mode)
            z,prior,mass=net.native_z(raw,valid,self.picks,model.scale)
            results.append(model(z,prior,tags,names,seats,*self.refs))
        return tuple(torch.stack(z).mean(0).numpy()for z in zip(*results))
    @torch.inference_mode()
    def predict(self,smiles,fp,clear,native,x,names,current,*,role='mean',mode='linked',
                rule=policy.Exchange(),batch=20):
        if not 1<=batch<=64 or len(smiles)!=len(fp):raise ValueError('batch alignment')
        d=self.checked(fp,clear,native,x,names,current,role)
        out=current.copy()
        use=np.zeros(len(out),bool)
        for j in range(0,len(d.address),batch):
            sl=slice(j,j+batch)
            row=d.address[sl]
            curves,propagated=self.g._features(fp[row])
            raw=self.encoders.raw([smiles[i]for i in row],fp[row])
            ids,tags=deep.fresh(d.ids[sl],raw,curves,propagated)
            eligible=np.where(ids>=0,self.eligible[ids],-1)
            active=policy.locations(eligible,current[row])
            y=self.forecasts(ids,tags,x[row],active.slot,d.folds,mode)
            out[row]=policy.decide(active,policy.capture(active,y),rule)
            use[row]=True
        c.eq(out[~use],current[~use])
        return NS(order=out,use=use)

