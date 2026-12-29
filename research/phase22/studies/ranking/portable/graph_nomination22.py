"""CPU inference for the historical molecular graph proposal on the screened axis.

Requires externally guarded inputs and authenticated model assets. Predictions
are recomputed in float32. Small order changes vs historical GPU bfloat16
inference can occur, especially for near ties. Only proposal addresses leave
the graph branch and no assay observations are opened.
"""
import json,hashlib
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import torch,math
from torch import nn
from torch.nn import functional as F
class Residual(nn.Module):
    def __init__(self,n,drop):
        super().__init__()
        self.f=nn.Sequential(nn.LayerNorm(n),nn.Linear(n,n),nn.SiLU(),nn.Dropout(drop),nn.Linear(n,n))
    def forward(self,x):return x+self.f(x)
class MolecularEncoder(nn.Module):
    def __init__(self,width=128,steps=4,groups=8,drop=.16):
        super().__init__()
        self.h=width;self.groups=groups;self.drop=drop
        self.register_buffer('place',torch.tensor([0,56,64,72,78,87,89,97,109,115,149,151]))
        self.register_buffer('limit',torch.tensor([55,7,7,5,8,1,7,11,5,33,1,5]))
        self.register_buffer('field',torch.tensor([0,1,2,3,4,5,6,7,8,9,10,15]))
        self.register_buffer('bond_code',torch.tensor([16,8,4,1]))
        self.opening=nn.Sequential(nn.Linear(176,width),nn.LayerNorm(width),nn.SiLU())
        self.bonds=nn.Embedding(16*16,width)
        self.first=nn.Sequential(nn.Linear(width,width),nn.LayerNorm(width))
        self.units=nn.ModuleList([nn.Sequential(nn.Linear(width,width,bias=False),nn.LayerNorm(width))for _ in range(steps)])
        self.end=nn.Sequential(nn.Linear(width*2,width),nn.LayerNorm(width),nn.SiLU())
        self.queries=nn.Linear(width,groups)
        self.values=nn.Linear(width,width)
        self.read=nn.Sequential(nn.Linear(width*3,width*2),nn.LayerNorm(width*2),nn.SiLU())
    def encode(self,x):
        c=x.index_select(1,self.field).long()
        c[:,4]=(c[:,4]-6).clamp_min(0)
        c=self.place+torch.minimum(c,self.limit)
        features=torch.zeros((len(c),176),device=c.device)
        features.scatter_(1,c,1.)
        z=x[:,11:15].float()
        charge=(z[:,0]-128.)/45.
        charge=torch.where(z[:,0]>0,charge,0.)
        a=torch.stack([charge,(z[:,1]-128.)/40.,z[:,2]/64.,z[:,3]/90.],1)
        features[:,160:164]=a
        features[:,164:168]=a.square().clamp(max=4.)
        features[:,168]=(z[:,0]==0).float()
        features[:,169:175]=((x[:,9,None]>>torch.arange(6,device=c.device))&1).float()
        features[:,175]=(x[:,7].float()/7.).clip(max=2.)
        return self.opening(features)
    def forward(self,b):
        # Each edge holds both directed messages in adjacent rows.
        h=self.encode(b.nodes)
        source=b.edge.flatten()
        encoded=self.bonds((b.bonds.long()*self.bond_code).sum(1)).to(h.dtype)
        base=h.index_select(0,source).view(-1,2,self.h)+encoded[:,None,:]
        initial=self.first(base.flatten(0,1))
        message=F.silu(initial)
        def arrive(x):
            reverse=x.view(-1,2,self.h).flip(1).reshape(-1,self.h)
            total=torch.zeros_like(h).index_add_(0,source,reverse)
            return reverse,total
        for k,unit in enumerate(self.units):
            reverse,bucket=arrive(message)
            visible=bucket.index_select(0,source)-reverse
            write=unit(F.dropout(visible,self.drop*.35,self.training))
            message=.28*message+.72*F.silu(initial+write)
        _,incoming=arrive(message)
        state=self.end(torch.cat((h,incoming),1))
        alpha=torch.sigmoid(self.queries(state).float()).clamp_min(1.e-4)
        value=self.values(state).float()
        selected=(value.view(-1,self.groups,self.h//self.groups)*alpha[:,:,None]).flatten(1)
        pooled=torch.cat([alpha,selected,state.float(),state.float().square()],1)
        pool=pooled.new_zeros((b.count,pooled.shape[1])).index_add_(0,b.location,pooled)
        weight,avg,mean,second=pool.split((self.groups,self.h,self.h,self.h),dim=1)
        avg=(avg.view(-1,self.groups,self.h//self.groups)/weight[:,:,None]).flatten(1)
        n=b.sizes[:,None]
        mean=mean/n
        deviation=(second/n-mean.square()).clamp_min(1.e-5).sqrt()
        return self.read(torch.cat([avg,mean,deviation],-1))
class SemanticBank(nn.Module):
    def __init__(self,targets,m=256,size=160,drop=.16,learned=True):
        super().__init__()
        self.learned=learned;self.dimension=size
        self.projections=nn.ModuleList([nn.Sequential(nn.Linear(a,m,bias=False),nn.LayerNorm(m),
            nn.SiLU(),nn.Dropout(drop),nn.Linear(m,m,bias=False))for a in (720,1280,1280,1280)])
        self.amplitude=nn.Parameter(torch.tensor([.88,.8,.54,.54]))
        self.normalizer=nn.LayerNorm(m)
        self.encoder=nn.Sequential(Residual(m,drop),nn.LayerNorm(m),nn.Linear(m,4*size,bias=False))
        self.identity=nn.Parameter(torch.randn(targets,m)*.45)
    def forward(self,data):
        state=torch.zeros_like(self.identity)
        if self.learned:state=state+self.identity
        for k,(field,operator)in enumerate(zip(data,self.projections)):
            if field is not None:state=state+self.amplitude[k]*operator(field)
        return self.encoder(self.normalizer(state)).view(len(state),4,-1).permute(1,2,0)
class Directed(nn.Module):
    def __init__(self,prior,graph=True,use_fp=True,erg=True,steps=4,h=128,m=640,size=160,drop=.26,depth=2,learned=True):
        super().__init__()
        self.graph=graph;self.use_fp=use_fp;self.erg=erg;self.size=size;self.drop=drop
        assert graph or use_fp
        length=0
        if graph:
            self.fragments=MolecularEncoder(h,steps,drop=drop*.6)
            length+=2*h
        if use_fp:
            self.register_buffer('offset',torch.arange(8,dtype=torch.uint8))
            self.fingerprints=nn.Sequential(nn.Linear(10240,m,bias=False),nn.LayerNorm(m),nn.SiLU())
            length+=m
        if erg:
            self.pharmacophore=nn.Sequential(nn.Linear(329,192),nn.LayerNorm(192),nn.SiLU())
            length+=192
        self.fusion=nn.Sequential(nn.LayerNorm(length),nn.Dropout(drop*.48),nn.Linear(length,m),
            *(Residual(m,drop)for _ in range(depth)),nn.LayerNorm(m))
        self.protein=SemanticBank(len(prior),size=size,drop=drop*.7,learned=learned)
        self.molecule=nn.Sequential(nn.Dropout(drop*.42),nn.Linear(m,4*size))
        self.offsets=nn.Parameter(prior.clone())
        self.endpoint=nn.Parameter(torch.tensor(.2))
    def encode(self,b):
        code=[]
        if self.graph:code.append(self.fragments(b))
        if self.use_fp:
            fp=((b.fp[:,:,:,None]>>self.offset)&1).float().flatten(2)
            if self.training:
                fp=F.dropout(fp,.065)*F.dropout(torch.ones_like(fp[:,:,:1]),.07)
            code.append(self.fingerprints(fp.flatten(1)))
        if self.erg:
            aux=torch.cat([torch.log1p(b.erg.float()),b.metadata],1)
            code.append(self.pharmacophore(aux))
        if len(code)>1 and self.training:
            # Stochastic evidence dropout applies to whole chemical views.
            code=[x*F.dropout(torch.ones_like(x[:,:1]),.06)for x in code]
        return self.fusion(torch.cat(code,1))
    def project(self,hidden,table):
        q=self.molecule(hidden).reshape(-1,4,self.size).permute(1,0,2)
        z=torch.bmm(q,table).float()*(self.size**-.5)
        return z.permute(1,2,0)+self.offsets
COLUMNS=['element','degree','valence','hydrogens','formal_charge','aromatic','hybridization',
         'ring_size','stereo','feature','mass_label','charge','logp','refractivity','polar_surface','radical']
LINKS=['kind','conjugated','ring','stereo']
META=['atoms','edges','rings','components','formal_charge','mass','tpsa','rotors','sp3','hbd','hba','logp','mr','charge_unavailable']
def units(text):
    import rdkit
    from rdkit import Chem,rdBase
    from rdkit.Chem import rdMolDescriptors as md,rdPartialCharges as p,rdReducedGraphs as rg
    m=Chem.MolFromSmiles(text)
    assert m is not None and m.GetNumAtoms()
    Chem.AssignStereochemistry(m,cleanIt=True,force=True)
    n=m.GetNumAtoms();b=m.GetNumBonds()
    info=m.GetRingInfo()
    effect=np.zeros((n,len(COLUMNS)),np.uint8)
    charge=np.zeros(n);logp=md._CalcCrippenContribs(m);area=md._CalcTPSAContribs(m,includeSandP=True)
    mask=md.GetFeatureInvariants(m)
    try:p.ComputeGasteigerCharges(m)
    except (RuntimeError,ValueError):pass
    for j,a in enumerate(m.GetAtoms()):
        q=a.GetDoubleProp('_GasteigerCharge')if a.HasProp('_GasteigerCharge')else np.nan
        charge[j]=q
        # Stable absolute configuration when present, unresolved chirality otherwise.
        label=a.GetProp('_CIPCode') if a.HasProp('_CIPCode')else ''
        cc={'R':1,'S':2,'r':3,'s':4}.get(label,5 if a.GetChiralTag() else 0)
        lg,mr=logp[j]
        effect[j]=[a.GetAtomicNum(),min(a.GetDegree(),15),min(20,max(0,a.GetTotalValence())),
            min(a.GetTotalNumHs(),10),max(0,min(20,10+a.GetFormalCharge())),int(a.GetIsAromatic()),
            int(a.GetHybridization()),min(24,info.MinAtomRingSize(j)),cc,mask[j],
            int(a.GetIsotope()!=0),max(1,min(255,128+round(q*100)))if np.isfinite(q)else 0,
            max(0,min(255,128+round(lg*80))),max(0,min(255,round(mr*16))),
            max(0,min(255,round(area[j]*5))),min(10,a.GetNumRadicalElectrons())]
    index=np.zeros((b,2),'u2');bonds=np.zeros((b,len(LINKS)),'u1')
    for j,a in enumerate(m.GetBonds()):
        index[j]=[a.GetBeginAtomIdx(),a.GetEndAtomIdx()]
        bonds[j]=[int(a.GetBondType()),int(a.GetIsConjugated()),int(a.IsInRing()),int(a.GetStereo())]
    raw=rg.GetErGFingerprint(m)
    assert raw.shape==(315,)and np.isfinite(raw).all()
    record=[n,b,info.NumRings(),len(Chem.GetMolFrags(m)),Chem.GetFormalCharge(m),
            md.CalcExactMolWt(m),md.CalcTPSA(m,includeSandP=True),md.CalcNumRotatableBonds(m),md.CalcFractionCSP3(m),
            md.CalcNumHBD(m),md.CalcNumHBA(m),*md.CalcCrippenDescriptors(m),int((~np.isfinite(charge)).sum())]
    assert np.isfinite(record).all()
    return effect,index,bonds,raw.astype('f2'),record

def load(folder, manifest_sha256):
    """Return encoder, descriptor scales, frozen projection, axis, posterior prior."""
    d=Path(folder)
    def checked(name,signed):
        path=d/name
        if hashlib.sha256(path.read_bytes()).hexdigest()!=signed:
            raise ValueError('unexpected graph asset '+name)
        return path
    state=json.loads(checked('manifest.json',manifest_sha256).read_text('utf8'))
    with np.load(checked('prior.npz',state['prior']),allow_pickle=False)as archive:
        axis,prior=archive['eligible'],archive['prior']
    payload=torch.load(checked('model.pt',state['model']),map_location='cpu',weights_only=True)
    model=Directed(torch.zeros_like(payload['weights']['offsets']),use_fp=False,m=512)
    del model.protein
    model.load_state_dict(payload['weights'],strict=True);model.eval()
    if (len(axis)!=2117 or (np.diff(axis)<=0).any()or prior.shape!=(2117,41)
        or payload['projection'].shape!=(4,160,2117)):raise ValueError('inconsistent graph axis')
    return NS(model=model,projection=payload['projection'],scale=[t.numpy()for t in payload['scale']],
        eligible=axis,prior=prior,feature_names=state['feature_names'])

def encode(texts):
    """Create a ragged graph batch from the supplied standardized smiles."""
    if not len(texts):raise ValueError('empty graph batch')
    nodes,edges,bonds,erg,summary=zip(*(units(str(t))for t in texts))
    heights=np.asarray(summary,'f');lengths=heights[:,0].astype('i8')
    offset=np.cumsum(lengths)-lengths
    return dict(nodes=np.concatenate(nodes),bonds=np.concatenate(bonds),
        edge=np.concatenate([e.astype('i8')+n for e,n in zip(edges,offset)]),
        location=np.repeat(np.arange(len(lengths),dtype='i8'),lengths),
        erg=np.asarray(erg),summary=heights)

@torch.inference_mode()
def project(context,batch):
    summary=batch['summary'];avg,std=context.scale
    meta=((np.arcsinh(summary)-avg)/std).clip(-6.,6.)
    b=NS(count=len(summary),metadata=torch.from_numpy(meta),sizes=torch.from_numpy(summary[:,0].astype('i4')),
        **{k:torch.from_numpy(batch[k]) for k in ('nodes','bonds','edge','location','erg')})
    logits=context.model.project(context.model.encode(b),context.projection)
    if not torch.isfinite(logits).all():raise ValueError('non-finite graph scores')
    survey,positive,sign,level=logits.unbind(2)
    combined=.5*(positive.sigmoid()+survey.sigmoid()*sign.sigmoid())
    order=torch.argsort(combined,dim=1,descending=True,stable=True)[:,:32]
    return context.eligible[order.numpy()]

def nominate(context,texts,chunk=64):
    if chunk<1 or not len(texts):raise ValueError('empty graph batch')
    return np.concatenate([project(context,encode(texts[i:i+chunk]))for i in range(0,len(texts),chunk)])
