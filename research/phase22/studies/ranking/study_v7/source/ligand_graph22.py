"""Deterministic ligand graph and pharmacophore encoding for the W archive.

Build once for each disjoint representative and each submitted structure.
No response, study, group metadata or target identity is exposed to an
atom. Explicit molecular charge, chirality and multicomponent structures
are retained. Missing atom-charge descriptors have a separate mask.
"""
from identify22 import molecules,W,WIDE,QUERIES
from exposure22 import episodes
from vault import *
from concurrent.futures import ProcessPoolExecutor
import argparse
BOX=OUT/'ligand_graph'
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
def block(task):
    import rdkit
    from rdkit import rdBase
    address,text,stamp=task
    path=BOX/'blocks'/f'p{address:06}.npz'
    material=hashlib.sha256(b'\n'.join(text)).hexdigest()
    if path.exists():
        x=read(path,'material','source','version','summary')
        assert x['material'].item()==material and x['source'].item()==stamp and x['version'].item()==rdkit.__version__
        return path.name,sha(path),x['summary'].sum(0).tolist()
    rows=[]
    with rdBase.BlockLogs():
        for i,s in enumerate(text):
            try:rows.append(units(s))
            except Exception as ex:raise RuntimeError(f'Encoding failed at graph row {i+address}')from ex
    atoms,edges,links,erg,meta=zip(*rows)
    y=np.array(meta,'f')
    npz(path,nodes=np.concatenate(atoms),edges=np.concatenate(edges),links=np.concatenate(links),
        erg=np.stack(erg),summary=y,material=material,source=stamp,version=rdkit.__version__)
    return path.name,sha(path),y.sum(0).tolist()
def run(workers,chunk):
    import rdkit
    version=sha(Path(__file__));names=molecules()
    a=read(check(EARLY/'completion/episodes.npz',EPISODES),'representative')
    keep=np.flatnonzero(~episodes()['disjoint'])
    address=np.r_[a['representative'][keep],np.arange(W,W+N)]
    assert len(keep)==440770 and len(address)==len(np.unique(address))
    selected=[names[i]for i in address]
    tasks=[(i,selected[i:i+chunk],version)for i in range(0,len(address),chunk)]
    start=time.time();blocks={};summary=np.zeros(len(META))
    with ProcessPoolExecutor(max_workers=workers)as p:
        for j,(name,digest,totals)in enumerate(p.map(block,tasks)):
            blocks[name]=digest;summary+=totals
            if j%4==0:log('encoded',j+1,len(tasks),round(time.time()-start,1))
    path=BOX/'axis.npz'
    npz(path,members=keep,rows=address)
    report(path.with_suffix('.json'),dict(source=version,rdkit=rdkit.__version__,columns=COLUMNS,edge=LINKS,
       summary=META,count=len(selected),historical=len(keep),eligible=sig(roster()['safe']),
       fields=dict(zip(META,summary.tolist())),library=WIDE,probes=QUERIES,screen=sha(OUT/'identity/eligibility.json'),
       packet=sha(path),blocks=blocks,chunk=chunk))
    log('done',sha(path),len(address),round(time.time()-start,1))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);p.add_argument('--chunk',type=int,default=3000)
    z=p.parse_args()
    run(z.workers,z.chunk)
