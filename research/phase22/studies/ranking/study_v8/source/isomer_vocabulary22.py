"""Exact unfolded stereo and pharmacophore count fingerprints in short blocks.

Identifiers are never folded into a smaller bit space. No vocabulary,
frequency estimate or threshold is learned on receiver molecules.
"""
from identify22 import *
from types import SimpleNamespace as NS
import psutil
LOCATION=OUT/'retrospective/epitopes'
DESCRIPTORS=('stereo','family','paths','torsions')
STEP=768
def memory():
    m=psutil.Process().memory_info()
    rss=max(m.rss,getattr(m,'private',0),getattr(m,'peak_wset',0))//2**20
    if rss>657:raise MemoryError((rss,'maximum'))
    return rss
def palette():
    from rdkit.Chem import rdFingerprintGenerator as g
    return [g.GetMorganGenerator(radius=3,includeChirality=True),
        g.GetMorganGenerator(radius=3,includeChirality=True,atomInvariantsGenerator=g.GetMorganFeatureAtomInvGen()),
        g.GetAtomPairGenerator(includeChirality=True,maxDistance=17),
        g.GetTopologicalTorsionGenerator(includeChirality=True,torsionAtomCount=4)]
def describe(text,methods):
    from rdkit import Chem,rdBase
    from rdkit.Chem import rdMolDescriptors as desc
    atoms=[];values=[[]for _ in methods]
    with rdBase.BlockLogs():
        for t in text:
            m=Chem.MolFromSmiles(t.decode())
            assert m is not None and m.GetNumAtoms()
            Chem.AssignStereochemistry(m,cleanIt=True,force=True)
            atoms.append([m.GetNumAtoms(),m.GetNumBonds(),Chem.GetFormalCharge(m),desc.CalcFractionCSP3(m),
                desc.CalcTPSA(m),desc.CalcNumHBD(m),desc.CalcNumHBA(m),desc.CalcNumAromaticRings(m),
                desc.CalcNumRotatableBonds(m),desc.CalcNumRings(m),desc.CalcNumAtomStereoCenters(m),
                desc.CalcNumUnspecifiedAtomStereoCenters(m),*desc.CalcCrippenDescriptors(m)])
            for out,fn in zip(values,methods):
                packed=fn.GetSparseCountFingerprint(m).GetNonzeroElements()
                out.append(packed)
    result={'atoms':np.asarray(atoms,'f')}
    assert np.isfinite(result['atoms']).all()
    for label,rows in zip(DESCRIPTORS,values):
        codes=np.fromiter((key for x in rows for key in x),dtype='u8')
        number=np.fromiter((v for x in rows for v in x.values()),dtype='i4')
        assert number.min()>=1 and number.max()<65536
        result[label+'_count']=number.astype('u2')
        result[label+'_size']=np.asarray([len(k)for k in rows],'i4')
        result[label+'_index']=codes.astype('u4')if codes.max()<2**32 else codes
    return result
def main():
    import rdkit
    p=LOCATION/'panel.json';doc=file(p)
    check(HERE/'isomer_panels22.py',doc['issuer'])
    axis=read(check(p.with_suffix('.npz'),doc['slots']),'address')['address']
    assert sig(axis)==doc['data']['address']and np.all(np.diff(axis)>0)
    sm=molecules();raw=[sm[i]for i in axis];del sm
    assert max(axis)<W+N
    settings=dict(code=sha(Path(__file__)),bank=WIDE,queries=QUERIES,addresses=sha(p),
          fields=list(DESCRIPTORS),step=STEP,rdkit=rdkit.__version__,input=sig(axis))
    root=LOCATION/'fingerprints';t0=time.time()
    engines=palette();assert len(engines)==len(DESCRIPTORS)
    indices={};width={label:0 for label in DESCRIPTORS}
    for j in range(0,len(axis),STEP):
        path=root/f'c{j:06}.npz'
        tile=raw[j:j+STEP]
        config=dict(start=j,n=len(tile),sha=hashlib.sha256(b'\n'.join(tile)).hexdigest(),parameters=settings)
        m=path.with_suffix('.json')
        if m.exists():
            meta=file(m)
            assert meta['config']==config
            check(path,meta['arrays'])
        else:
            row=describe(tile,engines)
            meta=dict(config=config,dimensions={k:len(row[k+'_count'])for k in DESCRIPTORS})
            npz(path,**row)
            meta['arrays']=sha(path);report(m,meta)
            del row
        for name,length in meta['dimensions'].items():width[name]+=length
        indices[m.name]=sha(m)
        used=memory()
        if j%(STEP*5)==0:log('encoded',j+len(tile),used,round(time.time()-t0,2))
    report(root/'complete.json',dict(config=settings,counts=width,files=indices,atoms=len(axis)))
    log('ready',memory(),len(raw),width,round(time.time()-t0,1))
if __name__=='__main__':main()
