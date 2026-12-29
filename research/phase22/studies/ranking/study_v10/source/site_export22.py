"""Build the complete historical-pair catalogue for the portable polar rule.

No recipient roster is used to select the pairs. Historical overlap
exclusions against both development clocks are frozen upstream. All pairs
meeting the count and direction criteria are included, even if no archived
or fresh request ever nominated them.
"""
from portable import polar22 as engine
from isomer_panels22 import corpus,ledger,cell,NS
from identify22 import molecules,WIDE,W as HISTORICAL,QUERIES
from vault import *
from concurrent.futures import ProcessPoolExecutor
DEST=OUT/'portable'
def inventory():
    d=corpus();p=ledger('series')
    a,b=np.divmod(p.cp.address,P)
    cnt=p.cp.table[:,1:3]
    size=cnt.sum(1)
    contrast=np.abs(cnt[:,0]-cnt[:,1])/(size+2.)
    accept=(a<b)&(size>=45)&(np.min(cnt,axis=1)>=10)&(contrast>.05)&(contrast<.86)
    pairs=p.cp.address[accept]
    sample=cnt[accept]
    collected=[];signs=[];ptr=[0];scaffold=[]
    for pair,expected in zip(pairs,sample):
        left,right=divmod(int(pair),P)
        one=slice(*d.ptr[left:left+2]);two=slice(*d.ptr[right:right+2])
        ligand,i,j=np.intersect1d(d.ligand[one],d.ligand[two],return_indices=True,assume_unique=True)
        x=d.y[one][i];y=d.y[two][j]
        use=(x!=y)&d.strict[ligand]
        eq([int((x[use]>0).sum()),int((x[use]<0).sum())],expected)
        members=ligand[use]
        collected.append(d.molecule[members]);signs.append(x[use])
        scaffold.append(d.scaffold[members]);ptr.append(ptr[-1]+len(members))
    ref,ix=np.unique(np.concatenate(collected),return_inverse=True)
    assert np.all((ref>=0)&(ref<HISTORICAL))
    weights=dict(pair=pairs,ptr=np.asarray(ptr,'i4'),rows=ix.ravel().astype('i4'),axis=d.axis,
                 sign=np.concatenate(signs).astype('i1'),group=np.concatenate(scaffold).astype('i4'))
    return NS(address=ref,arrays=weights,ledger=p.digest,bank=d.receipt)
def batch(text):
    from rdkit import rdBase
    with rdBase.BlockLogs():result=[engine.descriptors(s)for s in text]
    return [engine.packed(x)for x in zip(*result)]
def generate(threads):
    import rdkit
    table=inventory()
    mol=molecules()
    raw=[mol[i]for i in table.address];del mol
    log('inventory',len(raw),len(table.arrays['pair']),len(table.arrays['sign']))
    bundles=[]
    with ProcessPoolExecutor(max_workers=threads)as pool:
        for p in pool.map(batch,[raw[i:i+512]for i in range(0,len(raw),512)]):
            bundles.append(p)
    for j,kind in enumerate(engine.CHANNELS):
        row=[b[j]for b in bundles]
        ptr=np.r_[0,np.concatenate([np.diff(u['ptr'])for u in row]).cumsum()].astype('i4')
        table.arrays[kind+'_ptr']=ptr
        for field in ('token','count'):
            table.arrays[kind+'_'+field]=np.concatenate([v[field]for v in row])
    path=DEST/'polar.npz'
    assert not path.exists()
    npz(path,**table.arrays)
    doc=dict(model=sha(path),operator=sha(HERE/'portable/polar22.py'),generator=sha(Path(__file__)),labels=table.ledger,
             historical=table.bank,roster=sig(table.address),ligands=len(raw),library=WIDE,
             rdkit=rdkit.__version__,targets=len(table.arrays['axis']),contrasts=len(table.arrays['sign']),
             pairs=len(table.arrays['pair']),rows={k:sig(a)for k,a in table.arrays.items()})
    report(path.with_suffix('.json'),doc)
    log('packed',path.stat().st_size,sha(path))
def verify():
    from site_operator22 import initial,LOCATION
    from rdkit import rdBase
    path=DEST/'polar.npz';spec=file(path.with_suffix('.json'))
    assert spec['operator']==sha(HERE/'portable/polar22.py')and spec['generator']==sha(Path(__file__))
    model=engine.load(path,spec['model'])
    source,q=initial()
    values=molecules()
    smiles=np.asarray([values[HISTORICAL+i]for i in q],dtype=object)
    mask=np.ones(len(q),bool)
    certificate={}
    folder=LOCATION/'strict/offers'
    m=file(folder/'seal.json')
    for k,z in source.items():
        old=m['orders'][k]
        assert sig(z)==old['start']
        ref=read(check(folder/(k+'.npz'),old['path']),'centred_minor')['centred_minor']^z
        with rdBase.BlockLogs():
            decision=engine.assess(model,z,smiles,mask)
        pred=engine.issue(z,decision)
        changed=np.flatnonzero((pred!=z).any(1))
        log(k,'eligible',decision.eligible.sum(),'changes',len(changed),'agreement',np.mean((ref==pred).all(1)))
        eq(pred,ref)
        # Newly scored molecules in reversed order and with explicit guard.
        subset=np.r_[changed,np.flatnonzero(decision.eligible&~decision.changed)[:180]][::-1]
        enabled=np.ones(len(subset),bool);enabled[1::3]=False
        other=engine.assess(model,z[subset],smiles[subset],enabled)
        actual=engine.issue(z[subset],other)
        expected=np.where(enabled[:,None],ref[subset],z[subset])
        eq(actual,expected)
        assert not other.changed[~enabled].any()
        certificate[k]=dict(accepted=int(decision.eligible.sum()),changed=len(changed),incoming=sig(z),
             forecast=sig(pred),expected=old['orders']['centred_minor'],check=sig(actual),
             subset=len(subset),vetoed=int((~enabled).sum()),margin=sig(decision.margin),domain=sig(decision.similarity))
        assert certificate[k]['forecast']==certificate[k]['expected']
    report(DEST/'polar_replay.json',dict(model=spec['model'],operator=spec['operator'],input=QUERIES,replay=sha(Path(__file__)),
           reference=sha(folder/'seal.json'),q=sig(q),members=len(q),verified=certificate))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');p.add_argument('--threads',type=int,default=4)
    a=p.parse_args()
    if not a.verify:generate(a.threads)
    verify()
