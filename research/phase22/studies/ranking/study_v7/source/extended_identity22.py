"""Extend the structure-only historical exclusion screen to B and W donors.

The approved Phase XIX profiles already exclude all components touching a
query by registered identity, neutral parent or packed Morgan fingerprint.
This extra audit recomputes neutral and exact keys on the representative
structures used for encoding. Assay outcomes are never read by the screen.
The two historical sources retain their original retrospective clock.
"""
import identify22 as identities
from vault import *
from concurrent.futures import ProcessPoolExecutor
import argparse
TABLE='3e6e485978c963a0efa020cc7eefcd9ec1bbd5781a83d73630106dac72ab505b'
MAPPING='2ebda1ffe99d1f97d694d13f05ed4beb4098c236d5ecae39c49d9219c1286986'
BROAD='c9ea52b37eceab4eb9148ddab5195f22ca36b1c7ffc9d926c44c04aa2ebb490d'
PROFILE='7ecaa5ba131c9701b6067ae297c62b9d1ce6720f874f6000047421f12c1f3b18'
DIRECTORY=MID/'independent'
PINS=dict(skeleton='ff905892ea261e44cccb5c5fb82c73ccb8aec605f11f3cb9f3b52e06970e0123',
    widereg='12359e96386f185d66ff4264a499172337eb27984b34aa1fac0e3d374c33fcfa',
    cross_source='7575168070fdd1bd7496629def66033a0c7748d65ad53b43817ccaf82f4e6275')
WHICH=('widereg','cross_source')
W=326711;B=167314;TOTAL=W+B;BASE=658360
EXPAND=OUT/'broad_screen'
def asset(name,target):
    doc=file(check(DIRECTORY/'summary'/name/'packed.json',PINS[name]))
    return check(DIRECTORY/name/target,doc['files'][target])
def identities0():
    return read(check(DIRECTORY/'profiles/identity.npz',identities.CONSENT),'safe','veto','early','groups')
def bank(name):
    key=read(asset(name,'index.npz'),'query','eligible','bank','family','old')
    z=roster()
    eq(key['query'],np.flatnonzero(z['safe']));eq(key['eligible'],z['eligible'])
    assert len(key['bank'])==len(np.unique(key['family']))
    return key
def molecules():
    x=identities0();w,b=[bank(k)for k in WHICH]
    for d in (w,b):
        eq(x['groups'][d['bank']],d['family'])
        assert not x['veto'][d['bank']].any()
    assert len(w['bank'])==W and len(b['bank'])==B
    assert not np.intersect1d(w['family'],b['family']).size
    rows=w['bank']-BASE
    locator=read(check(ROOT/'phase15_2026-12-19/molecular/w_input/observations.npz',MAPPING),'raw')['raw']
    assert len(locator)==743295 and np.all(np.diff(locator)>0)and rows.min()>=0 and rows.max()<len(locator)
    address=locator[rows]
    mapping=np.full(1194570,-1,'i4');mapping[address]=np.arange(W)
    names=[None]*W
    with check(ROOT/'phase13_2026-12-18/competition/outputs/breadth/molecules.tsv',TABLE).open('rb')as stream:
        assert stream.readline().strip()==b'i\tm\tsm'
        for i,line in enumerate(stream):
            k=mapping[i]
            if k<0:continue
            r,_,text=line.rstrip(b'\n\r').split(b'\t')
            assert int(r)==i and text
            names[k]=text
    assert i+1==len(mapping)and all(names)
    c=read(check(DIRECTORY/'cross_source/chemistry.npz',BROAD),'text','ptr','address','family')
    raw=c['text'].tobytes();ptr=c['ptr']
    eq(c['address'],b['bank']);eq(c['family'],b['family'])
    assert len(ptr)==B+1 and ptr[-1]==len(raw)and np.all(np.diff(ptr)>0)
    names.extend(raw[j:k]for j,k in zip(ptr,ptr[1:]))
    assert len(names)==TOTAL and all(names)
    return names
def block(task):
    identities.FOLDER=EXPAND
    return identities.panel(task)
def audit(workers,part,pilot):
    import rdkit
    q=OUT/'identity/cohorts.json'
    original=file(q);same=sha(HERE/'identify22.py')
    assert original['script']==same and rdkit.__version__==original['version']
    sample=read(check(q.with_suffix('.npz'),original['output']))
    rows={k:t[identities.W:]for k,t in sample.items()if k!='resolved'}
    assert sample['resolved'][identities.W:].all()
    del sample
    names=molecules()
    log('assembled',len(names),rdkit.__version__)
    code=dict(raw=PINS,derived=sha(Path(__file__)),screen=same)
    stamp=hashlib.sha256(json.dumps(code,sort_keys=True).encode()).hexdigest()
    tasks=[(k,names[k:k+part],stamp)for k in range(0,TOTAL,part)]
    blocks={}
    if pilot:
        print(block(tasks[0]));return
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=workers)as pool:
        for j,(i,h)in enumerate(pool.map(block,tasks)):
            blocks[str(i)]=h
            if j%8==0:log('identity',j+1,len(tasks),round(time.monotonic()-start,1))
    assembled={k:[]for k in ['resolved',*rows.keys()]}
    for i,h in blocks.items():
        x=read(check(EXPAND/'blocks'/f's{int(i):06d}.npz',h))
        for k in assembled:assembled[k].append(x[k])
    arrays={k:np.concatenate(v)for k,v in assembled.items()}
    assert len(arrays['resolved'])==TOTAL
    keep=arrays['resolved'];extra=~keep.copy();series=np.zeros(TOTAL,bool)
    profile={}
    for k,v in rows.items():
        assert len(v)==FULL
        if k=='murcko':v=v[v!=np.void(bytes(32))]
        hit=keep&np.isin(arrays[k],v)
        profile[k]=[int(hit[:W].sum()),int(hit[W:].sum())]
        if k=='murcko':series|=hit
        else:extra|=hit
    fields=dict(extra=extra,series=extra|series)
    packet=EXPAND/'mask.npz';npz(packet,**fields)
    report(packet.with_suffix('.json'),dict(code=code,aliases=sha(q),mapping=MAPPING,source=TABLE,claim=BROAD,
          software=rdkit.__version__,profiles=profile,omissions=[int(extra[:W].sum()),int(extra[W:].sum())],
          unresolved=int((~keep).sum()),series=int(series.sum()),stamp=stamp,blocks=blocks,packet=sha(packet),
          shape=[W,B],data={k:sig(v)for k,v in fields.items()}))
    log('signed',extra.sum(),series.sum(),round(time.monotonic()-start,2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--part',type=int,default=3200)
    p.add_argument('--pilot',action='store_true')
    args=p.parse_args();audit(args.workers,args.part,args.pilot)
