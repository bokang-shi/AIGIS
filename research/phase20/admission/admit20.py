"""Compact, pinned contracts for the synchronous Independent Prediction experiment."""
from pathlib import Path
import os,sys,json,time,hashlib,gc
from types import SimpleNamespace as NS
import numpy as np
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
REMOTE='XX'in os.environ and 'XIX'in os.environ
if REMOTE:
    XX=Path(os.environ['XX']);OLD=Path(os.environ['XIX'])
    STORE=XX/'results'/'admission';MODEL=XX/'models'/'admission';CACHE=Path(os.environ['SCR'])/'admission'
    LOCAL=OLD/'workstation/independent';FORMER=OLD/'results/independent';OLDIN=OLD/'inputs/independent'
else:
    # Local mode uses explicit directory bindings or the project defaults.
    W=Path(os.environ.get('AIGIS_PRIVATE',Path.home()/'Documents/Ballester-runtime/aigis'))
    XX=W/'phase20_2026-12-28';OLD=W/'phase19_2026-12-26';LOCAL=OLD/'independent';FORMER=LOCAL
    STORE=XX/'admission';MODEL=STORE/'fitted';CACHE=STORE/'temporary';OLDIN=W/'phase18_2026-12-25/fixed'
THREADS=int(os.environ.get('THREADS',1))
START=time.perf_counter()
S=2117;T=2637;N=18324;SIZE=18323
ARMS=('aligned','classifier','displaced')
RELEASE='30cb083b89b81110ec9da333180e726a112e4d8fae1e56ab4da6dfe5b26a547e'
CORE='4fc1001cf0055808968160446a6351056c2d8080069cbd04b7d878f04101fea2'
MASK='b0dc8965efbd65141b7f069bbff4ce776b9f394835fad53150300bd69a3df960'
LIVE='a63e621aca3a88c1942446b82141a90f9c59bb43d27da5aa8bbd6498987ec693'
PATHS='93ce5da82315cc37b3b9225e0a0567c68dd07a8404925437131dcd98408785dc'
PROFILES='7ecaa5ba131c9701b6067ae297c62b9d1ce6720f874f6000047421f12c1f3b18'
SCORE_KEYS=('registered_dominance','registered_dominance_admitted','registered_dominance_native')
def log(*a):
    usage=''
    if REMOTE:
        import resource
        usage=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1)
    print(round(time.perf_counter()-START,2),*a,usage,flush=True)
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def sig(z):return hashlib.sha256(np.ascontiguousarray(z).view('u1')).hexdigest()
def pin(p,h):
    actual=sha(p)
    if actual!=h:raise ValueError(('Mismatched archive',p,actual,h))
    return p
def note(p,h):return json.loads(pin(p,h).read_text('utf8'))
def code(names):return {name:sha(HERE/name)for name in names}
def eq(a,b):np.testing.assert_array_equal(a,b)
def read(p,*keys):
    with np.load(p,allow_pickle=False)as z:return {key:z[key]for key in (keys or z.files)}
def write(p,operation):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+f'.{os.getpid()}.tmp')
    with tmp.open('wb')as f:operation(f)
    digest=sha(tmp)
    if p.exists():pin(p,digest)
    tmp.replace(p)
    return digest
def jsonvalue(a):
    if isinstance(a,np.generic):return a.item()
    if isinstance(a,Path):return a.name
    raise TypeError(type(a))
def save(p,doc):
    raw=json.dumps(doc,default=jsonvalue,sort_keys=True,ensure_ascii=True,indent=1,allow_nan=False)+'\n'
    value=write(p,lambda f:f.write(raw.encode()))
    assert note(p,value)==json.loads(raw)
    return value
def store(p,items,compress=True):
    fn=np.savez_compressed if compress else np.savez
    assert items and all(not np.asarray(y).dtype.hasobject for y in items.values())
    value=write(p,lambda f:fn(f,**items))
    with np.load(p,allow_pickle=False)as z:
        for name,y in items.items():
            a=z[name]
            assert a.shape==np.shape(y) and a.dtype==np.asarray(y).dtype and sig(a)==sig(y)
    return value
def archive(geometry=False):
    if REMOTE:
        folder=OLD/'releases'/RELEASE[:16]
        for line in pin(folder/'SHA256SUMS',RELEASE).read_text().splitlines():
            h,f=line.split('  ',1)
            assert not Path(f).is_absolute() and '..'not in Path(f).parts
            pin(folder/f,h)
        engine=folder/'independent'
        os.environ.update(AIGIS19_HOME=str(FORMER),AIGIS19_INPUT=str(OLDIN),AIGIS19_NOTES=str(OLDIN))
    else:engine=HERE.parents[1]/'phase19_2026-12-26/independent'
    pin(engine/'core19.py',CORE);sys.path.insert(0,str(engine))
    import core19
    assert core19.WORK==FORMER and core19.SRC==engine
    if not geometry:return core19
    if REMOTE:
        # Frozen import computes read-only source paths at import time.
        actual=os.environ['RUN'];os.environ['RUN']=str(OLD)
    try:
        import geometry_fit19 as g
        if REMOTE:assert g.ORDER==LOCAL/'geometry_memory'
    finally:
        if REMOTE:os.environ['RUN']=actual
    return g
def roster(g):
    x,panels=g.roster();q=np.flatnonzero(x['safe'])
    assert len(q)==SIZE and 15874 not in q and np.all(np.diff(x['eligible'])>0)
    assert set(x['fold'][q])==set(range(4))
    return x,panels,q
def anchor():
    a=read(pin(LOCAL/'widereg/live/cpu.npz',LIVE),*SCORE_KEYS)
    for x in a.values():
        assert x.shape==(21856,10)and (np.diff(np.sort(x,axis=1),axis=1)>0).all()
    return a
def registered_training(g,x,k):
    training,y,count=g.ytrain(k,x,np.broadcast_to(x['eligible'],(N,S)))
    assert np.array_equal(training,x['safe']&(x['fold']!=k))
    assert not y[~training].any() and not count[~training].any()
    assert not np.intersect1d(x['groups'][training],x['groups'][x['fold']==k]).size
    return training,y,count
def catalogue(name,q,eligible):
    if not REMOTE:raise RuntimeError('Full classifier catalogues are on CX3.')
    d=note(FORMER/'summary/masked/catalogue_bins.json',MASK)
    assert not d['labels'] and d['setup']['slots']==128 and not d['setup']['dry']
    p=FORMER/'masked/catalogue_bins'/(name+'.npz')
    z=read(pin(p,d['files'][p.name]))
    eq(z['q'],q);eq(z['eligible'],eligible)
    score=z['score'];delta=z['delta'];top=z['top']
    assert score.shape==(len(q),S,2)and delta.shape==(3,S,2)and top.shape==(len(q),128)
    assert np.isfinite(score).all() and np.isfinite(delta).all() and not delta[0].any()
    from scipy.special import log_expit
    for j in range(0,len(q),256):
        sel=slice(j,j+256);a=score[sel]
        eq(np.argsort(-(a[:,:,0]+log_expit(a[:,:,1])),axis=1,kind='stable')[:,:128],top[sel])
    return score,delta,top
def root():
    return STORE/'roster_A'
def cache():
    return CACHE/'roster_A'

