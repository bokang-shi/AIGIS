"""Shared input validation and cohort logic for Phase XX crossed experiments."""
from pathlib import Path
import json, hashlib, sys, os, time, csv
import numpy as np
from reference19 import SEEDS, ROOT, D, X, pack, sha, save, get, array, table
from threadpoolctl import threadpool_limits
from score20 import evaluate
from concurrent.futures import ProcessPoolExecutor

RUN=Path(os.environ["XX"])/"crossed"
SCR=Path(os.environ["SCR"])/"crossed"
FILES={"bindingdb":"2ada06085a4f79cc53df7ae4d020eea225ce48fc72db7ec06b8a7db09a55b0d2",
       "biosnap":"b5f8043e09c7a9270ec0fd455ea22a91922a1f103bb50f4a1b150341dc41915b"}
THREADS=int(os.environ.get("THREADS","1"))

def write(p,doc):
    p.parent.mkdir(parents=True,exist_ok=True)
    h=p.with_suffix(".tmp"+str(os.getpid()))
    h.write_text(json.dumps(doc,sort_keys=True,indent=1,allow_nan=False)+"\n")
    h.replace(p)

def digest(v):
    return hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()

def log(*args):
    print(time.strftime("%FT%TZ",time.gmtime()),*args,flush=True)

def prior(tag):
    root=X/'workstation/results/crossed/nearby01/report'/tag
    f=root/'verified.json'
    assert sha(f)==FILES[tag]
    p=root/'forecasts.npz'
    assert sha(p)==get(f)['files'][p.name]
    return array(p)

def views(tag,keys=None):
    receipt=RUN/'axes_a'/(tag+'.json')
    meta=get(receipt)
    loaded={}
    for k,info in meta['arrays'].items():
        if keys is not None and k not in keys:
            continue
        p=SCR/'axes_a'/tag/(k+'.npy')
        assert sha(p)==info['sha256']
        loaded[k]=np.load(p,mmap_mode='r',allow_pickle=False)
        assert list(loaded[k].shape)==info["shape"]
    if keys is not None:assert set(keys)==set(loaded)
    return loaded,sha(receipt)

def cut(fold,c):
    return np.flatnonzero((fold//4!=c//4)&(fold%4!=c%4)),np.flatnonzero(fold==c)

def disjoint(z,i,j):
    assert len(i)>0 and len(j)>0
    for k in ('drug','t','dc','tc'):
        assert not np.intersect1d(z[k][i],z[k][j]).size,k

def partition(tag,sd,v):
    z=pack(tag,sd)
    np.testing.assert_array_equal(z['fold'],v['fold'+str(sd)])
    return z,dict(zip(v['names'].tolist(),v[str(sd)].T,strict=True))

def prepare(tag):
    v=prior(tag)
    data={sd:partition(tag,sd,v)for sd in SEEDS}
    assert {len(z['y'])for z,_ in data.values()}=={14928 if tag=='bindingdb'else 9766}
    return data

def row_normalise(x):
    return x/np.linalg.norm(x,axis=1,keepdims=True).clip(1e-8)

def centre(x,reference):
    u=x[:,reference].mean(1)
    m=u[reference].mean()
    return (x-u[:,None]-u[None,:]+m)/max(1e-6,float(np.diag(x)[reference].mean()-m))

def proteins(a,ref,align=True,signal=("domain","pathway","molecular","cavity","placebo")):
    def aligned(k):
        r=a[k][:,ref].astype("f")
        x=row_normalise(r-r[ref].mean(0))
        return centre(x@x.T,ref)
    def available(k):
        x=a["bio_"+k]
        mask=np.diag(x)>1.e-6
        observed=ref[mask[ref]]
        assert len(observed)>10
        return centre(x,observed)*mask[:,None]*mask[None,:]
    g={k:available(k)for k in signal}
    if align:
        g["align"]=sum(aligned(k) for k in ALIGN)/len(ALIGN)
    return g

ALIGN=['prot_local','pair_tr','pair_quad','pair_position','pair_curvature']
BASIC=ALIGN+['bio_'+k for k in ('domain','pathway','molecular','cavity','placebo')]

def fields(g):
    a=g['align']
    functional=(g['molecular']+g['domain']+g['pathway'])/3
    return {k:.58*a+.42*x for k,x in [('function',functional),('cavity',g['cavity']),('control',g['placebo'])]}

def sign_report(tag,folder,data,primary,design,models,control=()):
    out=folder/'report'/tag
    out.mkdir(parents=True,exist_ok=True)
    names=list(data[SEEDS[0]][1])
    files=evaluate(tag,data,out,'phase20',['midpoint','reference',*control],names)
    with (out/'summary.tsv').open()as f:r={x['method']:x for x in csv.DictReader(f,delimiter='\t')}
    assert abs(float(r['midpoint']['auroc'])-(.693958 if tag=='bindingdb'else .840591))<1e-6
    cols=['auroc','ap','within_drug','within_protein']
    for k in names:
        log(tag,k,' '.join('%.6f'%float(r[k][k0])for k0 in cols))
    info=dict(tag=tag,files=files,protocol=design,primary=primary,models=models,archive=FILES[tag],
              code={f:sha(ROOT/f)for f in ['base20.py','score20.py','cluster19.py','coldmetric.py','reference19.py']},
              job=os.getenv('PBS_JOBID'),readout='Panel outcomes accessed only after assembling all predictions.')
    write(out/'verified.json',info)
    log('VERIFIED',sha(out/'verified.json'))
