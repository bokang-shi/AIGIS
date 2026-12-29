"""Historical 3D response fields for the six approved kinase studies.

All molecular centring uses the 60,130 previously eligible donors. No panel
observations, measured masks or held study labels enter this computation.
"""
from pathlib import Path
import time,json,os,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'shape'))
from channels22 import check,build,pool,feature,matrix,standardize,DIM
from gather22 import AXES
from examples22 import axes,Q,T,H,LIG,INDEX
from io22 import sha,log,note,save,HOME
OUT=HOME/'results/kinase'
FAST=Path(os.environ['SCR'])/'kinase'
KEYS=['matched','single','permute','shape','moments','joint','residual','redistributed']
def evidence(ev,m,shuffle):
    lane=ev['target'].astype('i4')+T*ev['channel'].astype('i4')
    assert lane.min()>=0 and lane.max()<2*T
    sign=ev['sign'].astype('f')
    eff=.55*ev['dose']+.45*ev['value']
    key=m*2+ev['channel']
    n=np.bincount(key)[key]
    mixed=(n>1)
    delta=eff-(np.bincount(key,weights=eff)[key]-eff)/np.maximum(1,n-1)
    y=np.column_stack((sign,eff,mixed*delta,mixed)).astype('f')
    order=np.argsort(lane,kind='stable')
    src=order
    if shuffle:
        src=np.lexsort((np.random.default_rng(819420).random(len(order)),lane))
        np.testing.assert_array_equal(lane[order],lane[src])
    ptr=np.r_[0,np.cumsum(np.bincount(lane,minlength=2*T))].astype('i4')
    return ptr,np.ascontiguousarray(m[order],'i4'),np.ascontiguousarray(y[src])
def main(tag,name):
    start=time.monotonic()
    out=OUT/name
    out.mkdir(exist_ok=True,parents=True)
    tmp=FAST/name
    tmp.mkdir(exist_ok=True,parents=True)
    lib=build()
    doc,ref,_,_,ev,idx=axes()
    # This pool has two signed lanes. A zero means that the historical
    # measurement is indeterminate, so it enters neither signed lane.
    total=len(idx)
    assert set(ev['sign'])=={-1.,0.,1.}
    valid=np.abs(ev['sign'])==1
    assert total==114796 and valid.sum()==112847
    idx=idx[valid]
    ev={k:v[valid]for k,v in ev.items()}
    log('SIGNED',len(idx),'UNRESOLVED',total-len(idx))
    bank,why,pin=matrix(tag)
    hist=AXES['kinase_history'];test=AXES['kinase_panel']
    assert len(ref)==H and ref.max()<hist[1]-hist[0] and test[1]-test[0]==Q
    rows=np.r_[hist[0]+ref.astype('i8'),np.arange(*test)]
    cfg=dict(source=sha(__file__),ref=INDEX,geometry=pin,ligands=LIG,
        solver=sha(Path(__file__).resolve().parents[1]/'shape/channels22.py'),
        operator=sha(Path(__file__).resolve().parents[1]/'shape/pool22.cpp'))
    manifest={}
    for key in KEYS:
        dest=tmp/(key+'.npz')
        issuer=out/(key+'.json')
        if issuer.exists() and dest.exists():
            j=json.loads(issuer.read_bytes())
            assert j['cfg']==cfg and j['digest']==sha(dest)
            manifest[key]=sha(issuer);continue
        obs=evidence(ev,idx,key=='redistributed')
        chan='shape'if key=='redistributed'else key
        x,ok=feature(bank,why,rows,H,chan)
        assert x.shape[0]==Q+H
        sim=x[H:]@x[:H].T
        query=x[H:]@x[H:].T
        sim=standardize(sim,ok[:H],ok[H:])
        check(lib,obs,np.ascontiguousarray(sim[:2]))
        fields=pool(lib,obs,sim).reshape(Q,2,T,len(DIM))
        fields[~ok[H:]]=0
        assert np.isfinite(fields).all() and np.abs(fields).max()<60000
        digest=save(dest,field=fields.astype('f2'),kernel=query,ok=ok[H:])
        stats=dict(cfg=cfg,digest=digest,kind=key,shape=fields.shape,exposures=total,adjudicated=len(idx),ambiguous=total-len(idx),names=DIM,
                   donors=int(ok[:H].sum()),eligible=int(ok[H:].sum()),elapsed=round(time.monotonic()-start,2))
        manifest[key]=note(issuer,stats)
        log('ISSUED',key,digest,stats['eligible'],stats['elapsed'])
        del x,sim,fields
    log('VERIFIED',note(out/'verified.json',dict(parts=manifest,cfg=cfg)))
if __name__=='__main__':main(*sys.argv[1:])
