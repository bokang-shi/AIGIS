"""Export nested development role matrices for the Phase XXII Independent experiments.

Training molecules have two group omissions. Held molecular features use the
same three omitted-pair supports as the signed kernel worker. The controls
enforce that production feature generation reproduces the issued scores.
"""
import os,sys,hashlib,time,json,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
ENV=os.environ
ROOT=Path(ENV['XXII'])
OUT=ROOT/'results'/'native'/ENV['UNIT']
DATA=Path(ENV['EPHEMERAL'])/('aigis-'+ENV['USER'])/'phase22-20261229'/'native'/ENV['UNIT']
ENV['SCR']=ENV['XX_SCR']
BASE=Path(ENV['XX'])
TRAIN='c5c553cc8577377653cda73cf3085a2d371115aadbaec4d2ff24c63d4945afd9'
LIVE='0fc05e2e67295671d1ee3cc8b73b37f8e86c33ed2736938f9300b17adff8c40e'
SUPPORT='nKernelA/5643fff70b5fe242/frozen'
PIN='86e758037cf24e0ee38fda2845f8dc86daf61cb57b1fd3f9e751ac85d18b4f0c'
WORKER='nDualFit/c5c553cc85773776/frozen'
BIND='f7682e62743da1ddb4e53b0ece67d33725169ec45b8fd8a99556349a8acdd578'
SIGN='nDualIssue/0fc05e2e67295671/frozen'
STAMP='27331c99b87ba94c4eb9429d1f2468c582a3accf3a83046076e35db3fc54bc9c'
def digest(p):
    with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def mount(pin):
    p=BASE/'releases'/pin[:16]
    h=p/'SHA256SUMS'
    assert digest(h)==pin
    for line in h.read_text().splitlines():
        checksum,name=line.split('  ',1)
        f=(p/name).resolve()
        assert f.is_relative_to(p.resolve()) and digest(f)==checksum
    sys.path.insert(0,str(p/'native'))
def save(path,**values):
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb')as out:np.savez(out,**values)
    tmp.replace(path)
    return digest(path)
def bake(k):
    start=time.monotonic()
    mount(LIVE);mount(TRAIN)
    import chemical_train20 as fit
    import chemical_issue20 as serve
    from chemical_train20 import io,sha,sig,core,s
    assert io.TMP.is_relative_to(Path(ENV['XX_SCR']))
    threads=int(ENV['THREADS'])//4
    target=OUT/f'fold{k}.json'
    home=DATA/str(k)
    home.mkdir(parents=True,exist_ok=True)
    if target.exists():
        existing=json.loads(target.read_text())
        assert existing['code']==digest(__file__) and all(digest(home/n)==h for n,h in existing['files'].items())
        return existing
    previous=io.note(io.HOME/SIGN/'summary.json',STAMP)
    assert previous['training']==BIND and not previous['legacy']
    rec,pack=fit.roles(SUPPORT,PIN)
    records,x=io.source()
    train,test=records.roles.permission(x,(k,))
    labels=records.roles.outcomes(x,train)
    q=np.flatnonzero(train)
    axis=np.flatnonzero(x.ok)
    assert len(q)+len(test)==18323 and len(axis)==2117
    reg=io.note(io.HOME/fit.BLOCKS/'summary.json',fit.REFERENCE)
    hashes={}
    tr_ids=np.empty((len(q),112),'i2')
    features=np.empty((len(q),112,213),'f2')
    done=np.zeros(len(q),bool)
    rows=[]
    with threadpool_limits(1,user_api='blas'),threadpool_limits(threads,user_api='openmp'):
        for g in range(4):
            if k==g:continue
            who,basic,static,pairs,ids,meta=fit.prepare(SUPPORT,rec,pack,k,g,x,records,reg)
            ix=np.searchsorted(q,who)
            np.testing.assert_array_equal(q[ix],who)
            assert not done[ix].any()and (x.fold[who]==g).all() and not np.isin(x.group[who],x.group[test]).any()
            done[ix]=True
            sel=core.coordinates('assigned')
            tr_ids[ix]=ids[:,sel]
            for lo in range(0,len(who),256):
                batch=slice(lo,lo+256)
                features[ix[batch]]=core.design(basic[batch][:,sel],static[batch][:,sel],pairs[batch][:,sel],'assigned')
            rows.append(meta)
            del basic,static,pairs
            print('nested',k,g,len(ix),round(time.monotonic()-start,1),flush=True)
    assert done.all()and np.isfinite(features).all()
    y=np.take_along_axis(labels,tr_ids,axis=1)
    size=np.maximum(1,(labels>0).sum(1))
    hist=io.note(io.HOME/fit.BASE_MODEL/'manifest.json',fit.BASE_HASH)
    ref=io.note(io.HOME/fit.BASE_MODEL/f'group{k}'/'receipt.json',hist['fitted'][str(k)]['receipt'])
    assert sig(y[:,:s.WIDTH])==ref['training']['labels'] and sig(size)==ref['training']['denominator']
    hashes['train.npz']=save(home/'train.npz',q=q,ids=tr_ids,x=features,y=y,size=size,
                         fold=x.fold[q],group=x.group[q],axis=axis,fp=x.fp[q],labels=labels)
    del features,labels
    batches=[]
    original=core.design
    def observe(base,static,supervised,arm):
        design=original(base,static,supervised,arm)
        if arm=='assigned':
            batches.append(design.copy())
        return design
    core.design=observe
    try:
        _,qt,axis_test,r,metadata=serve.unit((WORKER,BIND,k,threads))
    finally:
        core.design=original
    np.testing.assert_array_equal(axis_test,axis)
    np.testing.assert_array_equal(test,qt)
    ids=r.offers['assigned'];margins=r.logits['assigned']
    assert len(batches)>0
    xx=np.concatenate(batches)
    assert xx.shape==(len(test),112,213) and np.isfinite(xx).all()
    packet=io.HOME/SIGN/'scores.npz'
    assert sha(packet)==previous['scores']
    with np.load(packet)as ref:
        ix=np.searchsorted(ref['q'],qt)
        np.testing.assert_array_equal(ref['q'][ix],qt)
        np.testing.assert_array_equal(ref['candidates'][ix,:112],ids)
        np.testing.assert_array_equal(ref['assigned'][ix],margins)
    j=np.searchsorted(axis,ids)
    np.testing.assert_array_equal(axis[j],ids)
    hashes['issue.npz']=save(home/'issue.npz',q=qt,group=x.group[test],axis=axis,x=xx,ids=j.astype('i2'),fp=x.fp[test],base=margins)
    print('sealed',k,hashes,flush=True)
    note=dict(k=k,files=hashes,roles=rows,live=metadata,code=digest(__file__),ref=STAMP,fit=BIND,train=len(q),
              issued=len(test),test_labels=False,elapsed=round(time.monotonic()-start,2))
    tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(note,sort_keys=True,indent=1)+'\n');tmp.replace(target)
    return note
if __name__=='__main__':
    assert __debug__ and ENV['CUDA_VISIBLE_DEVICES']=='-1'
    OUT.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'))as pool:
        notes=list(pool.map(bake,range(4)))
    assert sum(row['issued'] for row in notes)==18323
    hashes=[digest(OUT/f'fold{k}.json')for k in range(4)]
    summary=dict(folds=hashes,source=digest(__file__),unit=ENV['UNIT'],job=ENV['PBS_JOBID'],reference=STAMP)
    with (OUT/'summary.json').open('x')as out:json.dump(summary,out,indent=2)
    print('Nested frames',digest(OUT/'summary.json'))
