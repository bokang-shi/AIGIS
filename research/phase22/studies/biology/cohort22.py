"""Role-safe inputs to the receptor graph intervention on the original axis."""
from pathlib import Path
from types import SimpleNamespace as Box
import sys,os,json,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'native'))
from io22 import sha,save,signed,load,note,log,HOME,SCR,THREADS
PREVIOUS=Path(os.environ['XX'])
FAST=SCR.parent/'attribution'
BASE=HOME/'results/attribution'
MODELS=HOME/'models/attribution'
RELEASE='cab2f662fa0208a5fd78cc1cecc2b583b605ae6eb18b8b66e7aee36d1a67be7a'
TEMPLATE='ccd87a48f2f0fb136ca0680925e5f845f31a906458bd5f38b4799c5595fc732b'
CACHE='36660eb5bc5d8fd0a7584ce8089bb105f83ba491cc98e1aa3071fa444f2ccb10'
PINS=('e8ccc43365b0d5a70da27e35941be5029f164e6d718689d65ce630ba9568a881',
      '4dcefa0c9d1784735d1a40926c41c83cc276d223b6b2b3e676f5e02626db8d3e',
      'eed363818a0e77b7cb30c40ea5be0261a1d030e45faad76760d9fb0dc6c3c7d6',
      '843c2ce17c16c3cf7cfe80b0c76f5e3fe2d20d38da9b1065be1c5028ee732b61')
T=2117
N=18323
PLAN=Path(__file__).with_name('PROTOCOL.md')
def package():
    v=PREVIOUS/'releases'/RELEASE[:16]
    assert sha(v/'SHA256SUMS')==RELEASE
    for line in (v/'SHA256SUMS').read_text().splitlines():
        h,f=line.split('  ',1)
        assert (v/f).resolve().is_relative_to(v.resolve())and sha(v/f)==h
    os.environ['SCR']=os.environ['XX_SCR']
    sys.path.insert(0,str(v/'admission'))
    import dual_train20 as old
    assert Path(old.__file__)==v/'admission/dual_train20.py'and sha(old.__file__)==TEMPLATE
    assert old.c.REMOTE and old.c.S==T
    return old
def precedent(p,k):
    src,weights=p.packet(k)
    m=signed(src,PINS[k])
    assert m['setup']['role']==k and m['setup']['held_labels']==0
    assert m['setup']['input']==CACHE
    return m
def approved(p,z,k):
    engine=p.c.archive()
    x,_,q=p.c.roster(engine)
    for a,b in [(z['q'],q),(z['eligible'],x['eligible']),(z['fold'],x['fold'][q])]:p.c.eq(a,b)
    assert len(q)==N and 15874 not in q
    train,y,_=p.c.registered_training(engine,x,k)
    v=Box(g=x['groups'][q],train=train[q],labels=y[q],scores=z,fold=z['fold'])
    ix,t,obs,weights,proof=p.arc.train_rows(v,k,False)
    assert precedent(p,k)['sample']==proof
    held=np.flatnonzero(~v.train)
    assert not v.labels[held].any()and (v.fold[held]==k).all()and np.all(v.train[ix])
    assert not np.intersect1d(v.g[ix],v.g[held]).size
    return ix,t,obs,weights,held,proof
def plus(base,arm,chem):
    # Same column order as the signed two-sided kernel. Inputs have
    # already passed through the original half-precision round trip.
    a=arm.astype('f');r=chem.astype('f')
    assert a.shape[-1]==10 and r.shape[-1]==6 and base.shape[-1]==83
    v=base[...,81]-base[...,82]
    numerator=r[...,2]-r[...,3]
    vote=a[...,2]-a[...,3]
    contrast=np.stack((v,numerator,vote,v-numerator,base[...,66]-base[...,67]-vote),axis=-1)
    return np.concatenate([a[...,[0,1,6,7,8,9]],r[...,:2],a[...,[2,3]],r[...,[2,3]],contrast],axis=-1,dtype='f')
def project(p,kernel,data):
    gp=p.w.project(kernel,data)
    # Six signed witness columns, six local chemistry columns and four
    # diagnostics. The recipient is removed from the set of speakers.
    a=np.concatenate([gp[:,:,:6],gp[:,:,12:]],axis=-1).astype('f2')
    h=gp[:,:,6:12].astype('f2')
    assert np.isfinite(a).all() and np.isfinite(h).all()
    return a,h
def inputs(data,sl):
    return Box(d=data['donors'][sl],noise=data['noise'][sl],direct=data['raw'][sl],
            prior=data['priority'][sl],drop=data['drop'][sl],row=np.arange(len(data['donors'][sl]))[:,None])
