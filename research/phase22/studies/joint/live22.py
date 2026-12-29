"""Issue crossed peer controls from the full, current posterior contact graph."""
from pathlib import Path
from types import SimpleNamespace as Record
import sys,os,time,json
import lightgbm as lgb
import numpy as np
import crossed22 as c
from io22 import sha,save,note,log,provenance,signed,load
ENGINE='2091d7eb6f254a8a9f11d1e0a02a571722ab65ace7399c3957f2a28c17879332'

def stage():
    root=c.XX/'releases'/ENGINE[:16]
    assert sha(root/'SHA256SUMS')==ENGINE
    for row in (root/'SHA256SUMS').read_text().splitlines():
        d,name=row.split('  ',1)
        assert sha(root/name)==d
    os.environ['SCR']=os.environ['XX_SCR']
    os.environ.update(json.loads((root/'spec.json').read_text())['jAlignment']['extra'])
    sys.path[:0]=[str(root/'joint'),str(root/'engine'),str(root)]
    import signal_transfer20 as s
    assert s.auth.ROOT==c.XX
    return s

def live(series,k,mode):
    s=stage()
    prior=c.BASE/series/str(k)
    stamp=sha(prior/'summary.json')
    meta=signed(prior/'summary.json',stamp)
    assert meta['role']==k and not meta['test_labels_used']
    models={}
    for name,trained in meta['trained'].items():
        if name=='main':continue
        f=c.HOME/'models/joint'/series/str(k)/(name+'.txt')
        assert sha(f)==trained['weights']
        models[name]=(lgb.Booster(model_file=str(f)),trained['columns'])
    z,head,post,proof=s.previous.previous.source('late',k)
    assert z.clear.all()
    t='whole' if mode=='official'else mode
    parts=s.schedule.allocate(t,z.fp,z.raw,z.neutral,z.clear)
    peers=s.api.peers
    cal=peers.Calibrator(s.auth.ROOT/s.api.MODELS,s.api.BINDING,role=k,threads=1)
    pieces=[]
    for group,n in enumerate(parts.sizes):
        r=np.flatnonzero(parts.bucket==group)
        f=Record(fp=z.fp[r],raw=z.raw[r],neutral=z.neutral[r],axis=z.eligible,role=k,
            head={name:y[r]for name,y in head.items()},names=post.names,posterior=post.posterior[r],
            use=z.clear[r],positions=np.arange(len(r)))
        d=peers.controls.direct(f.head,f.names,f.posterior)
        with s.relay.relay.paired.forecasts.geometry(len(r),compiled=t=='whole') as (find,gram):
            context=peers.controls.links.graph(f.fp,f.raw,f.neutral,peers.controls.propose(d['assigned']),
                                               find=find,gram=gram)
        assert len(context.g.reference)==n
        e=peers.descriptors.features(f.fp,d,context)
        contact,amount=peers.shape(e,len(r),cal.estimates(e.traits))
        out=dict(left=r[e.left],right=r[e.right],rank=e.rank,direct=e.traits[:,:8].copy(),
                 main=amount['reports'][e.left,e.rank].astype('f'))
        for arm,(model,cols)in models.items():
            x=np.ascontiguousarray(e.traits[:,cols],dtype='f')
            out[arm]=model.predict(x,num_threads=1).astype('f')
        pieces.append(out)
    v={key:np.concatenate([p[key]for p in pieces]) for key in pieces[0]}
    v.update(q=z.q,bucket=parts.bucket,owner=parts.owner)
    assert np.array_equal(v['bucket'][v['left']],v['bucket'][v['right']])
    diff=None
    if mode=='official':
        former,_=c.sources(series,k,mode)
        diff={key:int((v[key]!=a).sum()) if a.shape==v[key].shape else None for key,a in former.items()}
    path=c.BASE/sys.argv[2]/'contacts'/f'{k}_{mode}.npz'
    packet=save(path,**v)
    mark=note(path.with_suffix('.json'),dict(**provenance(__file__),series=series,parent=stamp,role=k,
                layout=t,edges=len(v['left']),packet=packet,engine=ENGINE,differences=diff,labels=False))
    log('SEALED',k,t,mark,diff)
    return v,mark

if __name__=='__main__':
    c.run(int(os.environ['SLOT']),*sys.argv[1:],supply=live)
