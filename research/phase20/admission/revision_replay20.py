"""Reuse the immutable Independent research adapter for a changed upstream version."""
from pathlib import Path
from types import SimpleNamespace as NS
import os,sys,hashlib
import numpy as np
import torch

PIN='c66018975b233c5b0853ebdd93b94dc3f968d32d0cbb8054d8a9495ee3b2c148'
def api():
    source=Path(os.environ['XX'])/'releases'/PIN[:16]
    def verify(path,expected):
        with path.open('rb')as f:got=hashlib.file_digest(f,'sha256').hexdigest()
        if got!=expected:raise ValueError('operator component changed')
    receipt=source/'SHA256SUMS'
    verify(receipt,PIN)
    for row in receipt.read_text().splitlines():
        key,rel=row.split('  ',1)
        item=(source/rel).resolve()
        if not item.is_relative_to(source.resolve()):raise ValueError('service package path')
        verify(item,key)
    sys.path[:0]=[str(source/'admission'),str(source/'independent'),str(source)]
    import admission20 as exposed
    import admit20 as c
    assert Path(exposed.__file__).resolve().parent==(source/'admission').resolve()
    return c,exposed
c,service=api()
TESTS=[('nEShortH','2dc49f87d30f78b3','343704.pbs-8','83113db2ee7e79aee8d758a3e5dc53b49fb586909b09ffa843fcce5d6dd1e308'),
       ('nEShortP','2dc49f87d30f78b3','343705.pbs-8','ffb3b147b5e268a6af3c549921219078671f3d16aaefce370a9c38dc4acfd68b')]
KEYS=('initial','reporting','consensus','combined','use')
HOME=c.STORE/'revised_service_A'
def fetch(data,technical):
    who,release,job,key=data
    base=c.XX/'results/native'/who/release/job
    item=c.note(base/'summary.json',key)
    assert item['limited']==technical and item['approved']==4581 and item['variant']=='expert448'
    if technical:assert item['mode']=='grouped-technical-only'
    assert item['policy']in ('historical','prior')
    src=c.read(c.pin(base/'issued.npz',item['issued']),'q','native','fp','blocked',
           'registered__entry','registered__utility','order__registered_dominance')
    feat=c.read(c.pin(base/'features.npz',item['features']),'q','native','names','x')
    c.eq(src['q'],feat['q']);c.eq(src['native'],feat['native'])
    assert len(np.unique(src['q']))==len(src['q'])==(326 if technical else 4581)
    assert 15874 not in src['q']and not np.any(src['blocked'])
    assert feat['x'].shape==(len(src['q']),72,204)
    return item,src,feat
def replay(model,data,technical=True):
    h,x,a=fetch(data,technical)
    n=len(x['q'])
    def call(ix,batch,role,blocked=()):
        current=x['order__registered_dominance'][ix]
        incoming={'registered_dominance':current.copy()}
        obj=NS(fp=x['fp'][ix],blocked=x['blocked'][ix].copy(),native=x['native'][ix],
              names=a['names'],x=a['x'][ix],components={'registered':(
              x['registered__entry'][ix],x['registered__utility'][ix])})
        if blocked:obj.blocked[list(blocked)]=True
        out=model.predict(obj,incoming,role=role,batch=batch)
        c.eq(incoming['registered_dominance'],current);c.eq(out.initial,current)
        for key in KEYS[:-1]:
            y=getattr(out,key)
            assert y.shape==current.shape and np.all(np.diff(np.sort(y),axis=1)>0)
            c.eq(y[~out.use],current[~out.use])
            c.eq(y[obj.blocked],current[obj.blocked])
        c.eq(out.reporting[:,:3],current[:,:3])
        return out
    payload={'q':x['q']}
    reports={}
    for role in ((0,'mean')if technical else (0,)):
        base=call(np.arange(n),32,role)
        idx=np.r_[np.linspace(n-1,0,41,dtype=int),0,9,0]
        perm=call(idx,7,role)
        first=call(idx[:1],1,role)
        stopped=call(idx[:7],3,role,(0,2,5))
        closed=call(idx[:2],2,role,(0,1))
        assert not stopped.use[[0,2,5]].any()and not closed.use.any()
        for key in KEYS:
            z=getattr(base,key)
            c.eq(z[idx],getattr(perm,key));c.eq(z[idx[:1]],getattr(first,key))
            use=np.array([1,3,4,6]);c.eq(z[idx[use]],getattr(stopped,key)[use])
            if role==0:payload[h['policy']+'__'+key]=z
        changed={}
        for name in KEYS[:-1]:
            trial=getattr(base,name);orig=base.initial
            changed[name]=dict(orders=int(np.any(trial!=orig,axis=1).sum()),
                leaders=int((trial[:,0]!=orig[:,0]).sum()),sha=c.sig(trial),
                membership=int(np.any(np.sort(trial)!=np.sort(orig),axis=1).sum()))
        reports[str(role)]=dict(count=n,admitted=int(base.use.sum()),changes=changed)
        c.log('RENEWED OPERATOR',h['policy'],role,n,changed)
    return payload,dict(tests=reports,source=data,features=h['features'],issuance=h['issued'],policy=h['policy'])
def run(fixtures,technical):
    path=HOME/('engineering'if technical else 'eligible')
    if (path/'replay.json').exists():raise FileExistsError('replayed')
    model=service.Session(threads=c.THREADS)
    archive={};logs=[]
    for config in fixtures:
        values,summary=replay(model,config,technical)
        if 'q'in archive:c.eq(archive['q'],values['q'])
        archive.update(values)
        logs.append(summary)
    assert len(set(z['features']for z in logs))==1
    table=c.store(path/'replay.npz',archive)
    receipt=c.save(path/'replay.json',dict(operator=PIN,records=logs,source=c.sha(__file__),
                   labels=False,technical=technical,scores=table,terms={k:c.sig(v)for k,v in archive.items()}))
    c.log('RENEWED REPLAY',receipt,table)
if __name__=='__main__':
    torch.set_num_threads(c.THREADS);torch.set_num_interop_threads(1)
    with c.threadpool_limits(limits=1,user_api='blas'):
        run(TESTS,True)

