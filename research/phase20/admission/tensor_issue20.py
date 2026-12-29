"""Freeze tensor model estimates and independent lists for one partition."""
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import sys,os,gc
import tensor_estimate20 as v
from tensor_estimate20 import source,solver,c,HOME,CACHE,WEIGHTS,ARMS,REGIMES
FILES=v.FILES+('tensor_issue20.py',)
STEP=512
def parameters(panels,b,x):
    data=dict(mu=x.mu,cholesky=x.low,scale=x.scale,anchors=x.anchors,target=b.donors)
    for key,z in panels.items():
        for name,arr in vars(z).items():data[key+'__'+name]=arr
    return data
def restored(items,arm):
    return NS(**{name:items[arm+'__'+name]for name in ('beta','alpha','scale')})
def project(e,fp,parameters):
    kernel=e.gram(fp,parameters['anchors'])
    from scipy.linalg import solve_triangular
    z=solve_triangular(parameters['cholesky'],kernel.T,lower=True,check_finite=False).T
    return (z-parameters['mu'])/parameters['scale']
def execute(a,b,x,inputs,e,panels,draws,perm,dry=False):
    n=c.SIZE if not dry else 72
    tag=b.tag
    axis=a.s['target']
    held=np.flatnonzero(b.mask)
    k=len(ARMS)
    q=a.s['q'][:n]
    rows=np.array([0,53,1,6,4,6])
    published=parameters(panels,b,x)
    model_path=WEIGHTS/(tag+'.npz')
    if not dry:
        digest=c.store(model_path,published,False)
        saved=c.read(c.pin(model_path,digest))
    else:digest='';saved=published
    fresh=project(e,inputs.fresh[rows],saved)
    err=float(np.max(abs(fresh-x.z[rows])))
    if not err<=1.e-10:raise ArithmeticError('molecule replay')
    restricted=np.empty((k,n,10),'i2')
    full=np.empty((k,n,10),'i2')
    direct=np.empty((n,10),'i2')
    # Held-only scores support restricted controls without opening an assessment mask.
    use=held if b.tag!='all'else np.arange(c.S)
    forecast=np.empty((k,n,len(use)),'f')
    confidence=np.empty((k,n,len(use)),'f2')
    for i,arm in enumerate(ARMS):
        model=panels[arm]
        exact=v.decision(restored(saved,arm),fresh)
        np.testing.assert_allclose(exact,v.decision(model,x.z[rows]),atol=2.e-10,rtol=0.)
        for start in range(0,n,STEP):
            sl=slice(start,min(start+STEP,n))
            values=v.decision(model,x.z[sl])
            scores=values[:,:,0].astype('f')
            full[i,sl]=axis[v.top(scores)]
            term=scores[:,use]
            restricted[i,sl]=axis[use[v.top(term)]]
            forecast[i,sl]=term;confidence[i,sl]=values[:,use,1]
            if arm=='private':direct[sl]=axis[b.donors[v.top(scores[:,b.donors])]]
            if not start:
                ref=axis[np.argsort(-scores[:5],kind='stable')[:,:10]]
                c.eq(full[i,:5],ref)
        c.eq(axis[v.top(exact[:,:,0].astype('f'))],full[i,rows])
        c.eq(axis[use[v.top(exact[:,use,0].astype('f'))]],restricted[i,rows])
        np.testing.assert_allclose(v.decision(restored(saved,arm),fresh[:1]),exact[:1],atol=2.e-10,rtol=0.)
    if not np.isfinite(forecast).all()or not np.isfinite(confidence).all():raise ArithmeticError('forecast')
    data=dict(q=q,held=held,donor=b.donors,eligible=axis,direct=direct,full=full,restricted=restricted,
              test=draws,map=perm)
    if tag!='all':
        data.update(forecast=forecast,sign=confidence)
        depth=''
    elif not dry:
        depth=c.store(CACHE/'all.npz',dict(forecast=forecast,sign=confidence),False)
    else:depth=''
    if dry:return
    p=HOME/(tag+'.npz')
    key=c.store(p,data,False)
    return dict(model=digest,order=key,profile=depth,replay=err,rows=c.sig(q),
               fields={name:c.sig(value)for name,value in data.items()})
def run(tag,trial=False):
    if tag not in REGIMES:raise ValueError(tag)
    path=HOME/(tag+'.json')
    if path.exists()and not trial:
        h=c.note(path,c.sha(path))
        if h['tag']!=tag or h['assessment']or h['files']!=c.code(FILES)or h['pilot']!=v.PILOT:
            raise ValueError('different protocol')
        c.pin(path.with_suffix('.npz'),h['evidence']['order'])
        c.pin(WEIGHTS/(tag+'.npz'),h['evidence']['model'])
        if tag=='all':c.pin(CACHE/'all.npz',h['evidence']['profile'])
        c.log('TENSOR FORECAST',tag,c.sha(path))
        return
    lock=v.registered()
    a=source.setup()
    b=source.select(a,tag)
    if b.report!=lock['roles'][tag]:raise ValueError('changed roster')
    e=source.Engine(c.THREADS)
    c.log('NORMAL EQUATION CHECK',tag,solver.explicit(e))
    inputs=source.molecules(a)
    x=source.kernel(e,a,b,inputs)
    if tag=='family1':
        control=lock['landmark']
        if x.protocol['landmark']!=control['landmark']or x.protocol['represented']!=control['represented']:
            raise ValueError('anchor differences')
        np.testing.assert_allclose(x.scale,control['scale'],rtol=1.e-10)
    panels,perm,draws,record=v.estimate(e,a,b,x,12191+1009*REGIMES.index(tag))
    c.log('TENSOR CHECK',tag,record['permuted'],record['signs'],record['recipient'])
    evidence=execute(a,b,x,inputs,e,panels,draws,perm,trial)
    if trial:
        c.log('TENSOR RELEASE CHECKED',tag)
        return
    mark=c.save(path,dict(files=c.code(FILES),pilot=v.PILOT,tag=tag,assessment=False,registration=b.report,
          projected=x.protocol,audit=record,evidence=evidence,arms=ARMS))
    c.log('TENSOR FORECAST',tag,mark)
if __name__=='__main__':
    select=sys.argv[1:]
    trial=select==['probe']
    if trial:select=['family1']
    if not select or len(set(select))!=len(select):raise ValueError('incorrect assignments')
    slot=int(os.environ.get('SLOT','1'))-1
    if not 0<=slot<len(select):raise ValueError('slot out of range')
    with c.threadpool_limits(c.THREADS,user_api='blas'):run(select[slot],trial)
