"""Independent exact-margin sign assignments within the registered opportunities."""
import gc,os,sys
from types import SimpleNamespace as NS
import numpy as np
import seating_source20 as registry
from seating_source20 import c,ARMS,DRAWS,HOME,CACHE,WEIGHTS,frame,source,fit
FILES=registry.FILES+('seating_fit20.py',)
def provenance(stamp):
    h=c.note(HOME/'registry.json',stamp)
    if h['precedent']!=registry.PROOF or h['basis']!=frame.PIN[-1]or h['drafts']!=DRAWS or h['labels']:
        raise ValueError('training commitment')
    if c.code(registry.FILES)!=h['source']:raise ValueError('historical register')
    return h
def load(h,name):
    a=h['data'][name]
    u=c.read(c.pin(CACHE/(name+'.npz'),a['snapshot']))
    if a['fields']!={k:c.sig(v)for k,v in u.items()}:raise ValueError('training inputs')
    return NS(**u)
def assignment(x,key,slot):
    if slot==0:
        y=x.y.copy()
    elif slot==1:
        g=np.random.default_rng(key)
        original=np.argsort(x.t,kind='stable')
        moved=original[np.lexsort((g.random(len(original)),x.t[original]))]
        c.eq(x.t[original],x.t[moved])
        y=x.y.copy();y[original]=x.y[moved]
    else:
        y,a=frame.swap(x.q,x.block,x.y,key,rounds=10)
        frame.verify(x.q,x.t,x.y,y)
        frame.verify(x.q,x.block,x.y,y)
    def degrees(i):
        old=np.bincount(i,weights=x.y);new=np.bincount(i,weights=y)
        return int(np.sum(old!=new))
    h=dict(seed=int(key),news=c.sig(y),delta=int(np.sum(x.y!=y)),ligands=degrees(x.q),
                        targets=degrees(x.t),groups=degrees(x.block))
    if 0==slot:
        if h['delta']:raise ArithmeticError('unchanged response')
    else:
        if h['delta']<100:raise ArithmeticError('insufficient changes')
    if h['targets']or(slot!=1 and (h['ligands']or h['groups'])):raise ArithmeticError('moment shift')
    if slot>1:h['trace']=a['trace']
    return y,h

def learn(stamp,slot):
    path=WEIGHTS/f'fit{slot:02d}.json'
    if path.exists()or not 0<=slot<DRAWS+2:raise ValueError(slot)
    h=provenance(stamp)
    lib=fit.library();engine=source.Engine(1)
    fixture=fit.fixture(lib,engine)
    report={};result={}
    for number,name in enumerate(ARMS):
        x=load(h,name)
        protocol=fit.design(x)
        c.eq(protocol.protein,x.protein);c.eq(protocol.ligand,x.ligand)
        if len(protocol.rows)!=len(x.q)or not np.all(frame.movable(x.q,x.block,x.y)):
            raise ValueError('changed core')
        value,proof=assignment(x,h['seed']+number*10091+slot*71,slot)
        model=fit.Solve(lib,engine,protocol,x.x)
        b,diagnostic=model.fit(value[protocol.rows])
        if slot==0 and name=='pooled':
            ref=registry.earlier()
            c.eq(x.protein,ref['cycle_donors'])
            err=float(abs(b-ref['interaction']).max())
            if err>2.e-6:raise ArithmeticError(('original fit',err))
            proof['replay']=err
        result[name]=b
        report[name]=dict(opportunity=proof,projection=model.check,solution=diagnostic)
        c.log('SIGN',slot,name,proof['delta'],proof.get('replay'),diagnostic['equations'])
        del model,x
        gc.collect()
    data=c.store(path.with_suffix('.npz'),result,False)
    sealed=c.save(path,dict(source=c.code(FILES),slot=slot,registry=stamp,fixture=fixture,data=data,
                      summary=report,labels=False))
    c.log('CONDITIONED SIGN',slot,sealed)
if __name__=='__main__':
    with c.threadpool_limits(limits=1):learn(sys.argv[1],int(os.environ['SLOT'])-1)
