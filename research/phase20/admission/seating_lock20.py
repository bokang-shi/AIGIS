"""Keep the complete design constant, exchange one historical subset only."""
import os,sys,gc
from types import SimpleNamespace as NS
import numpy as np
import seating_basis20 as frozen
from seating_basis20 import c,HOME,WEIGHTS,CACHE,base,source,registry,DRAWS
from seating_fit20 import frame,fit
FILES=frozen.FILES+('SEATING_LOCK.md','seating_lock20.py')
ARMS=('document','loose','outside')
OUT=WEIGHTS/'partial'
RELEASE='3983f9a730ea69963a993efc4f7855da5721104f4ae8a392d72545ff41598e80'

def design(slot):
    h=c.note(HOME/'release.json',RELEASE)
    if h['source']!=c.code(frozen.FILES)or h['labels']:raise ValueError('release')
    previous=base.provenance(h['registered'])
    whole=base.load(previous,'pooled');p=base.load(previous,'document')
    def compound(x):return x.q.astype('i8')*c.S+x.t
    total=compound(whole);key=compound(p)
    inside=np.searchsorted(total,key)
    c.eq(total[inside],key)
    c.eq(whole.y[inside],p.y)
    if len(whole.y)!=172967 or len(inside)!=44348:raise ArithmeticError('support')
    report={}
    responses={name:whole.y.copy()for name in ARMS}
    old=h['scores']['document'+str(slot)]
    v,trace=base.assignment(p,old['seed'],slot)
    if trace['news']!=old['news']:raise ArithmeticError('earlier assignment not reproduced')
    responses['document'][inside]=v
    lo,info=frame.swap(p.q,p.t,p.y,641113+slot*7919,rounds=10)
    responses['loose'][inside]=lo
    if not np.all(frame.movable(p.q,p.t,p.y)):raise ArithmeticError('less restrictive margins')
    outside=np.setdiff1d(np.arange(len(total)),inside)
    movable=frame.movable(whole.q[outside],whole.t[outside],whole.y[outside])
    a=outside[movable]
    if len(a)<1000:raise ValueError('insufficient complement')
    other,details=frame.swap(whole.q[a],whole.t[a],whole.y[a],251101+slot*4859,rounds=10)
    responses['outside'][a]=other
    official=np.bincount(p.block,weights=p.y)
    for name,y in responses.items():
        frame.verify(whole.q,whole.t,whole.y,y)
        movement=int(np.sum(y!=whole.y))
        group=int(np.sum(official!=np.bincount(p.block,weights=y[inside])))
        if name!='loose'and group:raise ArithmeticError('changed document margins')
        if name=='outside':c.eq(y[inside],whole.y[inside])
        else:c.eq(y[outside],whole.y[outside])
        if movement==0:raise ArithmeticError('no variation')
        report[name]=dict(count=movement,signature=c.sig(y),changed_document_target=group,
             range=len(a)if name=='outside'else len(inside))
    return whole,responses,report

def run(slot):
    if not 2<=slot<2+DRAWS:raise ValueError(slot)
    path=OUT/f'control{slot:02d}.json'
    if path.exists():raise FileExistsError(path)
    x,y,test=design(slot)
    s=fit.design(x)
    c.eq(s.protein,x.protein);c.eq(s.ligand,x.ligand)
    engine=source.Engine(1);code=fit.library()
    probe=fit.fixture(code,engine)
    model=fit.Solve(code,engine,s,x.x)
    matrix={};results={}
    for name in ARMS:
        w,stats=model.fit(y[name][s.rows])
        matrix[name]=w
        results[name]=stats
    err=None
    if slot==2:
        ref=c.read(c.pin(WEIGHTS/'responses.npz',c.note(HOME/'release.json',RELEASE)['parameters']),
                   'pooled_weight')['pooled_weight']
        z=y['document']+y['outside']-x.y
        frame.verify(x.q,x.t,x.y,z)
        w,check=model.fit(z[s.rows])
        err=float(abs(w-(matrix['document']+matrix['outside']-ref)).max())
        if err>6.e-6:raise ArithmeticError(('linearity',err))
    packet=c.store(path.with_suffix('.npz'),matrix,False)
    stamp=c.save(path,dict(source=c.code(FILES),release=RELEASE,changes=test,solve=results,slot=slot,
                superposition=err,fixture=probe,packet=packet,outcomes=False))
    c.log('FIXED SET',slot,stamp,err)
if __name__=='__main__':
    with c.threadpool_limits(limits=1):run(int(os.environ['SLOT'])+1)
