"""Fit cycle-only and incidence-only interaction models on each historical role."""
import sys,os,time,gc
import numpy as np
import cycle_solver20 as fit
from cycle_solver20 import frame,c,source,roster
from cycle_source20 import HOME,CACHE,WEIGHTS,REGIMES,retained
from types import SimpleNamespace as NS
ROSTER='7fe4879030686c19bf806fa88d2f0a2d96cac81ba6e21d0646d6527aeecd7a0b'
FILES=fit.FILES+('cycle_train20.py',)
def registered():
    manifest=c.note(HOME/'cohorts.json',ROSTER)
    if manifest['code']!=c.code(roster.FILES)or manifest['outcomes']or manifest['upstream']!=frame.PIN:
        raise ValueError('changed assignments')
    test=frame.fixture()
    if test!=manifest['check']:raise ArithmeticError('marginal fixture')
    return manifest['exam']
def molecular(engine,history,b,params,idx):
    _,loc=np.unique(b.alias,return_index=True)
    c.eq(np.unique(b.alias),np.arange(len(loc)))
    choose=b.ligands[loc[idx]]
    raw=np.empty((len(idx),source.N),'d')
    for j in range(0,len(choose),4096):
        sl=slice(j,j+4096)
        raw[sl]=retained.project(engine,np.ascontiguousarray(history[choose[sl]]),params)
    if not np.isfinite(raw).all():raise ArithmeticError('nonfinite ligand map')
    return raw
def record(context,tag):
    h=registered()[tag]
    b,prior=frame.roles(context,tag)
    m=frame.collapse(b);active=frame.core(m)
    if not (h['raw']==m.report and h['source']==b.report and h['all']==frame.statistics(m) and
            h['movable']==frame.statistics(active)):raise ArithmeticError('historical intersection changed')
    params=c.read(c.pin(retained.WEIGHTS/(tag+'.npz'),prior['evidence']['model']))
    c.eq(b.donors,params['target'])
    return NS(b=b,full=m,active=active,h=h,prior=prior,params=params)
def sign_controls(z):
    m=z.active
    seed=z.h['seed']
    first,trace=frame.swap(m.q,m.t,m.y,seed,rounds=2)
    if trace!=z.h['perm']:raise ArithmeticError('circulation mismatch')
    values={'interaction':m.y}
    proof={}
    for key,offset in [('swap1',411),('swap2',71)]:
        r,p=frame.swap(m.q,m.t,m.y,seed+offset,rounds=10)
        values[key]=r;proof[key]=p
    g=np.random.default_rng(seed+28291)
    old=np.argsort(m.t,kind='stable')
    new=old[np.lexsort((g.random(len(old)),m.t[old]))]
    c.eq(m.t[old],m.t[new])
    r=m.y.copy();r[old]=m.y[new]
    previous=frame.margins(m.q,m.t,m.y);present=frame.margins(m.q,m.t,r)
    c.eq(previous[1],present[1])
    values['protein_swap']=r
    proof['protein_swap']=dict(delta=int((r!=m.y).sum()),changed_rows=int((previous[0]!=present[0]).sum()))
    if len(set(c.sig(v)for v in values.values()))!=len(values):raise ValueError('identical controls')
    return values,proof
def train(engine,program,context,packet):
    history=source.molecules(context).earlier
    coefficients={};audit={}
    controls,proof=sign_controls(packet)
    for name,m in [('cycle',packet.active),('all',packet.full)]:
        s=fit.design(m)
        x=molecular(engine,history,packet.b,packet.params,s.ligand)
        problem=fit.Solve(program,engine,s,x)
        c.log('PROFILE',packet.b.tag,name,len(s.y),len(s.ligand),len(s.protein),problem.check['dimension'])
        audit[name]=dict(projector=problem.check,keys=frame.digest(s.q,s.t,s.y),
                ligand=c.sig(s.ligand),protein=c.sig(s.protein),observations=len(s.q))
        coefficients[name+'_donors']=s.protein
        coefficients[name+'_count']=s.tn
        coefficients[name+'_active']=np.bincount(s.t,weights=s.y,minlength=len(s.protein))
        for key,lab in (controls.items()if name=='cycle'else [('incidence',m.y)]):
            estimate,diagnostic=problem.fit(lab[s.rows])
            diagnostic.update(norm=fit.solver.norm(estimate))
            audit[key]=diagnostic
            coefficients[key]=estimate
            c.log('INTERACTION FIT',packet.b.tag,key,diagnostic)
        del problem,x;gc.collect()
    return coefficients,dict(evidence=audit,controls=proof)
def execute(tag,probe=False):
    if tag not in REGIMES:raise ValueError('tag')
    path=WEIGHTS/(tag+'.json')
    if path.exists()and not probe:raise FileExistsError(path)
    engine=source.Engine(c.THREADS);program=fit.library()
    fixture=fit.fixture(program,engine);c.log('CYCLE DENSE',fixture)
    context=source.setup();packet=record(context,tag)
    weights,audit=train(engine,program,context,packet)
    if probe:
        c.log('SIGN PROBE',tag,[(k,v['delta'])for k,v in audit['controls'].items()])
        return
    data=c.store(WEIGHTS/(tag+'.npz'),weights,False)
    receipt=c.save(path,dict(roster=ROSTER,upstream=frame.PIN[REGIMES.index(tag)],source=c.code(FILES),
             partition=tag,details=audit,fixture=fixture,compiler=program.compiler,flags=program.cmd,
             fields={k:c.sig(v)for k,v in weights.items()},labels=False,data=data))
    c.log('CYCLE FIT SIGNED',tag,receipt,data)
if __name__=='__main__':
    tag=sys.argv[int(os.environ.get('SLOT','1'))]
    with c.threadpool_limits(1,user_api='blas'):execute(tag,sys.argv[-1]=='probe')
