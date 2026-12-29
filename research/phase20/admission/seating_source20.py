"""Historical panel definitions for exact-margin reassignments."""
import os,sys
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import cycle_train20 as prior
from cycle_train20 import c,frame,source,fit,retained
from tensor_source20 import dated
FILES=prior.FILES+('seating_source20.py','SEATING.md')
HOME=c.STORE/'seating_A'
CACHE=c.CACHE/'seating_A'
WEIGHTS=c.MODEL/'seating_A'
ARMS=('pooled','document')
DRAWS=18
PROOF='e7d47b23fc6ff8608ce8ae8cef75a525237c362d6540b724a28a75875968eb5b'
def earlier():
    record=c.note(prior.WEIGHTS/'all.json',PROOF)
    if record['partition']!='all'or record['labels']or record['source']!=c.code(prior.FILES):
        raise ValueError('wrong original model')
    return c.read(c.pin(prior.WEIGHTS/'all.npz',record['data']),'cycle_donors','interaction')
def select(q,t,panel):
    # One opportunity per ligand-target-panel. Resolve ties by ascending panel.
    a=np.unique(np.column_stack((q,panel,t)),axis=0)
    pairs,inv,counts=np.unique(a[:,:2],axis=0,return_inverse=True,return_counts=True)
    inv=inv.ravel()
    order=np.lexsort((pairs[:,1],-counts,pairs[:,0]))
    selected=np.r_[True,np.diff(pairs[order,0])!=0]
    keep=order[selected]
    i,j,h=a[np.isin(inv,keep)].T
    if len(np.unique(i.astype('i8')*c.S+h))!=len(i):raise ValueError('duplicate assignment')
    if len(i)!=np.sum(counts[keep]):raise ValueError('panel size')
    return i,h,j
def fixture():
    q=np.array([1,1,1,1,1,1,2,2,2]);t=np.array([0,1,2,0,1,1,1,2,3])
    panel=np.array([3,2,3,0,0,0,1,2,2])
    i,h,j=select(q,t,panel)
    c.eq(i,[1,1,2,2]);c.eq(h,[0,1,2,3]);c.eq(j,[0,0,2,2])
    # A pooled reciprocal pattern with no variation under separate document margins.
    q=np.array([0,0,1,1]);t=np.array([0,1,0,1]);y=np.array([1,0,0,1])
    if not frame.movable(q,t,y).all()or frame.movable(q,t+2*q,y).any():
        raise ArithmeticError('document constraint')
    return True
def stack(context,packet):
    events=c.read(context.signed,'event')['event']
    if c.sig(events)!=context.report['fields']['event']:raise ValueError('event list')
    path=c.pin(Path(os.environ['XVIII'])/'inputs/fixed/direction18.npz',dated.audit.EVENTS)
    names=['assay_'+k for k in ('lig','t','doc','source','e','year')]
    with np.load(path,allow_pickle=False)as d:
        ligand,target,doc,src,ep,year=[d[k][events]for k in names]
    if not np.isfinite(year).all()or year.max()>2023:raise ValueError('screened chronology')
    x=packet.b
    where=np.isin(ligand,x.ligands)
    i=np.searchsorted(x.ligands,ligand[where])
    c.eq(x.ligands[i],ligand[where])
    t=np.searchsorted(context.s['target'],target[where]);c.eq(context.s['target'][t],target[where])
    slot=x.alias[i]
    key=slot.astype('i8')*c.S+t
    full=packet.full
    ids=full.q.astype('i8')*c.S+full.t
    common=np.isin(key,ids)
    if not np.isin(ids,key).all():raise ValueError('missing historical label')
    group=np.column_stack([u[where][common]for u in (src,doc,ep)]).astype('i8')
    panels,ic=np.unique(group,axis=0,return_inverse=True)
    q,t,p=select(slot[common],t[common],ic.ravel())
    addresses=q.astype('i8')*c.S+t
    c.eq(np.sort(addresses),ids[np.isin(ids,addresses)])
    y=full.y[np.searchsorted(ids,addresses)]
    _,units=np.unique(p.astype('i8')*c.S+t,return_inverse=True)
    inside=frame.movable(q,units.ravel(),y)
    m=NS(q=q[inside].astype('i4'),t=t[inside].astype('i4'),y=y[inside].astype('i1'))
    assign=panels[p[inside]]
    key=np.unique(assign.astype('i8'),axis=0)
    if len(m.q)<1000:raise ValueError('insufficient supply')
    _,code=np.unique(np.c_[assign,m.t],axis=0,return_inverse=True)
    code=code.ravel().astype('i4')
    if not frame.movable(m.q,code,m.y).all():raise ValueError('unusable assignment')
    def counts(assign):
        levels,n=np.unique(assign,return_counts=True)
        return {str(k):int(v)for k,v in zip(levels,n)}
    report=dict(available=len(events),first=int(year.min()),last=int(year.max()),documents=len(np.unique(doc)),
        intersect=int(where.sum()),eligible=int(common.sum()),chosen=len(q),retained=len(m.q),
        groupings=len(key),sources=counts(assign[:,0]),endpoints=counts(assign[:,2]),
        papers=len(np.unique(assign[:,1])),peak=int(np.unique(assign[:,1],return_counts=True)[1].max()),
        cells=len(np.unique(code)))
    return m,code,assign,report
def write():
    path=HOME/'registry.json'
    if path.exists():raise FileExistsError(path)
    if not fixture():raise ArithmeticError('fixture')
    context=source.setup()
    z=prior.record(context,'all')
    x,code,panels,report=stack(context,z)
    c.log('DOCUMENT DISPOSITION',report)
    original=earlier()
    e=source.Engine(c.THREADS);chem=source.molecules(context)
    matrices={};cohorts={}
    for name,m,codes in [('pooled',z.active,z.active.t),('document',x,code)]:
        s=fit.design(m)
        if len(s.rows)!=len(m.q):raise ArithmeticError('singleton')
        if name=='pooled':c.eq(s.protein,original['cycle_donors'])
        mat=prior.molecular(e,chem.earlier,z.b,z.params,s.ligand)
        _,loc=np.unique(z.b.alias,return_index=True)
        keep=z.b.ligands[loc[s.ligand]]
        arrays=dict(q=m.q,t=m.t,y=m.y,block=codes,ligand=s.ligand,protein=s.protein,
                    ids=keep,x=mat)
        if name=='document':arrays['panels']=panels
        bottom=CACHE/(name+'.npz')
        matrices[name]=dict(snapshot=c.store(bottom,arrays,False),fields={k:c.sig(v)for k,v in arrays.items()})
        cohorts[name]=frame.statistics(m)
        c.log('USABLE',name,cohorts[name])
    token=c.save(path,dict(source=c.code(FILES),cohorts=cohorts,basis=frame.PIN[-1],precedent=PROOF,
          seed=841399,drafts=DRAWS,opportunity=report,data=matrices,labels=False))
    c.log('HISTORICAL CENTRES',token)
if __name__=='__main__':
    with c.threadpool_limits(limits=1):write()
