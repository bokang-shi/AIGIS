"""Repeat the full conditional fit after removing the largest historical paper."""
import os,sys
import numpy as np
from types import SimpleNamespace as NS
import seating_fit20 as base
from seating_fit20 import c,fit,source,frame,DRAWS
FILES=base.FILES+('SEATING_OMIT.md','seating_omit20.py')
def selection(h):
    original=base.load(h,'document')
    p=original.panels[:,1]
    ids,n=np.unique(p,return_counts=True)
    peak=ids[n.argmax()]
    keep=p!=peak
    if np.sum(~keep)!=h['opportunity']['peak']or np.sum(~keep)!=16617:raise ArithmeticError('influence')
    if np.intersect1d(original.q[keep],original.q[~keep]).size:raise ValueError('paper and alias overlap')
    m=NS(**{k:getattr(original,k)[keep]for k in ('q','t','y','block','panels')})
    s=fit.design(m)
    if len(s.rows)!=len(m.q)or not frame.movable(m.q,m.block,m.y).all():raise ValueError('support')
    i=np.searchsorted(original.ligand,s.ligand)
    c.eq(original.ligand[i],s.ligand)
    m.ligand=s.ligand;m.x=original.x[i];m.protein=s.protein;m.ids=original.ids[i]
    return m,s,dict(omission=int(peak),remaining=int(keep.sum()),papers=len(ids)-1,
                    largest=int(n[ids!=peak].max()),roster=frame.statistics(m))
def run(stamp,slot):
    dest=base.WEIGHTS/f'omit{slot:02d}.json'
    if dest.exists()or not 0<=slot<DRAWS+2:raise ValueError('slot')
    h=base.provenance(stamp)
    m,s,scope=selection(h)
    engine=source.Engine(1);program=fit.library()
    check=fit.fixture(program,engine)
    model=fit.Solve(program,engine,s,m.x)
    y,controls=base.assignment(m,h['seed']+710027+slot*379,slot)
    b,test=model.fit(y[s.rows])
    path=c.store(dest.with_suffix('.npz'),dict(document=b),False)
    stats=dict(opportunity=controls,projection=model.check,solution=test)
    value=c.save(dest,dict(slot=slot,registry=stamp,data=path,source=c.code(FILES),fixture=check,
                  labels=False,subset=scope,summary=dict(document=stats)))
    c.log('OMISSION',scope)
    c.log('PAPER REFIT',slot,value)
if __name__=='__main__':
    with c.threadpool_limits(limits=1):run(sys.argv[1],int(os.environ['SLOT'])-1)
