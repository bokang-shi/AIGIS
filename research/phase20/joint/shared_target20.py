"""Does the rest of the submitted library already predict the same target?"""
from types import SimpleNamespace as Box
import numpy as np
import conditional_control20 as controls

PLAN='SHARED_TARGET.md'
BRANCHES=('protein','scrambled','assigned','permuted','presence','direct','biology','shuffled')
PROTECTED=('protein','scrambled','assigned','permuted')
BATCH=80


def ranked(x):
    """Fast partial order with exactly stable target-axis ties."""
    if x.ndim!=2 or x.shape[1]<10 or not np.isfinite(x).all():
        raise ValueError('Ten finite candidate scores required')
    cut=np.partition(x,x.shape[1]-10,axis=1)[:,-10,None]
    row,t=np.where(x>=cut)
    counts=np.bincount(row,minlength=len(x))
    normal=counts==10
    out=np.empty((len(x),10),'i2')
    if normal.any():
        ids=t[normal[row]].reshape(-1,10)
        value=np.take_along_axis(x[normal],ids,1)
        out[normal]=np.take_along_axis(ids,np.argsort(-value,axis=1,kind='stable'),1)
    if not normal.all():
        out[~normal]=controls.propose(x[~normal])
    return out


def design(g):
    """Account once for the representative of every excluded alias group."""
    rep=g.reference
    ids=g.omit
    owner=np.full(int(ids.max())+1,-1,'i4')
    owner[ids[rep]]=rep
    if len(rep)!=len(np.unique(ids))or np.any(owner[ids]<0):
        raise ValueError('Incomplete alias closure')
    links=g.edge
    usable=links>=0
    safe=links.clip(min=0)
    if not np.array_equal(owner[ids[safe[usable]]],safe[usable]):
        raise ValueError('Nonrepresentative peer')
    if np.any(usable&(ids[safe]==ids[:,None])):
        raise ValueError('Self vote')
    ordered=np.sort(links,axis=1)
    if np.any((ordered[:,1:]>=0)&(np.diff(ordered,axis=1)==0)):
        raise ValueError('Duplicate voter')
    rest=len(rep)-1-usable.sum(1)
    if np.any(rest<0):
        raise ValueError('Inconsistent supply')
    return Box(reps=rep,own=owner[ids],contacts=safe,valid=usable,other=rest)


def combine(p,group,weights,share,*,controls=False):
    """Blocked implementation. No extra outcome or study data enter this score."""
    n,m=p.shape
    if np.any(p<0)or np.any(np.abs(p.sum(1,dtype='f8')-1.)>1.e-5):
        raise ValueError('A probability vector per supplied molecule is required')
    if weights.shape!=group.valid.shape or np.any(weights<0)or np.any(weights[~group.valid]!=0):
        raise ValueError('Invalid edge weights')
    if np.any((share>0)&(np.abs(weights.sum(1)-1.)>1.e-6)):
        raise ValueError('Invalid chemical mixture')
    total=p[group.reps].sum(0,dtype='f8')
    names=('local','uniform','equal','pooled','absolute')if controls else ('local',)
    output={name:np.empty((n,m),'f')for name in names}
    for lo in range(0,n,BATCH):
        sl=slice(lo,lo+BATCH)
        valid=group.valid[sl]
        others=p[group.contacts[sl]]
        others*=valid[:,:,None]
        background=total-p[group.own[sl]]-others.sum(1,dtype='f8')
        if np.any(background< -1.e-7):
            raise ValueError('Nonmember in background')
        prior=((np.maximum(0.,background)+1./m)/(group.other[sl,None]+1.)).astype('f')
        w=weights[sl].astype('f')
        budget=share[sl,None]
        def average(a):
            return np.einsum('ij,ijk->ik',w,a)
        if controls:
            output['uniform'][sl]=budget*average(np.log(.5+.5*m*others))
            mean=average(others)
            output['pooled'][sl]=budget*np.log(.5+.5*mean/prior)
            output['absolute'][sl]=budget*np.log(np.maximum(mean,1.e-30))
        others/=prior[:,None,:]
        others+=1.
        others*=.5
        np.log(others,out=others)
        output['local'][sl]=budget*average(others)
        if controls:
            output['equal'][sl]=budget*np.einsum('ij,ijk->ik',valid.astype('f'),others)/np.maximum(1,valid.sum(1))[:,None]
    return output


def apply_previous(old,axis,shift,*,multiplier=.25,locked=True):
    """A within-list intervention, applied only after all molecular fields are fixed."""
    take=np.searchsorted(axis,old)
    if take.max()>=len(axis) or old.min()<0 or not np.array_equal(axis[take],old):
        raise ValueError('Unapproved starter slot')
    value=np.take_along_axis(shift,take,1)*multiplier-np.log(np.arange(1,11))
    if locked:
        value[:,0]=np.inf
    index=np.argsort(-value,axis=1,kind='stable')
    return np.take_along_axis(old,index,1)


def predict(f,*,find,gram,starter=None,checks=False,branches=('protein',)):
    """Predict on one screened library. Passing a starter adds the post-fit controls."""
    if len(f.fp)==0 or not set(branches)<=set(BRANCHES):
        raise ValueError('Require a nonempty approved supply and known score sources')
    if starter is not None and starter.shape!=(len(f.fp),10):
        raise ValueError('Unexpected starter dimensions')
    scores=controls.direct(f.head,f.names,f.posterior)
    reference=controls.propose(scores[controls.PRIMARY])
    context=controls.links.graph(f.fp,f.raw,f.neutral,reference,find=find,gram=gram)
    group=design(context.g)
    rotated=design(controls.links.rotation(context.g))if checks else None
    share=context.p.share
    weights=context.p.direct
    silent=share==0.
    answers={}
    for label in branches:
        prefix=label+'__'
        p=scores[label]
        base=np.log(np.maximum(p.astype('f8'),1.e-30))
        mix=controls.project(p,context,'similarity')
        delta=combine(p,group,weights,share,controls=checks and label=='protein')
        adjust=delta['local']
        own=ranked(p)
        ordered=dict(alone=own,arithmetic=ranked(mix),shared=ranked(base+adjust))
        if checks:
            consensus=combine(p,rotated,weights,share)['local']
            ordered['rotation']=ranked(base+consensus)
            if label=='protein':
                for name in ('uniform','equal','pooled'):
                    ordered[name]=ranked(base+delta[name])
                ordinary=np.log(np.maximum(mix.astype('f8'),1.e-30))
                ordered['double']=ranked(base+2.*adjust)
                ordered['residual']=ranked(ordinary+adjust)
                ordered['average']=ranked(base+ordinary+adjust)
        for key,rank in ordered.items():
            rank[silent]=own[silent]
            answers[prefix+key]=f.axis[rank]
        if starter is not None and label in PROTECTED:
            actions={'protected':apply_previous(starter,f.axis,adjust)}
            if checks and label=='protein':
                actions.update(leader=apply_previous(starter,f.axis,adjust,locked=False),
                             stronger=apply_previous(starter,f.axis,adjust,multiplier=.50),
                             uniform_tail=apply_previous(starter,f.axis,delta['uniform']),
                             absolute=apply_previous(starter,f.axis,delta['absolute']),
                             placebo=apply_previous(starter,f.axis,consensus))
            for key,order in actions.items():
                if key!='leader':
                    np.testing.assert_array_equal(order[:,0],starter[:,0])
                np.testing.assert_array_equal(order[silent],starter[silent])
                answers[prefix+key]=order
    if starter is not None:
        answers['previous']=starter.copy()
    return Box(orders=answers,other=group.other,share=share,voters=len(group.reps))
