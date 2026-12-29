"""Condition Joint exchange on the target-specific distribution of testimony.

Use only the current unlabelled library. One representative per structure
can vote. Compare complete matched refits under the same exchange policies.
The incremental intervention is the registered receptor relationship, not
the removal of every possible protein-derived signal.
"""
from pathlib import Path
import os,sys,time
import numpy as np
from scipy.special import expit
import crossed22 as c
import response22 as response
from combined22 import contacts,JOINT,TREES
from io22 import save,sha,load,note,provenance,log

def compact(x):
    return np.ascontiguousarray(np.maximum(x,0.),dtype='f')
def normal(x):
    return x/np.maximum(x.sum(1,keepdims=True),1.e-9)
def background(m,bucket,front):
    # Estimate an unlabelled local target prior from all OTHER owners
    # supplied to the same library. A singleton receives no prior.
    b=np.unique(bucket,return_inverse=True)[1].ravel()
    reps=np.unique(front.representative)
    assert np.all(b==b[front.representative])
    hist=np.zeros((b.max()+1,m.shape[1]),'f')
    np.add.at(hist,b[reps],m[reps])
    size=np.bincount(b[reps])
    return np.maximum(0.,hist[b]-m[front.representative])/np.maximum(1.,size[b,None]-1).astype('f')
def menu(t,front,jump,mass,buckets,dense):
    # Two-hop operator returns an attempted loop to the first speaker.
    msg=compact(t.advance(mass,front,jump))
    np.testing.assert_allclose(msg.sum(1),front.trust>0,atol=3.e-6)
    plain=t.mix(mass,front.trust,t.advance(mass,front,jump))
    yield 'as_fit',plain
    w=front.trust.astype('f')[:,None]
    var=compact(t.advance(mass*mass,front,jump))
    support=(msg*msg/np.maximum(var,1.e-11)).clip(0.,1.)
    product=np.sqrt(msg*mass)
    agree=product.sum(1,keepdims=True).clip(0.,1.)
    # Effective vote mass falls for a single high opinion and rises
    # for similarly weighted opinions from multiple independent owners.
    # A missing target has no vote, even when zero-variance.
    hard=np.sqrt(support)
    near=compact(front.op@mass)
    consistent=np.sqrt(near*msg)
    def vote(confidence,proposal):
        return (1.-confidence)*mass+confidence*proposal
    yield 'effective',vote(w*(.35+.65*hard),msg)
    yield 'presence',vote(w*(.57+.43*support),msg)
    yield 'ratio',vote(w*(.42+.58*hard),.7*msg+.3*near)
    yield 'intersection',vote(w,.7*msg+.3*normal(consistent))
    yield 'geometric',vote(w,.7*msg+.30*normal(product))
    # Promote corroborated alternatives without requiring exact agreement
    # on the leader. Retain substantial molecular evidence under ambiguity.
    average=w*(.48+.52*agree)
    yield 'divergence',vote(average,msg)
    yield 'evidence',vote(average,.55*msg+.25*normal(product)+.2*near)
    # Edges that strongly disagree on the candidate should have less
    # power to erase direct support. A high consensus can introduce it.
    diff=np.abs(mass-msg)/np.maximum(.0002,mass+msg)
    yield 'variance',vote(w*(1.-.57*diff*(1.-support)),msg)
    yield 'corroborate',vote(w,np.sqrt(msg)*(.64*np.sqrt(msg)+.36*np.sqrt(near)))
    yield 'rescue',plain+.28*w*(1.-hard)*np.maximum(mass-msg,0.)
    yield 'residual',plain+.40*w*(1.-agree)*(mass-msg)
    yield 'saturation',vote(w,normal(1.-np.exp(-4.8*msg)))
    yield 'temperature',vote(w,normal(msg**.64))
    yield 'select',vote(w,normal(msg**1.55))
    if not dense:return
    prior=background(mass,buckets,front)
    influence=(.002+msg)/(.002+prior)
    yield 'specific',vote(w,normal(msg*influence**.25))
    yield 'prior',vote(w,normal(msg/(.001+prior)**.38))
    yield 'lift',vote(w,normal(msg*(.55+.45*msg/(.001+msg+prior))))
    yield 'local',vote(w*(.38+.62*hard),normal(msg/(.002+prior)**.28))
    yield 'specificity',plain+.25*w*(mass-prior)
    yield 'correct',plain+.19*w*np.maximum(mass-prior,0.)
    yield 'cohort',vote(w,normal(.85*msg+.15*prior))
    # The minimum shared opinion prevents a highly positive first hop from
    # overwhelming the supplied library. The maximum is a nomination control.
    yield 'minimum',vote(w,normal(np.minimum(near,msg)))
    yield 'maximum',vote(w,normal(np.maximum(near,msg)))
    yield 'compromise',vote(w,normal(.5*near+.5*msg))
    yield 'rare',vote(w,normal(msg*np.exp(.65*(msg-prior).clip(-.45,.75))))

def run(name,slot):
    k=(slot-1)%4;mode=c.LAYOUTS[(slot-1)//4]
    start=time.monotonic()
    dest=c.BASE/name
    dest.mkdir(exist_ok=True,parents=True)
    path=dest/f'{k}_{mode}.npz'
    d,p,backup,ref=contacts(k,mode)
    t=c.transport()
    axis=p['axis'];ids=p['ids'];z=p['base']
    assert ids.shape==z.shape==(len(p['q']),112) and len(axis)==2117
    supplied,initial=c.molecules(d,k)
    np.testing.assert_array_equal(initial,axis)
    fields=response.individual(z,p)
    for tag,key in [('treated','ensemble'),('signal','fusion'),('origin','origin')]:
        margin=fields[key]
        scores=response.distribution(ids,margin,len(axis))
        order=axis[np.take_along_axis(ids,np.argsort(-margin,axis=1,kind='stable')[:,:10],axis=1)]
        supplied[tag]=scores,order
    np.testing.assert_array_equal(supplied['retained'][1],supplied['origin'][1])
    orders={key:val[1]for key,val in supplied.items()}
    checks={};lookup={}
    def order(rank,label):
        val=c.top(rank,axis)
        val[front.trust==0]=orders[label][front.trust==0]
        return val
    for graph,front in c.graphs(t,d):
        if graph not in ('main','move','negative','no_conflict'):continue
        jump=t.route(front,front)
        if graph=='main':channels=['annotated','aligned','permuted','shuffled','origin','treated']
        if graph=='move':channels=['permuted','shuffled']
        if graph=='negative':channels=['origin','treated','signal']
        if graph=='no_conflict':channels=['origin']
        for label in channels:
            mass=supplied[label][0]
            full=graph=='negative'and label=='treated'
            if graph=='no_conflict':
                iterator=[('as_fit',t.mix(mass,front.trust,t.advance(mass,front,jump)))]
            else:
                iterator=menu(t,front,jump,mass,d['bucket'],full)
            for method,rank in iterator:
                output=(graph+'__'+label if method=='as_fit' else graph+'__'+label+'__'+method)
                orders[output]=order(rank,label)
                if method=='as_fit'and label in ['annotated','aligned','permuted','shuffled','origin']:
                    old='retained'if label=='origin'else label
                    lookup[output]=old+'__'+graph+'__'+old
            log('APPLIED',graph,label,len(orders),round(time.monotonic()-start,2))
        del jump
    assert all(np.isin(a,axis).all() and (np.diff(np.sort(a,axis=1),1)>0).all()for a in orders.values())
    packet=save(path,q=d['q'],axis=axis,**orders)
    control=load(backup,ref['packet'],list(set(lookup.values())))
    checks={key:int((orders[key]!=control[prior]).sum())for key,prior in lookup.items()}
    sealed=note(path.with_suffix('.json'),dict(**provenance(__file__),molecular=TREES,contacts=JOINT,role=k,
        axis=c.AXES,layout=mode,members=len(d['q']),labels=False,packet=packet,checks=checks,
        policies=len(orders),seconds=time.monotonic()-start))
    log('SIGNED',mode,k,sealed,checks)
    assert not any(checks.values())

if __name__=='__main__':run(sys.argv[1],int(os.environ['SLOT']))
