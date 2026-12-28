"""Keep opportunity fixed, transfer the historical nonadditive term only."""
from types import SimpleNamespace as NS
import numpy as np
import scipy.linalg as la
import cycle_train20 as fit
from cycle_train20 import retained,c,frame,source,HOME,WEIGHTS,CACHE,REGIMES
from cycle_source20 import solver
FILES=fit.FILES+('CYCLE_ISSUE.md','cycle_projection20.py')
ARMS=('interaction','swap1','swap2','protein_swap','reassigned','incidence',
      'sequence','cavity','random_region','prior','coupled')
WIDTH=source.N
def authenticate(tag,digest):
    h=c.note(WEIGHTS/(tag+'.json'),digest)
    if h['roster']!=fit.ROSTER or h['source']!=c.code(fit.FILES)or h['labels']or h['partition']!=tag:
        raise ValueError('cycle regression')
    if h['upstream']!=frame.PIN[REGIMES.index(tag)]or h['fixture']['regression']>4.e-6:
        raise ValueError('reference or regression check')
    for name,value in h['details']['evidence'].items():
        if name not in ('cycle','all')and value['equations']>7.e-6:raise ArithmeticError('training convergence')
    w=c.read(c.pin(WEIGHTS/(tag+'.npz'),h['data']))
    if h['fields']!={k:c.sig(v)for k,v in w.items()}:raise ValueError('weights')
    return w

def exchange(donors,n,y,covered,rng):
    flags=covered[donors]
    def bins(x):
        return np.floor(np.log2(x+1.)).astype('i4')
    key=(bins(y)*64+bins(n-y))*4+flags[:,0]+2*flags[:,1]
    order=np.arange(len(donors))
    for group in np.unique(key):
        ids=np.flatnonzero(key==group)
        if len(ids)<2:continue
        a=rng.permutation(ids)
        order[a]=np.roll(a,rng.integers(1,len(ids)))
    c.eq(np.sort(order),np.arange(len(n)));c.eq(key,key[order])
    c.eq(flags,flags[order])
    return order
def weighting(x,src,dest):
    g=x[np.ix_(src,src)]
    gh=x[np.ix_(dest,src)]
    sub=la.cho_factor(g+np.eye(len(src)),lower=True,check_finite=False)
    h=la.cho_solve(sub,gh.T,check_finite=False).T
    # When all proteins are eligible, a represented protein uses its own slope.
    common,i,j=np.intersect1d(dest,src,assume_unique=True,return_indices=True)
    if len(i):
        h[i]=0.;h[i,j]=1.
    return h

def targets(packet):
    b=packet.b
    return np.flatnonzero(b.mask)if b.tag!='all'else np.arange(c.S)

def coefficients(context,packet,weights):
    tag=packet.b.tag
    ids=targets(packet)
    prior=retained.restored(packet.params,'prior')
    coupled=retained.restored(packet.params,'biological')
    if not np.all(prior.beta[ids,0]==0):raise ArithmeticError('nonzero control')
    c.eq(prior.beta[:,1],coupled.beta[:,1]);c.eq(prior.scale,coupled.scale)
    c.eq(prior.alpha[ids],coupled.alpha[ids])
    rng=np.random.default_rng(574619+REGIMES.index(tag))
    d=weights['cycle_donors'];s=weights['all_donors']
    if np.intersect1d(s,ids).size and tag!='all':raise ArithmeticError('recipient')
    assert np.isin(d,s).all()and np.isin(s,packet.b.donors).all()
    perm=exchange(d,weights['cycle_count'],weights['cycle_active'],context.images['covered'],rng)
    if np.sum(perm!=np.arange(len(d)))<=.4*len(d):raise ArithmeticError('inadequate control')
    graph=solver.graph(context,'biological')
    active=weighting(graph,d,ids)
    def transfer(name):
        return weighting(solver.graph(context,name),d,ids)@weights['interaction']
    projected={name:active@weights[name]for name in ('interaction','swap1','swap2','protein_swap')}
    projected['reassigned']=active@weights['interaction'][perm]
    projected['incidence']=weighting(graph,s,ids)@weights['incidence']
    for name in ('sequence','cavity','random_region'):projected[name]=transfer(name)
    projected['prior']=np.zeros_like(projected['interaction'])
    projected['coupled']=coupled.beta[ids,0]
    assert tuple(projected)==ARMS
    coefs=np.stack(list(projected.values()))
    if coefs.shape!=(len(ARMS),len(ids),WIDTH)or not np.isfinite(coefs).all():raise ValueError('transport')
    return coefs,perm

def scoring(z,prior,ids,slopes):
    raw=z@slopes.reshape(len(ARMS)*len(ids),WIDTH).T
    change=raw.reshape(len(z),len(ARMS),len(ids)).transpose(1,0,2)
    probability=np.clip(change+prior.alpha[ids],.02,.98)
    return change,probability
