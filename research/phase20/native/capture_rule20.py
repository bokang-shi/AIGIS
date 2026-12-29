"""Compute an experimental acquisition and ordering rule from raw operands.

The caller must compute the 46-wide prior and all wider evidence anew.
The width is an architectural contract. Broad rank and target budget are
different concepts. No validation addressing or archive is used here.
"""
import numpy as np
from scipy.special import expit, log_expit
from contract20 import need

def rankbase(ids,entry,order):
    ok=ids>=0
    need(ok.shape[1]==46 and entry.shape==order.shape==ok.shape and
         (ok.sum(1)>=14).all(),'Insufficient support')
    # Missing entries travel at least 2.35 below the tenth baseline.
    prior=np.stack((entry,order),axis=-1).astype('f')
    prior[~ok]=-100.
    pad=np.sort(prior,axis=1)[:,-10:-9,:]-2.35
    extra=np.repeat(pad,26,axis=1)
    return np.concatenate((np.where(ok[:,:,None],prior,pad),extra),axis=1)

def pretransfer(ids, field, heads, base_pair, prior, mass, surprise):
    """Compute admission and priority before either endpoint correction."""
    live=ids>=0
    need(live.ndim==2 and live.shape[1]==72 and live.shape==surprise.shape and
         prior.shape==mass.shape==(*live.shape,2),'Invalid proposal layout')
    need(np.isfinite(prior).all() and np.isfinite(mass).all() and
         np.isfinite(surprise).all(),'Nonfinite profile')
    supported=live&(np.arange(72)<46)
    need((supported.sum(1)>=14).all(),'Too few valid witnesses')
    def centre(z):
        need(z.shape==ids.shape and np.isfinite(z[live]).all(),'Unaligned profile')
        return (z+np.sort(-np.where(live,z,-1.e6),axis=1)[:,9:10]).clip(-9.,12.)
    a,b=prior[:,:,0],prior[:,:,1]
    cond=heads['conditional'].clip(-5.,6.)
    left,right=map(centre,base_pair)
    near=expit(31.*(field('nearest')-.51)).astype('f')
    sim=np.maximum(field('simG'),field('simW'))
    familiar=expit(16.*(sim-.455)).astype('f')
    dense=expit(9.*(field('mol_condensed')-.13)).astype('f')
    yes=1.-np.exp(-field('distant_pos'))
    no=1.-np.exp(-field('distant_neg'))
    anchor=near*(.50+.50*(1.-(1.-yes)*(1.-no)))
    gate=.74*anchor+.26*(familiar*(.48+.52*dense))
    contradiction=log_expit(cond)-log_expit(np.full_like(cond,1.))
    atom=np.tanh(mass[:,:,0]-mass[:,:,1])
    excess=surprise-.22
    u=np.where(supported,a+.5*gate*(left-centre(a)).clip(-2.3,3.),
               left-2.05+np.sort(a,axis=1)[:,-10:-9])
    v=np.where(supported,b+.16*gate*(right-centre(b)).clip(-2.3,3.),
               right-1.8+np.sort(b,axis=1)[:,-10:-9])
    u+=.025*gate*contradiction+.1*excess+.12*atom
    v+=.24*.025*gate*contradiction+.62*.1*excess+.2*.12*atom
    return dict(solo=prior,available=supported,sim=sim,trust=gate,a=u,b=v)

def corrections(raw, valid, support, study, ordinal, cycle):
    """Cycle term applies to initial witnesses, study evidence to every nominee."""
    a,b=raw['a'],raw['b']
    x=raw['solo']
    axis=raw['available']
    need(valid.shape==support.shape==a.shape==b.shape and valid.dtype==bool,'Missing decision field')
    need(len(study)==2 and all(z.shape==valid.shape for z in (*study,cycle,ordinal)),
         'Mismatched study signal')
    need(np.isfinite(x).all()and np.isfinite(ordinal).all()and np.isfinite(cycle).all(),
         'Nonfinite study adjustment')
    loc=np.argsort(-np.where(axis,x[:,:,0],-1.e6),axis=1)[:,:14]
    take=lambda z:np.take_along_axis(z,loc,1)
    sd=take(x[:,:,1]).std(1,keepdims=True)
    scale=sd.clip(.15,2.5)
    gate=expit(22*(.44-raw['sim'][:,:1]))
    signed=scale*(.5*np.arcsinh(28*study[0])+.5*np.arcsinh(28*study[1]))
    move=gate*signed.clip(min=0.)
    within=np.where(axis,sd.clip(min=.125)*cycle,0.)
    law=np.tanh(.5*(ordinal-take(ordinal).mean(axis=1,keepdims=True)))*scale
    discount=np.minimum(law,0.)*expit(1.4*(support-3.5))
    entry=a+.45*discount
    priority=b+.08*within
    boost=.68*move
    need(all(np.isfinite(z[valid]).all()for z in (entry,priority,boost)),'Invalid decision')
    return dict(entry=entry,priority=priority,boost=boost,within=within,
                x_discount=discount,utility=priority+boost,study_signed=gate*signed)
