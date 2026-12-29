"""Preserve measured-activity recovery when trading off predicted weak risk."""
import numpy as np
from .conditional_risk22 import reindex

def exchange(prior,current,score,*,exposure=.12,cap=.025,cost=.003,relative=.8,
             rank=0,tail=7,coherence=.0,alt=None):
    """Use one risk-limited swap into the third or second position.

    cap limits the outgoing candidate's fitted active probability. cost
    controls the loss in fitted AP mass at the displaced position. relative
    bounds the change of expected active incidence. Scores are those for the
    original ten, matched back to receptor identifiers for any replay.
    """
    if not (rank in (0,2,3) and 4<=tail<=10):raise ValueError('rank')
    ok,z=reindex(prior,current,score)
    accepted=np.zeros(len(ok),bool);best=np.zeros(len(ok))
    p,q,w=z['preference'],z['active'],z['weak']
    iout=np.zeros(len(ok),int);jout=iout.copy()
    for i in ([1,2] if rank==0 else [rank-1]):
        for j in range(3,tail):
            gain=w[:,i]-w[:,j]
            loss=(p[:,i]-p[:,j])*(1./(i+1)-1./(j+1))
            good=ok&(w[:,i]>=exposure)&(w[:,j]<=.45*w[:,i])
            good&=(q[:,i]<=cap)&(loss<=cost)&(q[:,j]>=relative*q[:,i])
            good&=(p[:,j]>=coherence*p[:,i])
            if alt is not None:
                good&=(alt[:,i]-alt[:,j])>0
            # Prefer a smaller displacement or a better reported candidate.
            evidence=gain+1.2*(q[:,j]-q[:,i])-4*loss-.012*(j-i)
            pick=good&(evidence>best);accepted|=pick
            best[pick]=evidence[pick];iout[pick]=i;jout[pick]=j
    out=current.copy()
    rows=np.flatnonzero(accepted);i=iout[rows];j=jout[rows]
    out[rows,i]=current[rows,j];out[rows,j]=current[rows,i]
    if not np.array_equal(np.sort(current,1),np.sort(out,1)) or not np.array_equal(out[:,0],current[:,0]):
        raise ValueError('protected ranking changed')
    return out

def policies():
    # Comparison parameters are shared across the two prediction modes.
    return dict(trade={},tight=dict(exposure=.15,cap=.018,relative=1.,cost=.0),
        balanced=dict(exposure=.09,cap=.03,relative=1.,cost=.0),
        weak=dict(exposure=.12,cap=.012,relative=.4,cost=.002),
        risk=dict(exposure=.10,cap=.022,relative=.4,cost=.0015),
        standard3=dict(rank=3),strict3=dict(rank=3,relative=1.25,cost=.0,cap=.04),
        minimal3=dict(rank=3,exposure=.09,relative=.5,cap=.02,cost=.001,tail=4),
        minimal=dict(exposure=.15,relative=1.,cost=.0,tail=4),
        novel=dict(exposure=.05,relative=1.4,cost=.0,coherence=1.3,cap=.04),
        active=dict(exposure=.08,relative=1.25,coherence=1.,cap=.12),
        confidence=dict(exposure=.24,relative=.75,cap=.015),
        reserve=dict(exposure=.15,cap=.01,relative=.5,cost=.002,tail=6),
        soft=dict(exposure=.07,cap=.025,relative=.5,cost=.001),
        scarce=dict(exposure=.16,cap=.006,relative=.0,cost=.002),
        severe=dict(exposure=.25,cap=.02,relative=.0,cost=.004),
        reciprocal=dict(exposure=.05,cap=.04,relative=1.7,cost=.0,coherence=1.35),
        primary3=dict(exposure=.13,cap=.025,relative=.7,tail=5,rank=3),
        narrow3=dict(exposure=.1,cap=.013,relative=.0,tail=4,rank=3,cost=.002),
        protection=dict(exposure=.1,cap=.03,relative=.2,cost=.004,tail=9))
