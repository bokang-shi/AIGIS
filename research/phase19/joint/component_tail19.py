"""Optional rank-one control applied to a prior component decision."""
from pathlib import Path
import numpy as np
import hashlib
import component_lead19 as api

PIN='e50c1eca057f5d9ebfe7d10cbdcae0f5057bba11cb58920b5285e0ac336eb7a8'

def check():
    if hashlib.sha256(Path(api.__file__).read_bytes()).hexdigest()!=PIN:
        raise ValueError('Unexpected component adapter')
    return api.checked()

def apply(original,corrected,*,distant):
    """Sort by the original rank cost minus conditional first-place evidence.

    Supply the unmodified lead_body array and the result of component_lead19.compose
    on this exact library. Keep speaker and recipient chemistry assignments fixed.
    """
    n=len(original)
    api.outside.assert_order(original,n)
    if distant.shape!=(n,)or distant.dtype!=bool or corrected.eligible.shape!=(n,):
        raise ValueError('Mismatched masks')
    lift=corrected.evidence.bonus
    if lift.shape!=original.shape or not np.isfinite(lift).all():
        raise ValueError('Mismatched vote matrix')
    active=corrected.eligible&distant
    signal=np.where(active[:,None],lift,0.)
    fixed=api.outside.decide(original,signal)
    if not np.array_equal(corrected.orders['component_protected'],fixed):
        raise ValueError('Protected order differs from this component state')
    rank=api.outside.decide(original,signal,rule='all')
    cost=np.log(np.arange(1.,11.))-signal
    close=(np.diff(np.sort(cost,axis=1),axis=1)<1.e-10).any(1)&(signal>0).any(1)
    if close.any():
        # Exact replay of the benchmark's floating-point tie path. The
        # assignment and the stable sort agree on all well separated rows.
        from scipy.optimize import linear_sum_assignment
        step=np.arange(1.,10.)
        prior=np.log(np.arange(1.,11.))
        for i in np.flatnonzero(close):
            edge=(signal[i,:,None]-prior[:,None])*(1./(step*(step+1.)))
            weight=np.zeros((10,10),'f8')
            weight[:,:9]=edge[:,::-1].cumsum(1)[:,::-1]
            weight-=prior[:,None]/10.
            keep=np.flatnonzero(original[i]!=fixed[i,0])
            rows,cols=linear_sum_assignment(-weight[keep,1:])
            rank[i,1+cols]=original[i,keep[rows]]
    if not np.array_equal(rank[:,0],fixed[:,0])or not np.array_equal(rank[~active],original[~active]):
        raise ValueError('Guard or first place changed')
    return rank
