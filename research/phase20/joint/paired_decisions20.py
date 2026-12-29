"""Separate clocks, common Original targets. No query addresses or observed labels at inference."""
from types import SimpleNamespace
import numpy as np
from threadpoolctl import threadpool_limits

import forecast_service20 as forecasts
import peer_weight20 as peers


def _empty(mask,axis,clock):
    return SimpleNamespace(clock=clock,use=mask,positions=np.flatnonzero(mask),
                           axis=axis,voters=0,orders={})


def _valid(f,clock):
    if clock not in ('earlier','later') or f.role not in ('mean',0,1,2,3):
        raise ValueError('Specify the matching historical clock and prediction role')
    if f.use.ndim!=1 or f.use.dtype!=bool or not np.array_equal(f.positions,np.flatnonzero(f.use)):
        raise ValueError('Invalid identity approval or address alignment')
    if f.axis.shape!=(2117,) or f.axis.dtype.kind not in 'iu' or (np.diff(f.axis.astype(int))<=0).any():
        raise ValueError('Invalid Original target catalog')
    n=len(f.positions)
    if n:
        if (tuple(f.names)!=tuple(peers.controls.POST) or f.posterior.shape!=(n,2117,len(f.names))
            or not np.isfinite(f.posterior).all() or f.fp.dtype!=np.uint8 or f.fp.shape!=(n,5,256)):
            raise ValueError('Molecular inputs are inconsistent with approval')
        if any(len(k)!=n or k.dtype.kind not in 'US' or not np.all(np.char.str_len(k)>0)
               for k in (f.raw,f.neutral)):
            raise ValueError('Incomplete identities')
        for key in forecasts.KINDS:
            for part in forecasts.MEMBERS:
                v=f.head[key+'_'+part]
                if v.shape!=(n,2117) or not np.isfinite(v).all():
                    raise ValueError('Missing or nonfinite carrier evidence')


def apply(f,*,clock,calibrator=None,include_geometry=True,compiled=None):
    """Accept one pre-cleared supply from the corresponding clock. Never mix two cohorts."""
    _valid(f,clock)
    if clock=='earlier' and calibrator is not None:
        raise ValueError('No later learner is admissible on earlier predictions')
    if clock=='later' and (calibrator is None or calibrator.role!=f.role
                           or not np.array_equal(calibrator.axis,f.axis)):
        raise ValueError('Supply an aligned later shared-report calibrator')
    result=_empty(f.use,f.axis,clock)
    n=len(f.positions)
    if not n:
        return result
    with threadpool_limits(1,user_api='blas'):
        d=peers.controls.direct(f.head,f.names,f.posterior)
        p=d['protein']
        y=result.orders
        y['independent']=f.axis[peers.controls.propose(p)]
        y['recommended']=y['independent'].copy()
        if clock=='earlier' and not include_geometry:
            return result
        with forecasts.geometry(n,compiled=compiled)as (find,gram):
            context=peers.controls.links.graph(f.fp,f.raw,f.neutral,peers.controls.propose(d['assigned']),
                                              find=find,gram=gram)
        result.voters=len(context.g.reference)
        if include_geometry:
            for key in ('similarity','projection'):
                v=peers.controls.project(p,context,key)
                out=f.axis[peers.controls.propose(v)]
                out[~context.p.active]=y['independent'][~context.p.active]
                y[key]=out
        if clock=='later':
            features=peers.descriptors.features(f.fp,d,context)
            estimates=calibrator.estimates(features.traits)
            contacts,amount=peers.shape(features,n,estimates)
            v,_=peers.aggregate(p,contacts,amount['reports'])
            y['recommended']=f.axis[peers.ranked(v)]
    for name,order in y.items():
        if order.shape!=(n,10)or not np.isin(order,f.axis).all()or np.any(np.diff(np.sort(order,1),axis=1)==0):
            raise ValueError('Invalid ten positions')
        if result.voters<=1:
            np.testing.assert_array_equal(order,y['independent'])
    return result


def predict_later(service,smiles,clear,*,batch=16,include_geometry=True,compiled=None):
    """Use a verified pair_service20.Library configured for later history."""
    mask=np.asarray(clear)
    if mask.dtype!=bool or mask.shape!=(len(smiles),)or not len(mask):
        raise ValueError('One explicit chemistry approval per input required')
    f=service.molecule.from_strings(smiles,mask,batch=batch,role=service.role)
    return apply(f,clock='later',calibrator=service.chooser,
                 include_geometry=include_geometry,compiled=compiled)


def predict_earlier(service,smiles,clear,*,role='mean',batch=16,include_geometry=False,compiled=None):
    """Use a separate authenticated early_posterior20.Earlier and its own external clearance."""
    mask=np.asarray(clear)
    if mask.dtype!=bool or mask.shape!=(len(smiles),)or not len(mask):
        raise ValueError('One explicit earlier chemistry approval per input required')
    words=list(smiles)
    fp=service.engine.original.representation(words)
    raw,neutral=forecasts.aliases.keys(words,fp)
    allowed=service.operator.registration.permitted(fp,mask)
    if allowed.dtype!=bool or allowed.shape!=mask.shape or np.any(allowed&~mask):
        raise ValueError('Invalid earlier chemistry approval')
    _,use,_=forecasts.aliases.canonical(raw,neutral,fp,allowed)
    positions=np.flatnonzero(use)
    if not len(positions):
        return _empty(use,service.axis,'earlier')
    z=service.submit([words[i]for i in positions],use[positions],role=role,batch=batch)
    np.testing.assert_array_equal(z.fp,fp[positions])
    f=SimpleNamespace(role=z.role,use=use,positions=positions,axis=z.eligible,
        fp=z.fp,raw=raw[positions],neutral=neutral[positions],head=z.head,names=z.names,
        posterior=z.posterior)
    out=apply(f,clock='earlier',include_geometry=include_geometry,compiled=compiled)
    np.testing.assert_array_equal(out.orders['recommended'],z.orders['protein'])
    return out
