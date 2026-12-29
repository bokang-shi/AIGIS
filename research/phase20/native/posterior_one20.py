"""Molecule-only historical posterior on the later 2,117-receptor axis.

No peer scoring or Joint model is needed. Caller supplies initial identity
clearance. The scanner and alias veto can only reduce the eligible set.
"""
from pathlib import Path
from types import SimpleNamespace as Result
import hashlib
import os
import sys
import numpy as np

RELEASE='d7458e299a34158d22740f366bf53523e63b01e9d7f1b875312650f80e20e6bc'
MODEL='e8dd7a0cd6a449aa48e52d096b4e3b3d74d2487a55c246cd43925de600a53926'
HOME='models/joint/carrier_raw/025d97ed26c055b4/343350.pbs-8'
FEATURES=('direct','protein','scrambled','consensus','relocated','panel')
NAMES=FEATURES+('biology','shuffled','separate','panel_mix','panel_control')
LISTS=('assigned','permuted','presence','reports')


def pin(path,digest):
    with Path(path).open('rb')as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=digest:
            raise ValueError('Incompatible resource '+Path(path).name)
    return Path(path)


def load():
    """Require the original frozen deployment of this molecular backend."""
    if not __debug__:
        raise RuntimeError('Assertions must remain active')
    root=Path(os.environ['XX']).resolve()
    folder=(root/'releases'/RELEASE[:16]).resolve(strict=True)
    for line in pin(folder/'SHA256SUMS',RELEASE).read_text().splitlines():
        digest,member=line.split('  ',1)
        path=(folder/member).resolve(strict=True)
        if not path.is_relative_to(folder):
            raise ValueError('Unverified package member')
        pin(path,digest)
    sys.path.insert(0,str(folder/'joint'))
    import forecast_service20 as api
    if any(Path(mod.__file__).resolve().parent!=folder/'joint'for mod in [api,api.controls]):
        raise ImportError('Use an isolated process with the signed molecular backend')
    if tuple(api.controls.POST)!=FEATURES:
        raise ValueError('Updated model family')
    return api


def rank(api,axis,head,names,posterior):
    """Within-molecule processing over the complete target axis. No library vote."""
    n=len(posterior)
    if (tuple(names)!=FEATURES or posterior.shape!=(n,2117,len(FEATURES)) or
        axis.shape!=(2117,) or not np.all(np.diff(axis)>0)or
        not np.isfinite(posterior).all()):
        raise ValueError('Unexpected molecular posteriors')
    if set(head)!={key+'_'+out for key in LISTS for out in ['list','sign']} or any(
             v.shape!=(n,2117)or not np.isfinite(v).all()for v in head.values()):
        raise ValueError('Missing single-molecule logits')
    result={name:np.empty((n,10),axis.dtype)for name in NAMES}
    for lo in range(0,n,256):
        ix=slice(lo,lo+256)
        direct=api.controls.direct({k:v[ix]for k,v in head.items()},names,posterior[ix])
        for key in NAMES:
            result[key][ix]=axis[api.controls.propose(direct[key])]
    return result


class Independent:
    """Use mean logits for new molecules. Role selection is for diagnostics only."""
    def __init__(self,threads=2,role='mean'):
        if role!='mean'and (type(role)!=int or not 0<=role<4):
            raise ValueError('Expected a single omitted role or mean model')
        self.api=load()
        self.engine=self.api.Forecasts(Path(os.environ['XX'])/HOME,MODEL,threads=threads)
        self.role=role

    def predict(self,smiles,clear,*,batch=16):
        x=self.engine.from_strings(smiles,clear,role=self.role,batch=batch)
        if np.any(x.use&~np.asarray(clear,dtype=bool)):
            raise ValueError('Eligibility cannot be widened')
        orders=rank(self.api,x.axis,x.head,x.names,x.posterior)if len(x.positions)else {}
        return Result(positions=x.positions,use=x.use,axis=x.axis,orders=orders)

