"""Predict from one supplied library using direct and shared-report models.

The public argument clear is an owner-level chemistry approval mask. Results
are returned only for accepted positions. A blocked molecule cannot vote.
"""
from pathlib import Path
from types import SimpleNamespace as Box
import numpy as np
from threadpoolctl import threadpool_limits

import forecast_service20 as origin
import peer_weight20 as peers

DIRECT=Path('models/joint/carrier_raw/025d97ed26c055b4')
MODELS=Path('models/joint/pair_votes/49eb5ff9107bc271')
FORECAST='e8dd7a0cd6a449aa48e52d096b4e3b3d74d2487a55c246cd43925de600a53926'
BINDING='3347a99b1c14535fd18a581aa3c8fad4d87322aa3be971a975c1fb485a2d9bf1'


def bundle(root,version,digest):
    """Locate a pinned model in flat or one-level versioned installation storage."""
    import hashlib
    base = Path(root).resolve() / version
    files = [base / 'index.json', *sorted(base.glob('*/index.json'))]
    choices = []
    for f in files:
        if not f.is_file() or not f.resolve().is_relative_to(base.resolve()):
            continue
        with f.open('rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest() == digest:
                choices.append(f.parent)
    if len(choices) != 1:
        raise ValueError(f'Expected exactly one matching model index for {version.name}')
    return choices[0]

class Library:
    """One original-axis service. Use the four-model mean for new chemistry."""

    def __init__(self,root,*,threads=2,role='mean'):
        root=Path(root).resolve()
        if type(threads)!=int or not 1<=threads<=32:
            raise ValueError('Expected one to 32 CPU threads')
        self.molecule=origin.Forecasts(bundle(root,DIRECT,FORECAST),FORECAST,threads=threads)
        self.chooser=peers.Calibrator(bundle(root,MODELS,BINDING),BINDING,role=role,threads=threads)
        if not np.array_equal(self.chooser.axis,self.molecule.axis):
            raise ValueError('Different receptor axes')
        self.role=role
        self.axis=self.molecule.axis

    def apply(self,f,*,controls=False,compiled=None):
        if self.role!=f.role or not np.array_equal(self.axis,f.axis):
            raise ValueError('Unmatched prediction role or axis')
        if f.use.dtype!=bool or f.use.ndim!=1 or not np.array_equal(np.flatnonzero(f.use),f.positions):
            raise ValueError('Inconsistent approved positions')
        result=Box(orders={},use=f.use,positions=f.positions,axis=self.axis,voters=0)
        n=len(f.positions)
        if n==0:
            return result
        if f.fp.shape!=(n,5,256) or f.fp.dtype!=np.uint8 or len(f.raw)!=n or len(f.neutral)!=n:
            raise ValueError('Inconsistent molecular features')
        with threadpool_limits(1,user_api='blas'),origin.geometry(n,compiled=compiled)as (scan,gram):
            direct=peers.controls.direct(f.head,f.names,f.posterior)
            initial=peers.controls.propose(direct['assigned'])
            graph=peers.controls.links.graph(f.fp,f.raw,f.neutral,initial,find=scan,gram=gram)
            edge=peers.descriptors.features(f.fp,direct,graph)
            calibrated=self.chooser.estimates(edge.traits)
            result.voters=len(graph.g.reference)
            output=peers.scores(direct,graph,edge,calibrated,controls_on=controls)
            if not controls:
                # The unchanged active-sharing service includes its report
                # alternative only with the complete research control panel.
                contact,amount=peers.shape(edge,n,calibrated)
                source,_=peers.aggregate(direct['protein'],contact,amount['reports'])
                output.orders['reports']=peers.ranked(source)
            result.orders={k:self.axis[v]for k,v in output.orders.items()}
            result.evidence=output.evidence
        for k,v in result.orders.items():
            if v.shape!=(n,10) or not np.isin(v,self.axis).all() or (np.diff(np.sort(v,1),axis=1)<=0).any():
                raise ValueError('Invalid ranking for '+k)
        if result.voters<=1:
            for name in ('protein','shared','recall','reports'):
                np.testing.assert_array_equal(result.orders[name],result.orders['molecular'])
        return result

    def predict(self,smiles,clear,*,batch=16,compiled=None,controls=False):
        """Use the entire approved supply. Internal batches only tile the molecular calculation."""
        raw=self.molecule.from_strings(smiles,clear,batch=batch,role=self.role)
        return self.apply(raw,controls=controls,compiled=compiled)
