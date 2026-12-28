"""Raw only. Restore phase XVII Local effects over the population E encoder.

Historical ordering is an approximation. Parameters include coefficients
selected on all development outcomes, unsuitable for external efficacy claims.
The service requires the private research installation and no result table.
"""
from pathlib import Path
from types import SimpleNamespace
import os

import numpy as np

import population_projected20 as ordinary
from population_projected20 import (
    OPERATION, check_smiles, check_encoder, metadata, SOURCES, RDKIT,
    ALGORITHM, POPULATION, STAGED, contract, bridge,
)
from contract20 import need, check

CPU_METHOD = 'reconstructed-acquisition-complete'
SOURCE = 'b4dda38c7296a2d29f3b53ce91a3f8599fbd3855b9b35e0a51d75998e8969755'
POP_SIGNATURE = '8d544bc18d5ad46274454233c8b3e0fd5c9937120e7bee38324dd8c70d951a6f'


from fresh_prior20 import Capture,token
from capture_study20 import Studies
from fresh_donors20 import OtherStudies,HISTORY
from capture_ordinal20 import Threshold


def _late(h):
    """A derived view of the later-clock donor subset; no incoming IDs."""
    from aigis.phase15.witness.history import History, TARGETS
    indices=np.flatnonzero(h.bank==0)
    need(len(indices)==18324 and len(h)==21856,'Wrong donor clocks')
    key=h.key
    row,col=divmod(key,TARGETS)
    used=h.bank[row]==0
    address=np.searchsorted(indices,row[used])
    np.testing.assert_array_equal(indices[address],row[used])
    fields={name:getattr(h,name)[indices] for name in
            ('fp','broad','general','heads','group','fold','bank','pos','neg')}
    return History(**fields,leader=h.leader[used],front=h.front[used],
                   key=(address*TARGETS+col[used]).astype(key.dtype),
                   eligible=h.eligible,support=h.support,graphs=h.graphs)


def _profiles(session):
    """Locate the common historical data in the verified research environment."""
    work=session.runner.OPS
    frozen=Path(os.environ['AIGIS_NATIVE_PRIOR'])
    return work/'resources',work/'phase17/input',work/'private/r16/core',frozen


def install(session,*,population=None,signature=None):
    from aigis.phase15.witness.predict import Witness
    from aigis.phase17.local import Local
    from aigis.phase17.memory import Transfer
    source=session.engine
    model=source._refinement.primary.transfer
    if not isinstance(model,Transfer):
        from panel_support20 import RowMemory
        need(type(model)is RowMemory,'Wrong projection engine')
        model=model.original
    need(isinstance(model,Transfer) and not isinstance(model.studies,Studies),'Wrong installation')
    root,bank,legacy,parameters=_profiles(session)
    fold=session.fold
    need(fold is None,"Do not bind an omitted role in the fresh adapter")
    need(session.mode=='frozen' and isinstance(model.witness,Witness) and
         isinstance(model.local,Local),'Full historical weights required')
    current=model.witness
    check(root/'phase15_promotion_2026-12-20/witness/full/history.npz',HISTORY)
    hx=current.history
    ref=_late(hx)
    model.witness=SimpleNamespace(history=hx,readers={'donor':current.reader},
                donors=np.unique(token(hx.fp)),trees=current.trees,policy=current.policy)
    local=model.local
    history=Studies(model.studies,root)
    others=OtherStudies(root,legacy,parameters,ref,fold=fold)
    ordinal=Threshold(root,bank/'measured.npy',parameters/'ordinal.npz',
                      fold=fold,threads=session.threads)
    need((population is None)==(signature is None),'Missing projection manifest')
    contrast=None
    if population is not None:
        from capture_search20 import Finite
        contrast=Finite(root,bank,Path(population),signature,threads=session.threads)
    active=Capture(source,model.witness,local,history,others,excess=contrast,threshold=ordinal)
    model.studies=history
    model.local=active
    return active


class Session(ordinary.Session):
    """Full-history ranker with finite-population comparison for new inputs."""
    finite = True

    def __init__(self, config):
        mode=config.mode if hasattr(config,"mode") else config.get("mode","frozen")
        role=config.fold if hasattr(config,"fold") else config.get("fold")
        need(mode=="frozen" and role is None,"Only new full-history requests are supported")
        check(ordinary.__file__, SOURCE)
        super().__init__(config)
        need(self.mode=='frozen' and self.fold is None,
             'This service issues fresh full-history predictions only')
        extra={}
        if self.finite:
            home=Path(os.environ['AIGIS_NATIVE_REFERENCE'])
            extra.update(population=home,signature=POP_SIGNATURE)
        self.capture = install(self, **extra)


class Ordinal(Session):
    """Explicit omission of the finite-library component for cost comparisons."""
    finite = False
