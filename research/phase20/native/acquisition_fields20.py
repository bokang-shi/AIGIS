"""Fresh F with selected continuous chemistry operations evaluated per molecule.

Independent molecules share immutable history and its precomputed matrices.
The within-library consensus always receives the complete request separately.
No development addresses, precomputed answers, or library-dependent fitting.
"""
from copy import copy
import numpy as np
from contract20 import check, need
import acquisition_reader20 as ordinary
from acquisition_reader20 import (OPERATION, check_smiles, check_encoder, metadata, SOURCES,
    RDKIT, ALGORITHM, POPULATION, STAGED, contract, bridge)

SOURCE='cf42bdd17db989f4b0208c76b2b7ba49cbd4ed87cdbf1b26e8620c35126e0f1b'
CPU_METHOD='acquisition-isolated-chemistry'


def emit_signed(model,batch,graph,text,ids):
    parts=[]
    for i in range(len(ids)):
        sl=slice(i,i+1)
        piece=batch.take([i])
        parts.append(model.lookup(piece,graph[sl],text[sl],ids[sl]))
    return np.concatenate(parts,axis=0)


def emit_finite(model,fp,graph,text,ids,support):
    result=[]
    for i in range(len(ids)):
        sl=slice(i,i+1)
        result.append(model.score(fp[sl],graph[sl],text[sl],ids[sl],support[sl]))
    return np.concatenate(result,axis=0)


def bind(session,*,split_signed=True,split_finite=True,verify=None):
    """Keep one active service per worker. Optional audit sees fresh results only."""
    from capture_search20 import Finite
    from fresh_donors20 import OtherStudies
    cap=session.capture
    need(type(cap.other)is OtherStudies and type(cap.excess)is Finite,'Incorrect acquisition implementation')
    signed=cap.other
    finite=cap.excess
    def compute(name,fn,raw,args):
        value=fn(*args)
        if verify is not None:
            verify(name,value,raw(*args))
        return value
    if split_signed:
        target=copy(signed)
        target.lookup=lambda *args:compute('study',lambda *a:emit_signed(signed,*a),signed.lookup,args)
        cap.other=target
    if split_finite:
        target=copy(finite)
        target.score=lambda *args:compute('finite',lambda *a:emit_finite(finite,*a),finite.score,args)
        cap.excess=target


class Session(ordinary.Session):
    def __init__(self,config):
        check(ordinary.__file__,SOURCE)
        super().__init__(config)
        bind(self)
