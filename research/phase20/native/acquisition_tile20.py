"""Share historical buffer conversion while preserving isolated arithmetic.

One immutable donor block is converted from binary16 to binary32 at a time.
The scoring calls still consist of one query and the unchanged donor tile.
No repeated copy is kept across requests or stored on disk.
"""
from copy import copy
import numpy as np
from contract20 import need, check
import acquisition_fields20 as isolated
from acquisition_fields20 import (OPERATION, check_smiles, check_encoder, metadata, SOURCES,
    RDKIT, ALGORITHM, POPULATION, STAGED, contract, bridge)

CPU_METHOD='acquisition-isolated-blocks'
PREVIOUS='51ccfd5467d6cfe1927994b2c6cc3f12ac393dc0ee8d1553c2c1b55826fe67d7'
REFERENCE='4f717039de9582b1be9bcc4ed59f917735f126d3dc2b0700ff6f5134b88124e8'
DONORS=8192
OFFER=32


def tile(query,matrix):
    """Same dimensions and dtype boundaries as capture_search20.multiply on one row."""
    import torch
    need(query.ndim==2 and matrix.shape[1]==query.shape[1] and query.device.type=='cpu'
         and matrix.flags.c_contiguous and matrix.dtype==np.float16,'Unexpected representation')
    n=len(query)
    need(0<n<=OFFER,'Invalid staging width')
    scores=torch.empty((n,len(matrix)),dtype=torch.float16)
    q=query.float().contiguous()
    for lo in range(0,len(matrix),DONORS):
        sl=slice(lo,lo+DONORS)
        # The temporary copy also prevents writes to a read-only memory map.
        ref=torch.from_numpy(np.array(matrix[sl],copy=True,order='C')).float()
        for j in range(n):
            scores[j:j+1,sl]=q[j:j+1]@ref.T
    return scores


def one(model,ids,primary,learned,graph,support):
    import torch
    r=torch.as_tensor(ids,dtype=torch.long)
    contrast=.62*learned+.38*graph
    combined=primary.clone()
    combined.mul_(.55).add_(learned,alpha=.45)
    a,b=zip(*(model.measure(sc,r)for sc in (contrast,combined,primary)))
    full=np.stack(a,axis=-1)
    rare=np.expm1(np.minimum(support,15))
    shrink=1.-.70*np.sqrt((rare+1.)/(rare+64.))
    excess=(full[:,1]-.20*full[:,2]+.18*full[:,3]-.7)*shrink[:,:,None]
    x=np.clip(excess.mean(axis=2),-2.,4.5)
    evidence=dict(selected=np.stack(b,axis=-1),signed=full[:,3],excess=excess)
    return x,evidence


def compute(model,packed,graph,text,ids,support,*,audit=None):
    """The only batched state is the staging of historical matrix multiplication."""
    import torch
    import capture_search20 as ref
    need(not torch.is_autocast_enabled('cpu') and ids.shape==(len(packed),72)
         and len(ids)>0 and support.shape==ids.shape and ids.min()>=-1
         and ids.max()<ref.pop.WIDTH and tuple(ref.ARMS)==('contrast','combined','ecfp'),
         'Invalid native ranking or mixed arithmetic')
    values=[]
    with torch.inference_mode():
        for lo in range(0,len(ids),OFFER):
            rows=[slice(j,j+1)for j in range(lo,min(len(ids),lo+OFFER))]
            vectors=[model.encode(packed[sl],graph[sl],text[sl])for sl in rows]
            l=tile(torch.cat([v[1]for v in vectors]),model.library['learn'])
            g=tile(torch.cat([v[0]for v in vectors]),model.library['graph'])
            for j,sl in enumerate(rows):
                binding=slice(j,j+1)
                part=model.bits(packed[sl])
                response,detail=one(model,ids[sl],part,l[binding],g[binding],support[sl])
                if audit is not None:
                    audit(model,sl,packed,graph,text,ids,support,response,detail)
                model.last=detail
                values.append(response)
    return np.concatenate(values,axis=0)


def install(agent,*,audit=None):
    """Attach to an initialized session after row-isolated reader selection."""
    import capture_search20 as reference
    check(isolated.__file__,PREVIOUS)
    check(reference.__file__,REFERENCE)
    raw=agent.capture.excess
    need(type(raw)is reference.Finite and 'score'not in raw.__dict__,
         'A single unmodified finite reference is required')
    target=copy(raw)
    target.score=lambda *a:compute(raw,*a,audit=audit)
    agent.capture.excess=target


class Session(isolated.ordinary.Session):
    """Same raw molecular bridge, membership, aliases and frozen configuration as H."""
    def __init__(self,config):
        check(isolated.__file__,PREVIOUS)
        check(isolated.ordinary.__file__,isolated.SOURCE)
        super().__init__(config)
        isolated.bind(self,split_finite=False)
        install(self)
