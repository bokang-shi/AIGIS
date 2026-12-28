"""Batch exact bit retrieval, retaining one-row latent memories and projections."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import panel_tiles20 as panel
from contract20 import need,check
OPERATION=panel.OPERATION
bridge=panel.bridge
ALGORITHM='cpu-scalar-view-support-v1'
PINS={
 'memory':'20e5b37ad617a2ce25399b08eb1115467f4d371bb6056c4243c5e9ecf72c4ec7',
 'competition':'5a9ed23bb43ff9a52d09fb4a3ab6d3ea5dc4399a3abffd2651e4c14363f16ef6',
 'neighbours':'3143bb7e5b21853528f69041fcc546cf323bbde38365661cee6aacb338125929',
 'local':'cb766b01094ce00678a32ad696352b4da3e28b74d0079eb432dc951491026f3a',
 'anchored':'9fa6beee07ac846a39ec77b78c30724c876f5fe0bd6c1abd4bec3fc4a25140e4',
 'studies':'813d07f7be08eec1d17fbbae0a216bd826a90233e92ef04c2b1de62e91ce0105'}

def gather(values):
    x=values[0]
    if isinstance(x,dict):
        need(all(set(v)==set(x) for v in values),'Inconsistent comparison dictionary')
        return {k:gather([v[k] for v in values])for k in x}
    if isinstance(x,tuple):
        return tuple(gather(v)for v in zip(*values,strict=True))
    need(isinstance(x,np.ndarray)and x.shape==(1,72)and
         all(v.shape==x.shape and v.dtype==x.dtype for v in values),'Unexpected support geometry')
    return np.concatenate(values,axis=0)

def request_votes(engine,ids,packed,graph,text):
    from aigis.phase17 import memory,competition
    values=[]
    for j in range(len(ids)):
        row=slice(j,j+1)
        vectors=memory.molecular_views(engine.net,packed[row],graph[row],text[row],engine.device,extra=True)
        ix,sim=memory.search(vectors[:4],engine.embeddings[:4])
        hist=engine.history
        ml=memory.support(ix,sim,hist.pos,hist.neg,ids[row])
        rest=competition.other_votes(vectors,engine.embeddings,hist,ids[row])
        need('multiview'not in rest,'Unexpected vote substitution')
        values.append(dict(rest,multiview=ml))
    return gather(values)

@dataclass(frozen=True)
class RowMemory:
    original: object
    challenge: object

    def compute(self,slate,batch,graph,language,model,*,source=None):
        from aigis.phase17 import memory
        h=self.original
        need(self.challenge is not None,'Review stage did not install its challenge adapter')
        votes=request_votes(h,slate.ids,batch.fp,graph,language)
        index,similarity=memory.retrieve(batch.fp,h.packed,device=h.device)
        evidence=h.studies.contrasts(index,similarity,slate.ids)
        challenge=self.challenge.utility(slate,batch.article,model,votes,evidence)
        common=(slate,batch.article,model,votes['multiview'],evidence)
        if h.local is not None:
            need(h.witness is not None and source is not None,'Missing calibrated pharmacology input')
            fitted=h.local.apply(batch,slate,h.witness,source)
            result=h.local.anchor(*common,*fitted)
        elif h.witness is not None:
            from aigis.phase17 import anchored
            result=anchored.anchor_votes(*common,anchored.live_witness(batch,slate,h.witness))
        else:
            result=memory.decide(*common)
        return (*result,challenge)

class Session(panel.Session):
    def __init__(self,config):
        super().__init__(config)
        from aigis.phase17 import memory
        folder=Path(memory.__file__).resolve().parent
        for name,pin in PINS.items():check(folder/(name+'.py'),pin,lf=True)
        review=self.engine._refinement
        for stack in (review.primary,review.secondary):
            old=stack.transfer
            need(type(old)is memory.Transfer,'Unexpected memory implementation')
            stack.transfer=RowMemory(old,old.challenge)
