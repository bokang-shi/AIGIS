"""Resident signed historical recognition views for the H worker.

Only immutable donor embeddings are retained. The individual query procedure,
target order, fixed 256-row physical product, quantization and chunk-level
selection all use the signed reference code, including the handling of rows
without a language representation.
"""
import sys
import time
import numpy as np
from contract20 import need,check

READ='1ddabd71581a0494decd49641846897bb95ddd65b49b0f427bbce71e14cc3b01'
OWNER='94e7926f5b524a9f99f5b0032cb59a85af9304b60e4f90c8dee672267cdc3e66'


class HistoricalViews:
    def __init__(self,reference):
        import torch
        impl=sys.modules[type(reference).__module__]
        check(impl.__file__,READ,lf=True)
        need(type(reference)is impl.Donors and str(reference.device)=='cpu' and
             (impl.CHUNK,impl.QBLOCK,impl.HISTORY)==(1024,256,481044),'Unexpected donor layout')
        self.impl=impl
        self.roster=reference.roster
        self.device=reference.device
        self.inputs=tuple(reference.inputs)
        self.mean=reference.mean
        self.maps=[torch.as_tensor(v,device=self.device)for v in reference.maps]
        self.parts=[]
        self.bytes=0
        counts=np.zeros(impl.HISTORY,'i2')
        started=time.monotonic()
        with torch.inference_mode(),impl.precision():
            for j,(ids,raw) in enumerate(reference.batches()):
                order=np.argsort(ids)
                ids=ids[order]
                data=impl.prepare(raw[order],self.mean)
                np.add.at(counts,ids,1)
                for lo in range(0,len(data),impl.CHUNK):
                    sl=slice(lo,lo+impl.CHUNK)
                    keys=torch.as_tensor(ids[sl],dtype=torch.long,device=self.device)
                    donor,valid=impl.views(torch.as_tensor(data[sl],device=self.device),self.maps)
                    self.bytes+=sum(z.numel()*z.element_size()for z in (*donor,valid,keys))
                    self.parts.append((j,keys,donor,valid))
        need(np.all(counts==1),'Incomplete historical projection')
        self.elapsed=time.monotonic()-started

    def __call__(self,graph,text,*,progress=None):
        import torch
        src=self.impl
        w=src.QBLOCK
        n=len(graph)
        src.finite(graph,(n,src.DG),'graph embeddings')
        src.finite(text,(n,src.DL),'language embeddings')
        need(0<n<=w and np.all(np.any(graph!=0.,axis=1)),'Expected one supported query tile')
        for path,size,stamp in self.inputs:
            stat=path.stat()
            need(size==stat.st_size and stamp==stat.st_mtime_ns,'Historical asset changed')
        query=np.zeros((w,src.WIDTH),'f')
        query[:n,:src.DG]=graph
        query[:n,src.DG:]=text
        src.prepare(query,self.mean)
        start=time.monotonic()
        with torch.inference_mode(),src.precision():
            vectors,present=src.views(torch.as_tensor(query,device=self.device),self.maps)
            best=[torch.full((w,src.TOP),-2**55,dtype=torch.long,device=self.device)for _ in src.VIEWS]
            visited=0
            for i,(batch,keys,refs,mask)in enumerate(self.parts):
                for c in range(3):
                    best[c]=src.add(vectors[c],refs[c],keys,best[c],mask if c==2 else None)
                visited+=len(keys)
                if progress is not None and batch%32==0 and (
                   i==len(self.parts)-1 or self.parts[i+1][0]!=batch):
                    progress(batch,visited,round(time.monotonic()-start,2))
            need(visited==src.HISTORY,'Incorrect reference count')
            values={}
            for i,k in enumerate(src.VIEWS):
                key=torch.sort(best[i][:n],dim=1,descending=True).values
                ix=(-key)%src.QUANT
                similarity=((key+ix)//src.QUANT).float()/src.QUANT
                valid=present[:n].cpu().numpy()if i==2 else np.ones(n,bool)
                values[k]=src.Neighbours(ix.int().cpu().numpy(),similarity.cpu().numpy(),valid)
            result=src.Search(self.roster,values)
            result.check(n,self.roster)
            return result


def stage(session):
    """Return the original internal reader of this isolated process only."""
    current=session.model.base.engine.previous.stage
    owner=sys.modules[type(current).__module__]
    check(owner.__file__,OWNER,lf=True)
    need(type(current)is owner.Candidate and current.fold==0,'Unexpected acquisition model')
    return current


def activate(session):
    current=stage(session)
    current.reference=HistoricalViews(current.reference)
    return current.reference
