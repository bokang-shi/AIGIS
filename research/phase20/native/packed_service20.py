"""Packed common-bit counts for the two existing CPU molecular lookups.

The binarized inner product is an integer in [0,2048]. All postprocessing
remainders stay in float32 with the same widths, chunk sizes, thresholds,
and (different) tie rules as each of the upstream implementations.
"""
from pathlib import Path
from copy import copy
from dataclasses import dataclass
import ctypes as ct
import os
import sys
import subprocess
import tempfile
import numpy as np
from contract20 import need,check

SOURCE='7a376fa5216de9e6286eacffcb8c66719e34b96cc35de9d6b03aeccd3260750b'
REF='3143bb7e5b21853528f69041fcc546cf323bbde38365661cee6aacb338125929'
OLDER='fdb22e5370d452e2ab9d0bf9cf5a61026c00521bc02f00bee39572306b0da316'
LIBRARY='448e93b7642fc252a9cd9f72da468d4833d67ebda1ca131019257b5e097ff99c'
SUPPORT='8287f043529b85d4adabe8301c92f961da391983f1032f894eedc5886fe01d14'
BYTE=1280
K=384
CHUNK=45056


def activate():
    """Build the checked binary in an isolated temporary folder on Linux."""
    source=check(Path(__file__).with_name('packed_intersection20.cpp'),SOURCE,lf=True)
    need(sys.platform.startswith('linux'),'Packed search requires a Linux CPU worker')
    with tempfile.TemporaryDirectory(prefix='aigis20-')as work:
        binary=Path(work)/'counts.so'
        subprocess.run(['g++','-std=c++17','-O3','-fopenmp','-fno-fast-math','-ffp-contract=off',
                        '-march=native','-shared','-fPIC',str(source),'-o',str(binary)],
                       cwd=work,check=True,stdin=subprocess.DEVNULL)
        lib=ct.CDLL(str(binary))
    d,i=ct.c_void_p,ct.c_int
    lib.totals.argtypes=(i,d,d,i)
    lib.counts.argtypes=(i,i,d,d,d,d,d,d,i)
    lib.counts.restype=lib.totals.restype=None
    return lib


def validate(x):
    need(isinstance(x,np.ndarray)and x.shape==(len(x),5,256)and x.dtype==np.uint8 and
         len(x)>0 and len(x)<10**7,'Expected packed five-view chemistry')
    return np.ascontiguousarray(x)


def take(a,j):return np.take_along_axis(a,j,axis=1)


def rapid_order(total):
    """Select by unscaled response sum, with the lower donor address breaking ties."""
    n,k=total.shape
    need(k>=224,'Incomplete response pool')
    # A partition threshold alone does not define the set of tied rows.
    indices=np.empty((n,224),'i4')
    for i,row in enumerate(total):
        cutoff=np.partition(row,k-224)[k-224]
        above=np.flatnonzero(row>cutoff)
        tied=np.flatnonzero(row==cutoff)[:224-len(above)]
        selected=np.concatenate((above,tied))
        indices[i]=selected[np.argsort(-row[selected],kind='stable')]
    return indices,take(total,indices)*np.float32(.2)


class Packed:
    def __init__(self,binary,reference,threads):
        need(type(threads)is int and 0<threads<=64,'Invalid thread count')
        self.threads=threads
        self.kernels=binary
        self.packed=validate(reference)
        self.sum=self.total(self.packed)

    def total(self,x):
        values=np.empty((len(x),5),'f')
        self.kernels.totals(len(x),x.ctypes.data,values.ctypes.data,self.threads)
        return values

    def products(self,x,cc,lo,hi,dots,score):
        n,m=len(x),hi-lo
        need(x.flags.c_contiguous and x.dtype==np.uint8 and x.nbytes==n*BYTE and
             cc.dtype==np.float32 and cc.flags.c_contiguous and cc.shape==(n,5)and
             0<=lo<hi<=len(self.packed)and m<=CHUNK and n<=384,'Bad tile dimension')
        hits=np.empty((5,n,m),'f')if dots else None
        response=np.empty((n,m),'f')if score else None
        self.kernels.counts(n,m,x.ctypes.data,self.packed[lo:].ctypes.data,cc.ctypes.data,
                            self.sum[lo:].ctypes.data,hits.ctypes.data if dots else None,
                            response.ctypes.data if score else None,self.threads)
        return hits,response

    def run(self,query,*,multiplication=True,score=False):
        import torch
        x=validate(query)
        d=len(self.packed)
        n=len(x)
        need(d>=K and n<=384 and torch.get_default_dtype()==torch.float32 and
             not torch.is_autocast_enabled('cpu')and(multiplication or score),
             'Wrong CPU arithmetic or input size')
        cc=self.total(x)
        if multiplication:
            q=torch.from_numpy(cc)
            peaks=torch.full((n,K),-1.,device='cpu')
            cols=torch.full((n,K),-1,dtype=torch.int32,device='cpu')
        if score:all_scores=np.empty((n,d),'f')
        for i in range(0,d,CHUNK):
            hi=min(i+CHUNK,d)
            hits,response=self.products(x,cc,i,hi,multiplication,score)
            if score:all_scores[:,i:hi]=response
            if multiplication:
                rc=torch.from_numpy(self.sum[i:hi])
                z=torch.zeros((n,hi-i),device='cpu')
                for p in range(5):
                    dot=torch.from_numpy(hits[p])
                    z.addcdiv_(dot,(q[:,p,None]+rc[None,:,p]).clamp_min_(1.),value=.4)
                z.masked_fill_(z>.999999,-1.)
                v,j=torch.topk(z,min(K,z.shape[1]),1,sorted=False)
                c=torch.cat((cols,j.int()+i),1)
                peaks,selected=torch.topk(torch.cat((peaks,v),1),K,1)
                cols=c.gather(1,selected)
        answer=()
        if multiplication:
            need(not(peaks<0).any().item(),'Insufficient eligible neighbours')
            answer=(cols.numpy(),peaks.numpy())
        if score:answer+=rapid_order(all_scores)
        return answer


class Response:
    def __init__(self,backend,reference,threads):
        self.anchor=Packed(backend,reference.packed,threads)
        self.extra=Packed(backend,reference.broad,threads)

    def search(self,five,device='cpu'):
        need(str(device)=='cpu','CPU only')
        ids,sim,found,value=self.anchor.run(five,score=True)
        extra=self.extra.run(five,multiplication=False,score=True)
        choices=[]
        scores=[]
        for offset,bank,(hits,raw) in [(0,self.anchor,(found,value)),(len(self.anchor.packed),self.extra,extra)]:
            raw[(bank.packed[hits,0]==five[:,None,0]).all(2)]=-2
            p=np.argsort(-raw,axis=1,kind='stable')[:,:128]
            choices.append(take(hits,p)+offset)
            scores.append(take(raw,p))
        indices=np.hstack(choices)
        weights=np.hstack(scores).astype('f')
        rank=np.lexsort((indices,-weights),axis=1)[:,:128]
        chosen=take(indices,rank)
        similarity=take(weights,rank)
        need(not (similarity<0).any()and (np.diff(np.sort(chosen,axis=1),axis=1)>0).all(),
             'Invalid response lookup')
        return ids,sim,chosen,similarity


@dataclass(frozen=True)
class CompressedMemory:
    original: object
    challenge: object
    index: Packed

    def compute(self,slate,batch,graph,language,model,*,source=None):
        from aigis.phase17 import memory
        h=self.original
        need(self.challenge is not None,'Review stage did not install its challenge adapter')
        from panel_support20 import request_votes
        votes=request_votes(h,slate.ids,batch.fp,graph,language)
        index,similarity=self.index.run(batch.fp)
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


def install(session,threads):
    """Replace only methods on this session's private owners, never a shared module."""
    from aigis.phase15._stack import rapid
    from aigis.phase17 import neighbours
    import panel_support20 as established
    import fixed_views20 as views
    for module,digest in [(established,SUPPORT),(rapid,OLDER),(neighbours,REF)]:
        check(module.__file__,digest,lf=True)
    kernel=activate()
    node=views.stage(session)
    archive=node.memory.archive
    owner=sys.modules[type(archive).__module__]
    check(owner.__file__,LIBRARY,lf=True)
    need(type(archive)is owner.Library and archive is node.library and len(archive.packed)==658360
         and len(archive.broad)==743295,'Unexpected historical search')
    response=Response(kernel,archive,threads)
    local=copy(archive)
    local.search=response.search
    node.memory.archive=local
    review=session.engine._refinement
    for stack in (review.primary,review.secondary):
        previous=stack.transfer
        need(type(previous)is established.RowMemory and str(previous.original.device)=='cpu',
             'Expected the H review protocol on CPU')
        bank=Packed(kernel,previous.original.packed,threads)
        stack.transfer=CompressedMemory(previous.original,previous.challenge,bank)
    return response
