"""Bounded staging of frozen C, P23 and W graph rows for independent requests.

Lookup addresses refer only to installed historical donor molecules. There is
no persistent query cache. Each molecule keeps its own reference populations,
numerical sub-blocks and summation order. The union determines which rows
must be physically read, never the model's inputs.
"""
from pathlib import Path
import numpy as np
from contract20 import check,need

SOURCE='d3b81a47658d6be8909e82c543fd13b93db0fcd926615ff9bf452dd135eafc69'
ENGINE='1b374a7aace6c1005eab62076dea96720a4a4277fe0a48ef82667c909fa277a0'
WIDTH=2048
ITEM_BYTES=WIDTH*4
GiB=2**30

def ids_needed(rows,t):
    covered=np.zeros(2637,bool)
    covered[t]=True
    retained=rows[:,0][covered[rows[:,1]]]
    return np.unique(retained)

def order_cp(mapping,ids):
    """Preserve the archived C rows followed by locally sorted P23 blocks."""
    cutoff=np.searchsorted(ids,len(mapping['raw']))
    for i in range(0,cutoff,WIDTH):
        yield ids[i:min(cutoff,i+WIDTH)]
    patent=ids[cutoff:]
    if len(patent):
        lookup=mapping['pat'][patent-len(mapping['raw'])]
        order=np.argsort(lookup)
        loc=lookup[order]
        for start in np.unique(loc//WIDTH)*WIDTH:
            left,right=np.searchsorted(loc,[start,start+WIDTH])
            yield patent[order[left:right]]

def order_w(ids):
    for i in range(0,len(ids),WIDTH):
        yield ids[i:i+WIDTH]

class Rows:
    """Dense payload, sparse sorted addresses. No dtype conversion."""
    def __init__(self,engine,ids,stream):
        import torch
        self.engine=engine
        self.ids=ids
        need(ids.ndim==1 and np.all(np.diff(ids)>0),'Unordered historical keys')
        self.block=torch.empty((len(ids),WIDTH),dtype=torch.float32,device=engine.device)
        seen=np.zeros(len(ids),bool)
        for row,data in stream:
            j=self.locate(row)
            need(not seen[j].any() and np.unique(j).size==len(j),'Repeated historical graph')
            seen[j]=True
            tensor=engine.as_tensor(data)
            need(tensor.shape==(len(j),WIDTH) and tensor.dtype==torch.float32,
                 'Graph rows must be full precision')
            self.block.index_copy_(0,engine.as_tensor(j.astype('i8')),tensor)
        need(seen.all(),'Missing historical graph')

    def locate(self,ids):
        i=np.searchsorted(self.ids,ids)
        need((i<len(self.ids)).all() and np.array_equal(self.ids[i],ids),
             'Out-of-scope historical graph')
        return i

    def take(self,parts):
        for row in parts:
            i=self.locate(row)
            yield row,self.block.index_select(0,self.engine.as_tensor(i.astype('i8')))

class Archive:
    def __init__(self,engine):
        from aigis.phase15.molecular import evidence,engine as impl
        check(evidence.__file__,SOURCE,lf=True)
        check(impl.__file__,ENGINE,lf=True)
        self.ev=evidence
        self.owner=engine
        self.mapping,self.cp=evidence.cp_rows(engine.assets)
        self.w=evidence.broad_rows(engine.assets,False)
        need(self.cp.shape==(763951,3) and self.w.shape==(1735061,3),
             'Unexpected historical population')
        for z in (self.cp,self.w):
            need(z[:,0].min()>=0 and z[:,1].min()>=0 and z[:,1].max()<2637,'Unknown donor target')

    def groups(self,targets,budget):
        """Split physically if the union is too large. Abstain if even one overflows."""
        def subset(start,stop):
            known=np.unique(np.concatenate(targets[start:stop]))
            need(known.dtype.kind in 'iu' and known.min()>=0 and known.max()<2637,'Invalid nominees')
            a=ids_needed(self.cp,known);b=ids_needed(self.w,known)
            size=(len(a)+len(b))*ITEM_BYTES
            if size>budget:
                middle=(start+stop)//2
                need(middle>start,'Requested singleton exceeds graph staging capacity')
                yield from subset(start,middle)
                yield from subset(middle,stop)
            else:
                yield start,stop,a,b
        yield from subset(0,len(targets))

    def stage(self,a,b):
        engine=self.owner
        def read_w():
            for row in order_w(b):
                yield row,engine._w_graph[row]
        cp=Rows(engine,a,self.ev.measured_graphs(engine.assets,self.mapping,a))
        w=Rows(engine,b,read_w())
        return cp,w

    def project(self,rows,raw_graph,q,t):
        """Exact replacement for aggregate(...,early=False) on a single query."""
        ev=self.ev;owner=self.owner
        need(len(raw_graph)==1 and not q.any()and len(q)==len(t),'Expected one molecular input')
        cp,w=rows
        with ev.matmul('highest'):
            query=ev.normalise(owner.as_tensor(raw_graph),owner.normalisation['graph'])
            left,lc=ev._aggregate(owner,query,q,t,self.cp,4,
                      lambda ix:cp.take(order_cp(self.mapping,ix)))
            right,rc=ev._aggregate(owner,query,q,t,self.w,2,
                      lambda ix:w.take(order_w(ix)))
            return left,lc,right,rc
