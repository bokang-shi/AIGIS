"""Bound the lifetime of the four immutable exact-neighbour mappings.

The public implementation keeps all mappings live through molecular scoring.
Here one mapping is open during a synchronous native search. Only the materialized
integer IDs and similarities leave the access scope. There is no quantization.
"""
from contextlib import contextmanager
from pathlib import Path
from copy import copy
import argparse
import numpy as np
from contract20 import need
from encode20 import Encoder

class Index:
    def __init__(self,triple):
        self.size,old,self.counts=triple
        need(isinstance(old,np.memmap)and old.mode=='r'and old.flags.c_contiguous,'Read-only search mapping required')
        need(old.dtype==np.uint64 and old.shape==(5,(self.size+15)//16,32,16),'Unexpected search layout')
        self.file=Path(old.filename).resolve(strict=True)
        self.identity=self.stat()
        self.layout=(tuple(old.shape),old.dtype.str,old.offset)
        # Drop the initial handle only after its owner drops the reference.
        # Explicit closing only occurs for mappings exclusively owned here.
    def stat(self):
        s=self.file.stat()
        return (s.st_size,s.st_mtime_ns,s.st_ino)
    @contextmanager
    def opened(self):
        need(self.identity==self.stat(),'Neighbour reference changed')
        ref=np.load(self.file,mmap_mode='r',allow_pickle=False)
        try:
            need((tuple(ref.shape),ref.dtype.str,ref.offset)==self.layout,'Neighbour layout changed')
            yield (self.size,ref,self.counts)
        finally:
            ref._mmap.close()

class Search:
    def __init__(self,refs,reference,threads):
        need(tuple(refs)==('B','C','P23'),'Unexpected source inventory')
        self.refs={key:Index(old)for key,old in refs.items()}
        self.reference=Index(reference)
        self.threads=threads
        self.last=None
    def __call__(self,five):
        from aigis.phase15._stack import rapid,library36
        need(five.ndim==3 and five.shape[1:]==(5,256) and five.dtype==np.uint8 and len(five)>0,
             'A five-view molecular query is required')
        need((five[:,0]!=0).any(1).all(),'Empty Morgan input')
        hits={}
        for name,index in self.refs.items():
            with index.opened()as ref:
                value=library36.hits(ref,five,self.threads)
                need(all(not np.shares_memory(v,ref[1])for v in value.values()),'Borrowed neighbour output')
                hits[name]=value
        with self.reference.opened()as ref:
            ix,sim=rapid.search(ref,five,192,self.threads,2,True)
            need(not np.shares_memory(ix,ref[1])and not np.shares_memory(sim,ref[1]),'Borrowed broad search output')
        wide=dict(index=np.concatenate([ix[:,-1],ix[:,0,:32]],axis=1),
                   sim=np.concatenate([sim[:,-1],sim[:,0,:32]],axis=1),
                   nearest=sim[:,0,0]/(2.-sim[:,0,0]))
        self.last=hits,wide
        return hits,wide

class BoundedEncoder(Encoder):
    def __init__(self,config,*,event=None):
        super().__init__(config,event=event)
        b=self.default.branches
        self.search=Search(b.refs,b.reference,b.threads)
        small=copy(b)
        small.refs=None;small.reference=None
        small.retrieve=self.search
        self.default.branches=small
        del b
        self.event('on-demand memory maps enabled')

def main():
    from emit20 import run,load_lines
    from contract20 import Config
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True)
    p.add_argument('--input',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--launch',action='store_true')
    p.add_argument('--held',type=int,choices=range(4))
    p.add_argument('--compare',action='store_true')
    p.add_argument('--variable',action='store_true')
    p.add_argument('--width',type=int,default=0)
    p.add_argument('--headroom',type=float,default=7.3)
    args=p.parse_args()
    need(0<=args.width<=160,'Bad width')
    config=Config.read(args.config)
    if args.held is not None:config=config.role(args.held)
    return run(config,load_lines(args.input),args.output,launch=args.launch,paired=args.compare,
         fixed=not args.variable,host_gib=args.headroom,free_gib=2.,
         throughput_width=args.width,make=BoundedEncoder)
if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1,user_api='blas'):main()

