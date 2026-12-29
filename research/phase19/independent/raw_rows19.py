"""A stat-guarded read-only W graph accessor with at most one live mapping per request."""
from pathlib import Path
import os,json,hashlib,gc,time
import numpy as np

class Blocks:
    def __init__(self,authenticated,query_size=2048):
        if not isinstance(authenticated,np.memmap) or authenticated.mode!='r':raise TypeError('read-only map required')
        assert authenticated.ndim==2 and authenticated.shape[1]==2048 and authenticated.dtype==np.dtype('<f4')
        assert authenticated.flags.c_contiguous and not authenticated.flags.writeable
        self.path=Path(authenticated.filename).resolve()
        self.shape=tuple(authenticated.shape)
        self.dtype=authenticated.dtype
        self.offset=int(authenticated.offset)
        self.verified=self.stat()
        self.query_size=query_size;self.reads=0;self.rows=0;self.highest=0
        assert self.verified[0]==self.offset+int(authenticated.nbytes)
    def stat(self):
        s=self.path.stat()
        return s.st_size,s.st_mtime_ns,s.st_ino
    def __getitem__(self,index):
        idx=np.asarray(index)
        if idx.ndim!=1 or idx.dtype.kind not in 'iu' or idx.size>self.query_size:raise ValueError('expected an integer selector up to 2048 rows')
        if np.any(idx<0)or np.any(idx>=self.shape[0]):raise IndexError('selection outside training panel')
        if self.stat()!=self.verified:raise RuntimeError('cache changed')
        src=np.memmap(self.path,mode='r',offset=self.offset,dtype=self.dtype,shape=self.shape,order='C')
        try:
            block=np.ascontiguousarray(src[idx])
            assert block.shape==(len(idx),2048)and block.dtype==self.dtype
            assert not np.shares_memory(block,src)
        finally:
            src._mmap.close()
        self.highest=max(self.highest,len(block));self.reads+=1;self.rows+=len(block)
        return block

def check(path):
    src=np.load(path,mmap_mode='r',allow_pickle=False)
    x=Blocks(src);n=len(src)
    rng=np.random.default_rng(550882)
    tests=[np.array([0,n-1,0,n-1]),np.arange(2048,dtype='i4'),np.arange(n-2048,n,dtype='i8'),
           np.sort(rng.choice(n,2048,replace=False)).astype('i4'),rng.integers(0,n,size=313,dtype='i8'),
           np.array([2],dtype='i4'),np.empty(0,dtype='i4')]
    digest=hashlib.sha256()
    for ids in tests:
        copied=x[ids]
        ref=src[ids]
        assert copied.dtype==ref.dtype and copied.tobytes()==ref.tobytes()
        digest.update(copied.tobytes())
    bad=[[-1],[n],np.array([2.0]),np.arange(2049),[[0]],slice(3,10)]
    for ids in bad:
        try:x[ids]
        except (ValueError,IndexError):continue
        raise AssertionError('unsafe index')
    assert x.reads==len(tests)
    return dict(rows=x.rows,calls=x.reads,max_rows=x.highest,invalid=len(bad),shape=x.shape,
             dtype=x.dtype.str,parity=True,digest=digest.hexdigest())

if __name__=='__main__':
    import raw_begin19 as begin
    report=begin.audit(False)
    path=begin.CACHE/'w_graph.npy'
    assert report['cache_bytes']==path.stat().st_size
    note=check(path)
    print(json.dumps(note),flush=True)
