"""Extended counts after the unlabelled timing fixture. Preserve all signed contributions."""
from pathlib import Path
import os,gc,sys,ctypes as ct,time,subprocess,shutil
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from rdkit import Chem,rdBase
import admit20 as c
import motif20 as mo
import motif_source20 as source
from motif_source20 import COUNT,PACKED,ROOT,MODEL,CACHE

DIM=2048
FILES=source.FILES+('MOTIF_SKETCH.md','motif_complete20.py','motif_total20.cpp')
def build(folder):
    path=Path(folder)/'triples.so'
    subprocess.run([shutil.which('g++')or'g++','-O3','-std=c++17','-fPIC','-shared',
      str(c.HERE/'motif_total20.cpp'),'-o',str(path)],check=True)
    return path
class Encoder(mo.Representation):
    def __init__(self,dll):
        super().__init__(dll)
        self.lib.sketch.argtypes=(*self.lib.encode.argtypes,ct.c_int,ct.c_void_p)
        self.lib.sketch.restype=ct.c_int
    def full(self,text,expected=None):
        m,seed=mo.checked(text,expected)
        n=m.GetNumAtoms()
        table=np.zeros((4,mo.WIDTH),'u4')
        bits,initial=mo.counts(m)
        table[0,:len(bits)]=bits
        dist=np.ascontiguousarray(np.minimum(99,Chem.GetDistanceMatrix(m)),dtype='u1')
        code,moved,changed=mo.descriptors(m,seed)
        stats=np.zeros(4,'i4')
        channel=np.zeros((3,DIM),'f')
        rc=self.lib.sketch(n,dist.ctypes.data,code.ctypes.data,mo.WIDTH,table[1:].ctypes.data,
               stats.ctypes.data,DIM,channel.ctypes.data)
        if rc!=0:raise ArithmeticError(('aggregate graph',rc,n))
        if not stats[3]and(table[1:].any()or channel.any()):raise ValueError('empty row')
        row=np.asarray([n,initial,stats[3],*stats[:3],moved,changed,seed%32768],'i4')
        return table,row,channel.astype('f2')
    def all(self,strings,fp):
        if len(fp)!=len(strings):raise ValueError('invalid pair count')
        with rdBase.BlockLogs():
            result=[self.full(s,f.tobytes())for s,f in zip(strings,fp)]
        return tuple(np.stack(x)for x in zip(*result))
def boot(path):
    global rep
    rep=Encoder(path)
def one(arg):
    offset,strings,fp=arg
    return (offset,*rep.all(strings,fp))
def test(lib,r):
    model=Encoder(lib)
    a=mo.tests(model)
    ix=np.linspace(0,len(r.text)-1,48,dtype=int)
    strings=[r.text[j]for j in ix];expected=r.fp[ix]
    sparse,count=model.apply(strings,expected)
    x,y,space=model.all(strings,expected)
    c.eq(x,sparse);c.eq(y,count)
    ids=[33,1,33,0]
    s,t,v=model.all([strings[j]for j in ids],expected[ids])
    c.eq(x[ids],s);c.eq(space[ids],v)
    return dict(primary=a,identical=len(x),sketch=c.sig(space),duplicate=True)
def assemble(pilot=False):
    lib=build(os.environ['TMPDIR'])
    r=source.history()
    probe=test(lib,r)
    c.log('TRIPLET PRIMARY PARITY',probe)
    pos=np.arange(len(r.text))if not pilot else np.linspace(0,len(r.text)-1,5000,dtype=int)
    n=len(pos)
    started=time.monotonic()
    sparse=np.empty((4,n,mo.WIDTH),'u4')
    sketch=np.empty((3,n,DIM),'f2')
    stats=np.empty((n,len(mo.NAMES)),'i4')
    with ProcessPoolExecutor(max_workers=c.THREADS,initializer=boot,initargs=(str(lib),),
            mp_context=mp.get_context('spawn'))as pool:
        def batch(i):
            k=pos[i:i+320]
            return i,[r.text[j]for j in k],r.fp[k]
        # Keep a bounded amount of input and result data in transit.
        length=(n+319)//320
        todo={}
        window=c.THREADS*2
        for i in range(length+window):
            if i<length:todo[i]=pool.submit(one,batch(320*i))
            if i<window:continue
            j=i-window
            offset,codes,summary,proj=todo.pop(j).result()
            assert offset==320*j and np.isfinite(proj).all()
            sl=slice(offset,offset+len(codes))
            sparse[:,sl]=codes.transpose(1,0,2)
            sketch[:,sl]=proj.transpose(1,0,2)
            stats[sl]=summary
            if (j+1)%120==0:c.log('ALL TOKENS',sl.stop,round((time.monotonic()-started)*n/sl.stop,1))
    info=dict(elapsed=time.monotonic()-started,pilot=pilot,examples=n,statistics=stats.sum(0).tolist(),
        retained=[int(np.count_nonzero(v))for v in sparse],changed=int(np.sum(np.any(sparse[1]!=sparse[2],1))),
        empty=int(np.count_nonzero(stats[:,2]==0)),cut=np.sum(stats[:,[1,3,4,5]]>mo.WIDTH,0).tolist())
    c.log('TRIPLET COVERAGE',info)
    if pilot:return
    tags={}
    def persist(name,matrix):
        path=CACHE/(name+'.npy')
        tags[name]=c.write(path,lambda f:np.save(f,matrix,allow_pickle=False))
        value=np.load(path,mmap_mode='r')
        if value.shape!=matrix.shape or value.dtype!=matrix.dtype or c.sig(value)!=c.sig(matrix):
            raise ArithmeticError('cache reload')
    for name,matrix in zip(mo.CHANNELS,sparse):persist(name,matrix)
    del sparse;gc.collect()
    for name,matrix in zip(mo.CHANNELS[1:],sketch):persist('total_'+name,matrix)
    persist('total_morgan',r.fp)
    input_pin=c.store(ROOT/'source.npz',r.labels)
    summary=c.store(ROOT/'audit.npz',dict(statistics=stats))
    key=c.save(ROOT/'source.json',dict(source=c.code(FILES),historical=PACKED,
        guards=[source.GUARD,source.WIDE,source.EXTERNAL,source.BASIS],
        assessment=False,old_chemistry=c.PROFILES,labels=input_pin,token=tags,audit=summary,report=info,
        checks=probe,version=rdBase.rdkitVersion,query=c.sig(r.labels['q']),axis=c.sig(r.labels['eligible'])))
    c.log('MOTIF SOURCE',key)
