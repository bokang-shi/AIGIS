"""Compute the three original, finite-population contrast views for new queries.

Historical donor projections are fixed; incoming fingerprints, language and
graph features must originate in the current validated input. This CPU variant
uses the original reference arithmetic through the half-precision similarity
and binning stages. The placement of equal cutoff scores can differ from CUDA.
"""
from pathlib import Path
import ctypes as ct
import json
import os
import subprocess
import tempfile

import numpy as np
import torch
from torch.nn import functional as F

from contract20 import check, need
import capture_population20 as pop
from capture_null20 import ActivityIndex

RANK='80b95f750e90aacd0bccae71fb9a2e0653ba95debef2927771511663575d3730'
PROJECT='4857322183aac1b3ad8c027f918e2c2a1c77db3e08b1f8d31ab0c21e820e1dc7'
BITS='61a96b88942cef5535219daf380cac2912335463336ab2984e3ab6b289952c31'
DOSE='0913985c73906e1676ff9c59858aadbb8d846072cbcc159ebf4271001f68f59f'
HERE=Path(__file__).resolve().parent
CHUNK=12
QUERY_BLOCK=36
ARMS=('contrast','combined','ecfp')


def kernel():
    check(HERE/'capture_ordinal20.cpp',DOSE,lf=True)
    cpp=check(HERE/'capture_bits20.cpp',BITS,lf=True)
    with tempfile.TemporaryDirectory(dir=os.getenv('TMPDIR'))as directory:
        obj=Path(directory)/'primary.so'
        subprocess.run(['g++','-std=c++17','-fPIC','-O3','-march=native','-fopenmp',
                        '-shared',str(cpp),'-o',str(obj)],capture_output=True,check=True)
        library=ct.CDLL(str(obj))
        fn=library.intersections
        fn.argtypes=[ct.c_int]*3+[ct.c_void_p]*3
        fn.restype=ct.c_int
        random=np.random.default_rng(2383)
        a=random.integers(0,256,size=(7,256),dtype='u1')
        b=random.integers(0,256,size=(997,256),dtype='u1')
        hits=np.empty((len(a),len(b)),'u2')
        need(fn(len(a),len(b),3,a.ctypes.data,b.ctypes.data,hits.ctypes.data)==0,'Bitset probe')
        ref=np.unpackbits(a[:,None,:]&b[None,:,:],axis=2).sum(2)
        np.testing.assert_array_equal(hits,ref)
        return fn


def vector_sum(packed):
    """Use small blocks to avoid a bit-unpacked copy of the library."""
    bits=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(1,dtype='u1')
    value=np.empty(len(packed),'u2')
    for i in range(0,len(value),8192):
        part=slice(i,i+8192)
        value[part]=bits[packed[part]].sum(1,dtype='u2')
    return torch.from_numpy(value.astype('f2'))


def fingerprint_bank(raw):
    dest=np.empty((pop.N,256),dtype='u1')
    for row,stop,key,pin in ((0,pop.SPLIT,'measured.npy',pop.MATRIX),
                             (pop.SPLIT,pop.N,'broad.npy',pop.BROAD)):
        src=np.load(check(raw/key,pin),mmap_mode='r')
        need(src.shape==(stop-row,5,256) and src.dtype==np.uint8,'Unexpected reference')
        for i in range(0,len(src),8192):
            dest[row+i:min(stop,row+i+8192)]=src[i:i+8192,0]
    return dest


def protected(path):
    """The array is never mutated, even when the OS allows writing."""
    value=np.load(path,mmap_mode='r')
    need(value.dtype==np.float16 and value.flags.c_contiguous,'Unrecognized donor encoding')
    return value


def multiply(query,reference):
    need(query.ndim==2 and query.shape[1]==reference.shape[1],'Wrong representation')
    scores=torch.empty((len(query),len(reference)),dtype=torch.float16)
    q=query.float()
    for lo in range(0,len(reference),8192):
        sl=slice(lo,lo+8192)
        ref=torch.from_numpy(reference[sl].astype('f'))
        scores[:,sl]=q@ref.T
    return scores


class Finite:
    """Raw empirical comparison, scored one CPU request at a time."""
    def __init__(self,resources,root,folder,signature,*,threads=10):
        from aigis.phase15.molecular.assets import Assets
        from aigis.phase17.ensemble import network

        self.threads=threads
        need(os.name=='posix' and 1<=threads<=64,'Require Linux CPU scoring')
        reg=Assets(resources)
        for name,h in [('capture_null20.py',RANK),('capture_population20.py',PROJECT)]:
            check(HERE/name,h,lf=True)
        self.summary=json.loads(check(folder/'summary.json',signature).read_text())
        note=self.summary
        need(note['source']==PROJECT and note['training']==pop.VIEWS and
             note['population']==pop.N and note['split']==pop.SPLIT and note['queries']==0 and
             note['events']==3188201 and not note['development_vectors'] and note['inputs']==pop.SOURCE,
             'Different historical model')
        hashes=note['outputs']
        self.directory=folder
        self.net=network(check(root/'views_6523.pt',pop.VIEWS),'cpu')
        self.centres={}
        with np.load(check(folder/'centres.npz',hashes['centres.npz']))as f:
            for key in ('learn','graph'):
                self.centres[key]=torch.from_numpy(f[key])
        self.library={}
        for name,columns in (('graph',2048),('learn',self.net.c['latent'])):
            key=name+'.npy'
            arr=protected(check(folder/key,hashes[key]))
            need(arr.shape==(pop.N,columns) and self.centres[name].shape==(columns,),
                 'Different historical axes')
            self.library[name]=arr

        index=pop.open_bank(reg)
        rows=index.records()
        self.active=ActivityIndex.create(pop.N,pop.WIDTH,rows[:,0],rows[:,2],rows[:,3],'cpu')
        self.eligible=torch.as_tensor(reg.axis()[0],dtype=torch.bool)
        self.kernel=kernel()
        self.bank=fingerprint_bank(root)
        self.count=vector_sum(self.bank)
        self.last=None

    def normalize(self,kind,value):
        z=F.normalize(value.float()-self.centres[kind],dim=-1)
        z[~pop.present(value)]=0.
        return z.half()

    def encode(self,packed,graph,text):
        n=len(packed)
        need(graph.shape==(n,2048) and text.shape==(n,768) and packed.shape==(n,5,256),
             'Invalid molecular inputs')
        need(packed.dtype==np.uint8 and np.isfinite(text).all() and np.isfinite(graph).all(),
             'Molecular encoding drift')
        parts=[]
        # A fixed block with duplicate padding excludes cross-input reductions
        # and keeps the CPU matrix kernel identical on short final requests.
        for i in range(0,n,QUERY_BLOCK):
            last=min(n,i+QUERY_BLOCK)
            ix=np.minimum(np.arange(i,i+QUERY_BLOCK),last-1)
            x=torch.from_numpy(packed[ix])
            g=torch.from_numpy(graph[ix]).half()
            t=torch.from_numpy(text[ix]).float()
            with torch.autocast('cpu',dtype=torch.bfloat16):
                v=self.net.encode_views(x,g,pop.present(g),t,pop.present(t))[0]
            parts.append(v[:last-i].half())
        graph_input=torch.as_tensor(graph,dtype=torch.float16)
        return self.normalize('graph',graph_input),self.normalize('learn',torch.cat(parts))

    def bits(self,fp):
        x=np.ascontiguousarray(fp[:,0])
        cnt=vector_sum(x)
        result=np.empty((len(x),len(self.bank)),'u2')
        need(self.kernel(len(x),len(self.bank),self.threads,x.ctypes.data,self.bank.ctypes.data,
                         result.ctypes.data)==0,'Primary intersection failure')
        peak=torch.from_numpy(result.astype('f2'))
        peak.div_((cnt[:,None]+self.count[None]-peak).clamp_min_(1.))
        return peak

    def measure(self,score,ids):
        need(score.shape==(len(ids),pop.N) and torch.isfinite(score).all(),'Invalid comparison')
        data=self.active.evidence(score)
        peak=torch.full((len(score),2*pop.WIDTH),-2.,dtype=torch.float32)
        for j in range(0,len(self.active.column),256000):
            scope=slice(j,j+256000)
            column=self.active.column[scope]
            peak.scatter_reduce_(1,column[None].expand(len(score),-1),
                                 score[:,self.active.ligand[scope]].float(),reduce='amax')
        top=data[:,1].masked_fill(~self.eligible,-1.).topk(96,1).indices
        first=peak[:,::2].masked_fill(~self.eligible,-2.1).topk(40,1).indices
        picks=torch.cat([ids[:,:32],top,first],dim=1)
        use=(ids[:,:,None]==picks[:,None,:]).any(2)&(ids>=0)
        values=data.gather(2,ids.clamp_min(0)[:,None].expand(-1,data.size(1),-1))
        return (values*use[:,None]).cpu().numpy(),use.numpy()

    @torch.inference_mode()
    def score(self,packed,graph,text,ids,support):
        need(ids.shape==(len(packed),72) and support.shape==ids.shape and
             ids.min()>=-1 and ids.max()<pop.WIDTH,'Invalid native panel')
        values={k:[]for k in ARMS}
        masks={k:[]for k in ARMS}
        g,l=self.encode(packed,graph,text)
        for start in range(0,len(ids),CHUNK):
            sl=slice(start,start+CHUNK)
            r=torch.as_tensor(ids[sl],dtype=torch.long)
            learned=multiply(l[sl],self.library['learn'])
            contrast=.62*learned+.38*multiply(g[sl],self.library['graph'])
            primary=self.bits(packed[sl])
            combined=primary.clone()
            combined.mul_(.55).add_(learned,alpha=.45)
            for key,sc in zip(ARMS,(contrast,combined,primary)):
                layer,seen=self.measure(sc,r)
                values[key].append(layer)
                masks[key].append(seen)
        selected=np.stack([np.concatenate(masks[k]) for k in ARMS],axis=-1)
        full=np.stack([np.concatenate(values[k]) for k in ARMS],axis=-1)
        rare=np.expm1(np.minimum(support,15))
        shrink=1.-.70*np.sqrt((rare+1.)/(rare+64.))
        excess=(full[:,1]-.20*full[:,2]+.18*full[:,3]-.7)*shrink[:,:,None]
        self.last=dict(selected=selected,signed=full[:,3],excess=excess)
        return np.clip(excess.mean(axis=2),-2.,4.5)

    def __call__(self,ctx,slate):
        return self.score(ctx.batch.fp,ctx.graph,ctx.text,slate.ids,slate.field('support'))
