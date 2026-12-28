"""Recover Phase XVII ordinal minus registry evidence from the frozen assays.

The C++ kernel is the existing all_doses.cpp source, unchanged. Only eight
occupied channels are needed. The per-receptor bitsets preserve conflicting
registry observations by registering both measured channels. No reported
amount can set a concentration bit without an observed pX.
"""
from pathlib import Path
import ctypes as ct
import numpy as np
import os
import subprocess
import tempfile

from contract20 import need,check

KERNEL='0913985c73906e1676ff9c59858aadbb8d846072cbcc159ebf4271001f68f59f'
ORDINAL='8fdc60b3e17c54ea331b6b62fe67af80b23dbd1cdad109243c21e9cffa8dbb5b'
MEASURED='43c583fc86b7d68de74a3c023297d17ef860ef0636a8f7ec21dd4bcdec902a2c'
REGISTRY='483f20daf10499ca4730b64947d4df2d3ba8afe4f73f596230546297b54a6e91'
STUDY=dict(C='d27e2c38d0de2a5ae3e48de10912ba3498ef73bc3ce48ad13cbd43d347a431c5',
           P23='3110a1301f08d316bd26c076f1cb7b8f3e31315f4e3f05dc18f128ef6ea25912')
TARGETS=2637


def build():
    """Compile the pinned historical kernel within the active batch scratch."""
    path=check(Path(__file__).with_name('capture_ordinal20.cpp'),KERNEL,lf=True)
    if os.name!='posix':
        raise RuntimeError('Use the CPU research environment with OpenMP')
    with tempfile.TemporaryDirectory(dir=os.getenv('TMPDIR')) as directory:
        binary=Path(directory)/'chemistry.so'
        subprocess.run(['g++','-std=c++17','-fPIC','-O3','-march=native','-fopenmp',
                        '-fno-fast-math','-ffp-contract=off','-shared',str(path),'-o',str(binary)],
                       capture_output=True,check=True)
        lib=ct.CDLL(str(binary))
        fn=lib.all_doses
        fn.restype=ct.c_int
        fn.argtypes=[ct.c_int]*3+[ct.c_void_p]*9
        return fn


def relations(resources,size):
    profile=resources/'phase15_2026-12-19/molecular/mapping.npz'
    with np.load(check(profile,REGISTRY)) as z:
        broad=len(z['raw'])
        ids={'C':z['cidx'],'P23':broad+np.arange(len(z['pat']))}
    where=resources/'phase13_2026-12-18/competition/outputs/study_context'
    owner=[];flags=[];stats={}
    for name,sha in STUDY.items():
        with np.load(check(where/(name+'.npz'),sha)) as z:
            lig,rec,response,px=[z[k]for k in ('lig','t','y','px')]
        need(np.all((lig>=0)&(lig<len(ids[name]))) and
             np.all((rec>=0)&(rec<TARGETS)), 'Invalid historical address')
        index=ids[name][lig]
        need(np.all((index>=0)&(index<size)), 'Invalid molecular address')
        positive=response==1
        levels=(np.ones_like(positive),positive,~positive,px>=9.,px>=8.,px>=7.,px<7.,px<=5.)
        tags=np.zeros(len(lig),'u2')
        for j,indicator in enumerate(levels):
            tags|=indicator.astype('u2')<<j
        owner.append(rec.astype('i8')*size+index)
        flags.append(tags)
        stats[name]=[int(len(tags)),int(np.isfinite(px).sum())]
    address=np.concatenate(owner)
    seq=np.argsort(address)
    first=np.r_[0,1+np.flatnonzero(np.diff(address[seq]))]
    bits=np.bitwise_or.reduceat(np.concatenate(flags)[seq],first)
    unique=address[seq[first]]
    counts=np.bincount(unique//size,minlength=TARGETS)
    pointer=np.r_[0,np.cumsum(counts)].astype('i4')
    stats['cells']=int(len(unique))
    stats['targets']=int((counts>0).sum())
    bits=np.ascontiguousarray(bits,dtype='u2')
    donor=np.ascontiguousarray(unique%size,dtype='u4')
    need(np.all(bits<256) and len(pointer)==TARGETS+1 and pointer[-1]==len(bits)==len(donor),
         'Corrupt historical profile')
    return pointer,donor,bits,stats


class Threshold:
    def __init__(self,resources,packed,ordinal,*,fold=0,threads=6):
        """A fold-specific classifier or an explicit mean over the four fits."""
        need(fold in (0,1,2,3,None) and 1<=threads<=64,'Unsupported role')
        self.threads=threads
        self.fold=fold
        self.fn=build()
        self.reference=np.load(check(Path(packed),MEASURED),mmap_mode='r')
        need(self.reference.shape==(658360,5,256) and self.reference.dtype==np.uint8 and
             self.reference.flags.c_contiguous,'Wrong fingerprint register')
        self.size=np.empty((len(self.reference),5),'u2')
        counts=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(1,dtype='u1')
        for start in range(0,len(self.reference),4096):
            rows=slice(start,start+4096)
            self.size[rows]=counts[self.reference[rows]].sum(2,dtype='u2')
        self.pointer,self.donor,self.bits,self.stats=relations(Path(resources),len(self.reference))
        with np.load(check(Path(ordinal),ORDINAL)) as z:
            self.registry=z['record']
            self.dose=z['ordinal']
        need(self.registry.shape==(4,18) and self.dose.shape==(4,144),'Incompatible ordinal fit')

    def __call__(self,ctx,ids):
        return self.project(ctx.batch.fp,ids)

    def project(self,fp,ids):
        need(ids.ndim==2 and fp.shape==(len(ids),5,256) and fp.dtype==np.uint8,
             'Expected five aligned fingerprint views')
        need(ids.dtype.kind=='i' and np.all((ids>=-1)&(ids<TARGETS)),'Invalid receptor')
        query=np.ascontiguousarray(fp)
        q,col=np.where(ids>=0)
        need(len(q)>0,'No eligible receptors')
        r=ids[q,col]
        sort=np.argsort(r,kind='stable')
        n=np.ascontiguousarray(q[sort],dtype='i4')
        t=np.ascontiguousarray(r[sort],dtype='i4')
        matrix=np.empty((len(q),6,8,3),'f')
        args=[self.reference,self.size,self.pointer,self.donor,self.bits,query,n,t,matrix]
        need(all(x.flags.c_contiguous for x in args),'A kernel operand is strided')
        code=self.fn(len(q),8,self.threads,*(v.ctypes.data for v in args))
        need(code==0 and np.isfinite(matrix).all(),'Nonfinite historical chemistry')
        for j,power in ((1,8),(2,24)):
            matrix[:,:,:,j]=np.log1p(matrix[:,:,:,j]/(.7**power))
        assay=matrix.reshape(len(q),-1).astype('d')
        reg=matrix[:,:,0].reshape(len(q),-1).astype('d')
        value=assay@self.dose.T-reg@self.registry.T
        out=np.zeros(ids.shape,'f')
        out[n,col[sort]]=value.mean(1) if self.fold is None else value[:,self.fold]
        need(np.isfinite(out).all(),'Nonfinite ordinal score')
        return out
