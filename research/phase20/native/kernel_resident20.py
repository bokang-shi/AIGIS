"""Optional memory-for-latency trade for the chemistry calibrator.

Load the exact same signed support once. Use contiguous 16-bit coefficients
with a 64-bit accumulation, and preserve the original float scale and order.
No query values or previous forecasts are retained in this instance.
"""
import ctypes as ct
import os,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import chemical_live20 as plain
from chemical_live20 import method,sha,demand,Result,s,core,ORDERS,RANKERS

KERNEL='f57c59c4629c6ba6505ee1fa919752f9fd0d1f6fb2436a29cc315dd9e6a00c0c'
BASE='072d38cc281782ea2740f5bf396e4e37b28f38b298f38bc81f911588101a21d1'


def check(x,dtype,shape):
    demand(isinstance(x,np.ndarray)and x.dtype==np.dtype(dtype)and x.shape==shape and
          x.flags.c_contiguous and x.flags.aligned,'Invalid argument to packed product')
    return x.ctypes.data


class Product:
    def __init__(self,threads):
        demand(sys.platform.startswith('linux')and type(threads)==int and 1<=threads<=20,
               'Expected Linux, bounded thread count')
        self.threads=threads
        src=Path(__file__).resolve().with_name('kernel_product20.cpp')
        demand(sha(src)==KERNEL,'Unexpected product source')
        with tempfile.TemporaryDirectory(prefix='dot-')as d:
            library=Path(d)/'integer.so'
            subprocess.run(['g++','-std=c++17','-fopenmp','-O3','-fno-fast-math','-ffp-contract=off',
                '-march=native','-fPIC','-shared',str(src),'-o',str(library)],cwd=d,check=True,stdin=subprocess.DEVNULL)
            self.api=ct.CDLL(str(library))
        u,i=ct.c_void_p,ct.c_int
        self.api.products.argtypes=(i,i,i,u,u,u,i)
        self.api.products.restype=i

    def __call__(self,grams,coef):
        n,m=grams.shape
        h=coef.shape[0]
        demand(0<m<=10000 and 0<n<=256 and 0<h<=50000 and m*65535*32768<2**53,'Invalid dimensions')
        out=np.empty((n,h),dtype='f8')
        rc=self.api.products(m,n,h,check(grams,'u2',(n,m)),check(coef,'i2',(h,m)),
                             check(out,'f8',(n,h)),self.threads)
        demand(rc==0,'Product rejected')
        return out


class Calibrator(plain.Calibrator):
    def __init__(self,models,coefficients,frequency,signature,threads=6,role='mean'):
        demand(sha(plain.__file__)==BASE,'Incorrect base scorer')
        super().__init__(models,coefficients,frequency,signature,threads=threads,role=role)
        self.product=Product(threads)
        self.memory=0
        self.resident=[]
        for path,pin in self.files:
            demand(sha(path)==pin,'Modified coefficients')
            with np.load(path,allow_pickle=False)as z:
                train=self.engine.pack(z['fp'])
                scale=z['scale']
                moments=z['moments']
                coefficients=np.ascontiguousarray(z['coefficients'])
            m=len(train.data)
            demand(0<m<10000 and scale.shape==moments.shape==(s.SIZE,method.COUNT,2)
                and scale.dtype==moments.dtype==np.float64 and np.isfinite(scale).all()
                and np.isfinite(moments).all(),'Invalid signed chemistry input')
            check(coefficients,'i2',(s.SIZE,method.COUNT,2,m))
            for a in [train.data,train.count,train.keys,scale,moments,coefficients]:
                self.memory+=a.nbytes
                a.flags.writeable=False
            self.resident.append((train,coefficients.reshape(-1,m),scale,moments))

    def prediction(self,fp):
        query=self.engine.pack(fp)
        n=len(fp)
        out=summary=None
        for train,weights,scale,moments in self.resident:
            grams=self.engine.matrix(query,train)
            v=self.product(grams,weights).reshape(n,s.SIZE,method.COUNT,2)
            v*=scale/method.SCALE
            v+=moments[...,0,None]
            if out is None:
                out=v.astype('f')
                summary=moments.astype('f')
            else:
                out+=v.astype('f')
                summary+=moments.astype('f')
        count=np.float32(len(self.resident))
        return out/count,summary/count

    def rank(self,fp,axis,head,names,posterior):
        demand(0<len(fp)<=25000 and len(fp)==len(posterior)and tuple(names)==s.RAW and
              axis.shape==(s.SIZE,)and np.all(np.diff(axis)>0)and axis.min()>=0 and axis.max()<2637,
              'Incompatible receptor measurements')
        demand(self.clear(fp).all(),'Forbidden overlap')
        candidates=np.empty((len(fp),s.WIDTH+core.BONUS),'i2')
        logits={k:np.empty((len(fp),len(core.coordinates(k))),'f8')for k in RANKERS}
        answers={k:np.empty((len(fp),10),'i2')for k in ORDERS}
        with threadpool_limits(1,user_api='blas'),threadpool_limits(self.threads,user_api='openmp'):
            for lo in range(0,len(fp),s.BATCH):
                ix=slice(lo,lo+s.BATCH)
                predicted,prior=self.prediction(fp[ix])
                inputs=s.aligned({k:z[ix]for k,z in head.items()},names,posterior[ix])
                candidates[ix],group,fields=self.block(predicted,prior,inputs,axis)
                for mode in RANKERS:logits[mode][ix]=fields[mode]
                for mode in ORDERS:answers[mode][ix]=group[mode]
        demand(all((np.diff(np.sort(v),axis=1)>0).all()for v in answers.values()),'Duplicate receptor')
        return Result(candidates=candidates,orders=answers,axis=axis,logits=logits,
                      offers={k:candidates[:,core.coordinates(k)]for k in RANKERS})
