"""Molecule-only Tanimoto ridge on explicitly permitted chemistry.

The private model retains training fingerprints and numerical coefficients.
No response rows, forecast cache or input cohort statistics enter prediction.
A caller must authorize raw and neutral identity in addition to the primary
fingerprint checks here. Use a single worker per process.
"""
from pathlib import Path
from types import SimpleNamespace as Box
from itertools import combinations
import ctypes as ct
import subprocess
import tempfile
import sys
import numpy as np
import error_scalar20 as core
from tail_score20 import sha,sig,demand,SIZE

SCALE=65535
WIDTH=128
Q=32767
RIDGE=.25
COUNT=5
FILE='a3d9ab31825a4e19bd4188428025446dd3ff2d9a7480d3a44687cae50c6a7de3'
PAIRS=tuple(combinations(range(4),2))


def tag(pair):
    demand(tuple(pair)in PAIRS,'Expected two omitted roles')
    return 'omit'+''.join(map(str,pair))


def compile_kernel():
    path=Path(__file__).resolve().with_name('chemical_matrix20.cpp')
    demand(sha(path)==FILE and sys.platform.startswith('linux'),'Missing the signed Linux CPU source')
    with tempfile.TemporaryDirectory(prefix='basis-')as tmp:
        binary=Path(tmp)/'projection.so'
        subprocess.run(['g++','-std=c++17','-fopenmp','-O3','-fno-fast-math','-ffp-contract=off',
           '-march=native','-fPIC','-shared',str(path),'-o',str(binary)],
           check=True,cwd=tmp,stdin=subprocess.DEVNULL)
        library=ct.CDLL(str(binary))
    d,i=ct.c_void_p,ct.c_int
    library.affinity.argtypes=i,i,d,d,d,d,d,i
    library.sizes.argtypes=i,d,d,i
    library.affinity.restype=library.sizes.restype=None
    return library


class Basis:
    def __init__(self,threads):
        demand(type(threads)is int and 1<=threads<=24,'Unsupported thread count')
        self.threads=threads
        self.op=compile_kernel()

    def pack(self,fp):
        n=len(fp)
        demand(1<=n<=25000 and fp.dtype==np.uint8 and fp.shape==(n,5,256),'Invalid fingerprint array')
        data=np.ascontiguousarray(fp)
        count=np.empty((n,5),dtype=np.uint16)
        self.op.sizes(n,data.ctypes.data,count.ctypes.data,self.threads)
        primary=np.ascontiguousarray(data[:,0]).view('V256').ravel()
        return Box(data=data,count=count,keys=primary)

    def matrix(self,a,b,*,separate=True):
        if separate:
            demand(not np.isin(a.keys,b.keys).any(),'Development chemistry in supplied predictions')
        n,r=len(a.data),len(b.data)
        demand(0<n<=25000 and 0<r<=10000,'Invalid matrix dimensions')
        for row in [a,b]:
            m=len(row.data)
            demand(row.data.shape==(m,5,256)and row.data.dtype==np.uint8 and row.data.flags.c_contiguous
                and row.count.shape==(m,5)and row.count.dtype==np.uint16 and row.count.flags.c_contiguous,
                   'Unexpected native layout')
        result=np.empty((n,r),np.uint16)
        self.op.affinity(n,r,a.data.ctypes.data,b.data.ctypes.data,a.count.ctypes.data,b.count.ctypes.data,
                         result.ctypes.data,self.threads)
        return result


def response(y):
    a=y>0
    b=y<0
    surveyed=a|b
    rate=(a.sum(0)+.5)/(surveyed.sum(0)+1.)
    active=a/np.maximum(1,a.sum(1,keepdims=True))
    report=surveyed/np.maximum(1,surveyed.sum(1,keepdims=True))
    sign=a-surveyed*rate
    return np.stack((active,report,a,b,sign),axis=2).astype('f')


def fit(engine,fp,y,pair):
    from scipy.linalg import cho_factor,cho_solve
    n=len(fp)
    demand(100<n<10000 and y.shape==(n,SIZE)and y.dtype.kind=='i' and
           y.min()==-1 and y.max()==1 and tuple(pair)in PAIRS,'Invalid training roles')
    c=engine.pack(fp)
    quantized=engine.matrix(c,c,separate=False)
    np.testing.assert_array_equal(quantized,quantized.T)
    demand((quantized.diagonal()==SCALE).all(),'Wrong self similarity')
    gram=quantized.astype('f8')/SCALE
    del quantized
    gram.flat[::n+1]+=RIDGE
    oracle=gram[:7].copy()
    factor=cho_factor(gram,overwrite_a=True,check_finite=True)
    target=response(y)
    means=target.mean(0,dtype='f8')
    second=np.square(target).mean(0,dtype='f8')
    moments=np.stack((means,second),axis=2)
    shifted,out_of_class=core.rotation(y,1075573+pair[0]*100+pair[1])
    scale=np.empty((SIZE,COUNT,2),'d')
    coefficients=np.empty((SIZE,COUNT,2,n),'i2')
    error=[]
    deviation=[]
    # A 128-target tile bounds both the triangular solve and conversion.
    for h,order in enumerate((np.arange(n),shifted)):
        for start in range(0,SIZE,WIDTH):
            sl=slice(start,min(start+WIDTH,SIZE))
            rhs=(target[order,sl]-means[sl]).reshape(n,-1)
            probe=rhs[:7].copy()
            alpha=cho_solve(factor,rhs,overwrite_b=True,check_finite=False)
            gap=np.abs(oracle@alpha-probe).max()
            demand(np.isfinite(alpha).all() and gap<1.e-8,'Kernel solve did not converge')
            error.append(float(gap))
            placed=alpha.T.reshape(-1,COUNT,n)
            peak=np.max(np.abs(placed),axis=2)
            divisor=np.where(peak>0,peak/Q,1.)
            code=np.rint(placed/divisor[:,:,None]).astype('i2')
            demand(np.abs(code.astype('i4')).max()<=Q,'Unsafe quantization')
            coefficients[sl,:,h]=code
            scale[sl,:,h]=divisor
            deviation.append(float(np.max(np.abs(code*divisor[:,:,None]-placed))))
    return dict(fp=c.data,coefficients=coefficients,scale=scale,moments=moments),dict(
        rows=n,largest_solve_error=max(error),maximum_coefficient_error=max(deviation),
        permutation=sig(shifted),rotated_outside_class=out_of_class,active=int((y>0).sum()),
        weak=int((y<0).sum()),minimum_eigen_bound=RIDGE-.5*n/SCALE)


def evaluate(engine,fp,model,*,test=False):
    """Return dense direct evidence for one chemical support pair.

    Scaling both factors to integers keeps every product and partial sum
    below 2**53, even when double-precision BLAS reorders the products.
    The restored response scale is applied once per scalar after reduction.
    """
    n=len(fp)
    train=engine.pack(model['fp'])
    m=len(train.data)
    a=engine.pack(fp)
    gram=engine.matrix(a,train)
    coef=model['coefficients']
    moments=model['moments']
    scale=model['scale']
    demand(0<m<10000 and m*SCALE*Q<2**53 and coef.shape==(SIZE,COUNT,2,m)
        and coef.dtype==np.int16 and scale.shape==moments.shape==(SIZE,COUNT,2)and
        np.isfinite(scale).all()and np.isfinite(moments).all(),'Malformed chemical parameters')
    result=np.empty((n,SIZE,COUNT,2),'f')
    design=gram.astype('f8')
    for lo in range(0,SIZE,WIDTH):
        sl=slice(lo,min(lo+WIDTH,SIZE))
        basis=coef[sl].reshape(-1,m).astype('f8')
        cross=design@basis.T
        if test and not lo:
            np.testing.assert_array_equal(cross[:1],design[:1]@basis.T)
            np.testing.assert_array_equal(cross,(design[::-1].copy()@basis.T)[::-1])
            np.testing.assert_array_equal(cross[[1,1]],design[[1,1]]@basis.T)
            exact=gram[:3].astype('i8')@basis[:7].astype('i8').T
            np.testing.assert_array_equal(exact,cross[:3,:7])
        v=cross.reshape(n,-1,COUNT,2)
        v*=scale[sl]/SCALE
        v+=moments[sl,:,0,None]
        result[:,sl]=v
    demand(np.isfinite(result).all(),'Nonfinite prediction')
    return result,moments.astype('f')


def mean(engine,fp,files):
    out=None
    for i,(path,pin)in enumerate(files):
        demand(sha(path)==pin,'Chemistry model checksum')
        with np.load(path,allow_pickle=False)as z:
            predicted,moments=evaluate(engine,fp,dict(z))
        if out is None:out,summary=predicted,moments
        else:
            out+=predicted
            summary+=moments
    demand(out is not None,'Missing chemistry model')
    return out/np.float32(i+1),summary/np.float32(i+1)

