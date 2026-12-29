"""Exact two-view neighbourhoods. NumPy path for portable calls, C++ for CPU teams."""
from pathlib import Path
import ctypes
import hashlib
from types import SimpleNamespace as Box
import shutil
import subprocess
import numpy as np

PRIMARY = (.6288,.1044,.1044,.0812,.0812)
SECONDARY = (.10,.34,.18,.22,.16)
K = 12


def _body(q, ref, mass, view):
    num = view[q] @ view[ref].T
    den = mass[q,None]+mass[ref][None,:]-num
    return np.asarray(num,np.float64) / np.maximum(den,1.)


def numpy_search(fp, ref, exclude, clear, k=K, block=128):
    """Reference implementation. Ties use canonical sender index."""
    n = len(fp)
    slots = np.full((n,2*k),-1,'i4')
    values = np.zeros((n,2*k,5),'f')
    if not len(ref):
        return slots,values
    bits = np.unpackbits(fp, axis=2)
    mass = bits.sum(2).astype('f')
    active = np.flatnonzero(clear)
    for lo in range(0,len(active),block):
        q = active[lo:lo+block]
        sims = np.empty((len(q),len(ref),5),'f')
        sim = [np.zeros(sims.shape[:2],'f8') for _ in range(2)]
        for h in range(5):
            f = bits[:,h].astype('f')
            x = _body(q,ref,mass[:,h],f)
            sims[:,:,h] = x
            for w,s in zip((PRIMARY,SECONDARY),sim):
                s += w[h]*x
        live = exclude[q,None] != exclude[ref][None,:]
        limit = min(k,len(ref))
        for off,score in zip((0,k),sim):
            j = np.argsort(-np.where(live,score,-1.),axis=1,kind='stable')[:,:limit]
            row, col = np.nonzero(np.take_along_axis(live,j,axis=1))
            p = j[row,col]
            slots[q[row],off+col] = ref[p]
            values[q[row],off+col] = sims[row,p]
            live[row,p] = False
    return slots,values


def native_search(location):
    cpp = Path(__file__).with_suffix('.cpp')
    compiler = shutil.which('g++')
    if compiler is None:
        raise FileNotFoundError('g++')
    location.mkdir(exist_ok=True,parents=True)
    out = location/'context20.so'
    flags = ['-O3','-std=c++17','-shared','-fPIC','-fopenmp-simd','-march=native','-ffp-contract=off']
    subprocess.run([compiler,*flags,str(cpp),'-o',str(out)],check=True)
    lib = ctypes.CDLL(str(out))
    fn = lib.search20
    fn.argtypes = [ctypes.c_int]*3 + [ctypes.c_void_p]*6
    fn.restype = ctypes.c_int

    def scan(fp,ref,exclude,clear,k=K):
        n = len(fp)
        if fp.shape!=(n,5,256) or fp.dtype!=np.uint8 or ref.ndim!=1:
            raise ValueError('Fingerprint or sender dimensions')
        if clear.shape!=(n,) or clear.dtype!=bool or exclude.shape!=(n,):
            raise ValueError('Group or eligibility dimensions')
        q = np.require(fp,requirements=['C','A'])
        if q.ctypes.data%8:
            q = q.copy()
        assert q.ctypes.data%8 == 0
        ix = np.ascontiguousarray(ref,dtype='i4')
        tags = np.ascontiguousarray(exclude,dtype='i4')
        accepted = np.ascontiguousarray(clear,dtype='u1')
        if len(ix) and (ix.min()<0 or ix.max()>=n):
            raise ValueError('Reference addresses')
        np.testing.assert_array_equal(exclude,tags)
        slots = np.full((n,2*k),-1,'i4')
        values = np.zeros((n,2*k,5),'f')
        rc = fn(n,len(ix),k,*(v.ctypes.data for v in (q,ix,tags,accepted,slots,values)))
        if rc:
            raise RuntimeError(f'Neighbour search returned {rc}')
        return slots,values

    rng = np.random.default_rng(80901)
    sample = rng.integers(0,256,(123,5,256),dtype='u1')
    sample[1:8]=0
    sample[14:48]=sample[58]
    safe = rng.random(len(sample)) > .08
    owner = np.arange(len(sample))//7
    perm = rng.permutation(np.flatnonzero(safe))
    for ref in (perm[:1],perm[:5],perm[:21],perm):
        for a,b in zip(scan(sample,ref,owner,safe),numpy_search(sample,ref,owner,safe)):
            np.testing.assert_array_equal(a,b)
    return scan, dict(source=hashlib.sha256(cpp.read_bytes()).hexdigest(),flags=flags,
                      compiler=subprocess.check_output([compiler,'--version'],text=True).splitlines()[0],
                      binary=hashlib.sha256(out.read_bytes()).hexdigest(),test_cases=4)


def assemble(fp, ref, exclude, clear, *, search=numpy_search, k=K):
    """An excluded group is an owner, or an entire held-component block in diagnostics."""
    n = len(fp)
    if n==0 or fp.shape != (n,5,256) or fp.dtype!=np.uint8:
        raise ValueError('Need five packed views')
    if clear.shape != (n,) or clear.dtype!=bool or exclude.shape!=(n,) or ref.ndim!=1:
        raise ValueError('Ownership alignment')
    if ref.dtype.kind not in 'iu' or len(np.unique(ref))!=len(ref) or not clear[ref].all():
        raise ValueError('Sender selection')
    slots,sim = search(fp,ref,exclude,clear,k)
    good = slots >= 0
    i,j = np.nonzero(good)
    chosen = slots[i,j]
    if np.any(exclude[i]==exclude[chosen]) or not np.isin(chosen,ref).all() or not clear[i].all():
        raise AssertionError('Illegal peer')
    if not np.isfinite(sim).all() or sim.min()<0 or sim.max()>1 or sim[~good].any():
        raise AssertionError('Similarity')
    if (np.diff(good.astype('i4'),axis=1)>0).any():
        raise AssertionError('Non-consecutive output')
    h = np.sort(slots,axis=1)
    if ((np.diff(h,axis=1)==0)&(h[:,1:]>=0)).any():
        raise AssertionError('Repeated owner')
    return Box(edge=slots,sim=sim)
