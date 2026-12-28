"""Frozen interaction terms for pre-screened historical research queries.

Needs NumPy and SciPy only. Positive values are signed contrasts, not probabilities.
The caller supplies the approved five packed vectors of the Original model
and is responsible for identity checks and the scope of admissible queries.
"""
from pathlib import Path
import hashlib
import numpy as np
from scipy.linalg import solve_triangular

POPULATIONS=('pooled','document','omit')
BITS=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(1,dtype='i4')
def transform(pack,anchors,lower,mu,scale):
    x=np.asarray(pack)
    if x.dtype!=np.uint8 or x.ndim!=3 or x.shape[1:]!=(5,256):raise ValueError('packed inputs must have shape [n,5,256]')
    if anchors.dtype!=np.uint8 or anchors.shape!=(256,5,256):raise ValueError('anchor set')
    k=np.zeros((len(x),len(anchors)),'d')
    for j in range(5):
        a=anchors[:,j]
        b=BITS[a].sum(1)
        for i in range(0,len(x),32):
            sl=slice(i,i+32);y=x[sl,j]
            common=BITS[y[:,None,:]&a[None,:,:]].sum(2)
            count=BITS[y].sum(1,keepdims=True)+b[None,:]-common
            k[sl]+=(1.+(j==0))*common/count.clip(1)
    return (solve_triangular(lower,k.T/6.,lower=True,check_finite=False).T-mu)/scale

class Model:
    def __init__(self,path,digest):
        path=Path(path)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError('changed coefficients')
        with np.load(path,allow_pickle=False)as d:self.p={k:d[k]for k in d.files}
        for pop in POPULATIONS:
            axis=self.p[pop+'_ids'];weight=self.p[pop+'_weight']
            if not np.all(np.diff(axis.astype('i4'))>0)or weight.shape!=(len(axis),256)or not np.isfinite(weight).all():
                raise ValueError('invalid coefficient matrix')
    def features(self,packed):
        return transform(packed,*[self.p[k]for k in ('anchors','cholesky','mu','scale')])
    def score(self,packed,*,approved,population='document'):
        """Return supported master IDs and a matrix of interaction terms only."""
        if population not in POPULATIONS:raise ValueError('population')
        flag=np.asarray(approved)
        if flag.dtype!=np.bool_ or flag.shape!=(len(packed),)or not np.all(flag):
            raise ValueError('all supplied molecules must be independently screened before scoring')
        value=self.features(packed)@self.p[population+'_weight'].T
        return self.p[population+'_ids'].copy(),value
