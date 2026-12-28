"""Independent source kernels with documented historical tile widths.

Always rebuild the features from a new packed molecule. No per-query branch,
archive row length, stored prediction, or receiver-specific fit is required.
The historical final partial tile is intentionally not detected or imitated.
"""
from contextlib import nullcontext
from copy import copy
import numpy as np
from contract20 import need
from tanimoto20 import nearest

WIDTHS={'direct':384,'auxiliary':512,'general':192,'broad':160}
def _index(tree,ix):
    if isinstance(tree,dict):return {k:_index(v,ix) for k,v in tree.items()}
    need(isinstance(tree,np.ndarray),'Expected a column or a dictionary')
    return tree[ix]
def index(n,w):
    need(0<n<=w,'Invalid tile size')
    v=np.zeros(w,dtype=np.intp);v[:n]=np.arange(n)
    return v

class Standard:
    """A new view of the same loaded neural and tree parameters."""
    def __init__(self,core,*,trace=None,exact=True,fixed=True):
        self.core=core;self.trace=trace;self.exact=exact;self.fixed=fixed

    def direct(self,five):
        # Historical direct heads used 384 molecules per PyTorch pass.
        # The B-only auxiliary models generated cached scores in blocks of 512.
        n=len(five)
        d,_=self.core.cb(five[index(n,WIDTHS['direct'])])
        _,a=self.core.cb(five[index(n,WIDTHS['auxiliary'])])
        return ({k:v[:n]for k,v in d.items()},{k:v[:n]for k,v in a.items()})

    def _reference(self,key):
        # BoundedEncoder replaces the long-lived memmaps by a retrieval
        # wrapper. A second pass must borrow an independently opened map.
        if self.core.refs is not None:
            return nullcontext(self.core.refs[key])
        return self.core.retrieve.refs[key].opened()

    def nominate(self,five,hits,wide):
        import torch
        torch.set_float32_matmul_precision('high')
        need(0<len(five)<=160,'The diagnostic accepts one independently chosen tile of 1 to 160')
        branch=copy(self.core)
        if self.fixed:branch.cb=self.direct
        n=len(five)
        i=index(n,WIDTHS['general'] if self.fixed else WIDTHS['broad'])
        general=branch._general(five[i],_index(hits,i))
        j=index(n,WIDTHS['broad'])
        broad=self.core._broad(five[j],_index(wide,j))
        need(not (set(general)&set(broad)),'Ambiguous branch returns')
        return {k:v[:n].copy()for k,v in {**general,**broad}.items()}

    def __call__(self,five):
        import torch
        from aigis.phase15._stack import rapid
        hits,wide=self.core.retrieve(five)
        for k in ('B','C','P23'):
            d=hits[k]['tanimoto']
            if self.exact:
                with self._reference(k)as ref:
                    d=nearest(rapid,ref,five,self.core.threads)
                    need(not np.shares_memory(d,ref[1]),'Borrowed distance output')
                need(float(np.max(np.abs(d-hits[k]['tanimoto'])))<=2**-22,'Unexpected Tanimoto change')
            hits[k]['tanimoto']=d
        with torch.inference_mode():
            m=self.nominate(five,hits,wide)
        for k in ('B','C','P23'):m['dist'+k]=hits[k]['tanimoto']
        m['distW']=wide['nearest']
        if self.trace is not None:self.trace(m)
        def pair(data,section):
            return (np.ascontiguousarray(data['index'][:,section],'i4'),
                    np.ascontiguousarray(data['sim'][:,section],'f'))
        near={'W':pair(wide,slice(192)),'M':pair(wide,slice(192,None))}
        near.update({k:pair(hits[k],slice(None))for k in ('B','C','P23')})
        return m,near
