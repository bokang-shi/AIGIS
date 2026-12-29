"""Portable auxiliary sign scores from two pre-fitted experts.

The context counts recorded positive/weak directions in C/P. No measured
query panel, structures, outcomes or precomputed forecasts are included.
The score method receives arbitrary request-level forecasts and previously
issued top-ten receptor IDs. It returns assay scores without changing slates.
"""
import numpy as np
from scipy.special import expit

class History:
    def __init__(self,address,counts,axis_size):
        # Address of (receptor t, receptor u) is axis_size*t+u.
        a=np.asarray(address)
        c=np.asarray(counts)
        if a.ndim!=1 or not len(a)or np.any(a[1:]<=a[:-1])or a.dtype.kind not in 'iu':
            raise ValueError('Expected nonempty, sorted, distinct address index')
        if c.shape!=(len(a),2) or c.dtype.kind not in 'iu' or np.any(c<0):
            raise ValueError('Two nonnegative historical discordance counts per address required')
        size=int(axis_size)
        if size<10 or size>1000000 or a[0]<0 or a[-1]>=size**2:
            raise ValueError('Address outside receptor range')
        a=a.astype(np.int64)
        i,j=np.divmod(a,size)
        back=j*size+i
        where=np.searchsorted(a,back).clip(max=len(a)-1)
        if np.any(a[where]!=back)or np.any(c[where]!=c[:,::-1])or np.any(c[i==j]):
            raise ValueError('Counts are inconsistent in opposite directions')
        self._address=a
        self._counts=c.astype(np.int64)
        self.size=size
    def _targets(self,x):
        a=np.asarray(x)
        if a.dtype.kind not in 'iu' or np.any((a<0)|(a>=self.size)):
            raise ValueError('Invalid receptor index')
        return a.astype(np.int64)
    def _pair(self,first,second):
        x=self._targets(first)*self.size+self._targets(second)
        idx=np.searchsorted(self._address,x).clip(max=len(self._address)-1)
        counts=self._counts[idx]
        return np.where((self._address[idx]==x)[...,None],counts,0)
    def contrast(self,first,second,graph,reply):
        """First-minus-second preference. Cycles are possible over three targets."""
        g,r=(np.asarray(v,dtype=np.float64)for v in (graph,reply))
        c=self._pair(first,second)
        if g.shape!=c.shape or r.shape!=c.shape or not np.isfinite(g).all()or not np.isfinite(r).all():
            raise ValueError('Expected two finite sign logits per model for each receptor pair')
        a,b=[x[...,0]-x[...,1]for x in (g,r)]
        return np.where(c.min(-1)>=2,.5*(a+b),a)
    def score(self,target,slate,graph,reply):
        """One request per row. Use the same slate for every target of one molecule.

        Primary gives a total assay score with a protected slate winner.
        Extension preserves positions 1 through 10 and resolves comparisons
        outside the top ten. Neither score is a probability.
        """
        t=self._targets(target);s=self._targets(slate)
        g,r=(np.asarray(v,dtype=np.float64)for v in (graph,reply))
        if t.ndim!=1 or s.shape!=(len(t),10)or np.any(np.diff(np.sort(s,axis=1),axis=1)==0):
            raise ValueError('One ten-receptor slate with no duplicates per address')
        if g.shape!=t.shape or r.shape!=t.shape or not np.isfinite(g).all()or not np.isfinite(r).all():
            raise ValueError('Expected one finite sign logit per expert per address')
        equal=s==t[:,None]
        cnt=self._pair(t[:,None],s)
        other=(~equal).argmax(1)
        rank=equal.argmax(1)+1
        contested=cnt[np.arange(len(t)),other].min(1)>=2
        tested=np.any((cnt.sum(-1)>=10)&~equal,1)
        def sign(gate):
            # Reproduce the audited float32 unary logit boundary.
            return expit((g+.5*gate*(r-g)).astype(np.float32).astype(np.float64))
        primary=equal[:,0]+.96*sign(tested)
        extension=np.where(equal.any(1),12.-rank,sign(contested))
        return dict(primary=primary.astype(np.float32),extension=extension.astype(np.float32),
                    tested=tested,contested=contested)
