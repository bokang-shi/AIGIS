"""Fail closed on training chemistry. An independent upstream clearance is still required.

Only one-way connectivity and primary fingerprint membership digests from the
permitted training set are used. There is no retrieval by development address.
"""
import hashlib
from pathlib import Path
import numpy as np


def digest(x):
    return hashlib.sha256(x).digest()


def keys(raw,neutral,fp):
    n=len(raw)
    if any(x.shape!=(n,) or x.dtype.kind not in 'US' or
           not np.all(np.char.str_len(x)==14)for x in (raw,neutral)):
        raise ValueError('Missing or malformed connectivity identifiers')
    if fp.shape!=(n,5,256)or fp.dtype!=np.uint8:
        raise ValueError('Malformed fingerprint representation')
    def codes(arr):
        return np.frombuffer(b''.join(digest(a.tobytes())for a in arr),dtype='V32')
    return codes(raw.astype('S14')),codes(neutral.astype('S14')),codes(fp[:,0])


def index(raw,neutral,fp):
    a,b,c=keys(raw,neutral,fp)
    return dict(connectivity=np.unique(np.r_[a,b]),primary=np.unique(c))


class Guard:
    def __init__(self,file,pin):
        if hashlib.sha256(Path(file).read_bytes()).hexdigest()!=pin:
            raise ValueError('Changed development screening manifest')
        with np.load(file,allow_pickle=False)as f:
            self.links,self.primary=f['connectivity'],f['primary']
        for v in (self.links,self.primary):
            if v.dtype!=np.dtype('V32')or v.ndim!=1 or len(v)==0 or not np.array_equal(v,np.unique(v)):
                raise ValueError('Unrecognized clearance structure')

    def check(self,raw,neutral,fp,upstream):
        a,b,c=keys(raw,neutral,fp)
        m=np.asarray(upstream)
        if m.shape!=a.shape or m.dtype!=bool:raise ValueError('Clearance mask required')
        return m&~np.isin(a,self.links)&~np.isin(b,self.links)&~np.isin(c,self.primary)

