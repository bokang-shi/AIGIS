"""Historical signed transfer for supplied candidate scores.

This module is a pure score consumer. It requires a precomputed signed graph
of historical reports. It reads no study identifiers, archive labels or held
responses. Use project() without a peer graph for Independent Prediction.
Using a peer graph explicitly opts into Joint Prediction. Caller is responsible
for protecting aliases, libraries and assay chronology upstream.
"""
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix,diags
import hashlib
D=2637
def verify(condition,message):
    if not condition:raise ValueError(message)
def ids(x,ok,unique=True):
    x=np.asarray(x)
    verify(x.ndim==2 and len(x)>0 and x.shape[1]>0 and x.dtype.kind in 'iu','Expected receptor IDs')
    verify(x.min()>=-1 and x.max()<D and ok[x[x>=0]].all(),'Out-of-axis receptor')
    if unique:
        s=np.sort(x,axis=1)
        verify(not ((s[:,1:]==s[:,:-1])&(s[:,1:]>=0)).any(),'Duplicate receptor in supplied slate')
    return x
def scatter(order,v):
    r,c=np.nonzero(order>=0)
    w=np.broadcast_to(v,order.shape)[r,c].astype('f')
    p=csr_matrix((w,(r,order[r,c])),shape=(len(order),D))
    p.eliminate_zeros()
    return p
def normalized(x):
    return (diags(1./x.sum(1).A1.clip(.45))@x).tocsr()
def signed(v):
    a,b=v[...,0],v[...,1]
    verify((a>=0).all()and (b>=0).all()and np.isfinite(v).all(),'Invalid transferred votes')
    return .78*np.log1p(a/.04)+.22*np.log1p((a+b)/.03)-.38*np.log1p(b/.04)
def pair_scores(history,proximity,core):
    return core+2.60*signed(history),core+.78*signed(proximity)
def decide(candidates,incoming,ordering,ok):
    c=ids(candidates,ok)
    verify((np.sum(c>=0,axis=1)>=10).all(),'Incomplete candidates')
    for x in (incoming,ordering):
        verify(c.shape==x.shape and np.isfinite(x[c>=0]).all(),'Invalid forecast values')
    select=np.argsort(-np.where(c>=0,incoming,-np.inf),axis=1,kind='stable')[:,:10]
    finalists=np.take_along_axis(c,select,axis=1)
    score=np.take_along_axis(ordering,select,axis=1)
    return np.take_along_axis(finalists,np.argsort(-score,axis=1,kind='stable'),axis=1)
class SignedGraph:
    names=('plus_plus','plus_minus','minus_plus','minus_minus','strict','close')
    def __init__(self,file,sha256):
        path=Path(file)
        with path.open('rb')as f:verify(hashlib.file_digest(f,'sha256').hexdigest()==sha256,'Unexpected weights')
        self.bank={}
        with np.load(path,allow_pickle=False)as z:
            self.ok=z['ok']
            verify(self.ok.shape==(D,)and self.ok.dtype==bool and self.ok.sum()==2117,'Unexpected classes')
            for k in self.names:
                m=csr_matrix((z[k+'_w'],z[k+'_ids'],z[k+'_indptr']),shape=(D,D))
                m.check_format(full_check=True)
                verify((m.data>0).all()and np.isfinite(m.data).all()and not m.diagonal().any(),'Invalid links')
                verify(not m[~self.ok].nnz and not m[:,~self.ok].nnz and m.has_canonical_format,'Unavailable class')
                self.bank[k]=m
            self.positive_rate=z['prior']
    def votes(self,order,native,active,weak):
        y=ids(order,self.ok);x=ids(native,self.ok)
        verify(y.shape==(len(x),10)and (y>=0).all(),'Missing order')
        for v in (active,weak):
            verify(v.shape==x.shape and np.isfinite(v[x>=0]).all() and
                   ((v[x>=0]>=0)&(v[x>=0]<=1)).all(),'Expected measured-event probabilities')
        a=scatter(x,active);b=scatter(x,weak)
        display=scatter(y,np.arange(1,11,dtype='f')**-1.20)
        return normalized(.65*a+.35*display),normalized(b)
    def project(self,votes,candidates,source='empirical',peers=None):
        a,b=votes
        x=ids(candidates,self.ok,False)
        verify(a.shape==b.shape==(len(x),D),'Mismatched query dimensions')
        verify((a.data>=0).all()and (b.data>=0).all(),'Nonnegative votes required')
        if peers is not None:
            verify(peers.shape==(len(x),len(x))and not peers.diagonal().any(),'Invalid library')
            verify((peers.data>=0).all()and (peers.sum(1).A1<=1.0001).all(),'Invalid library weights')
            a=peers@a;b=peers@b
        verify(source in ('empirical','strict','close'),'Unknown transfer graph')
        result=np.zeros((*x.shape,2),'f')
        for lo in range(0,len(x),192):
            section=slice(lo,lo+192)
            t=x[section]
            rows,slots=np.nonzero(t>=0)
            if not len(rows):continue
            for p,(key,direct)in enumerate((('plus',a),('minus',b))):
                if source=='empirical':
                    m=a[section]@self.bank['plus_'+key]+b[section]@self.bank['minus_'+key]
                else:m=direct[section]@self.bank[source]
                score=np.asarray(m[rows,t[rows,slots]]).ravel()
                result[lo+rows,slots,p]=score
        verify(np.isfinite(result).all()and np.all(result>=0),'Unusable result')
        return result
