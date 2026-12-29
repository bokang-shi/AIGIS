"""Fold-independent measurements and alternating-cycle transfer.

Only the historical B/C/P23 measurement graph is read in this step.
"""
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from contract20 import check,need

REGISTRY='483f20daf10499ca4730b64947d4df2d3ba8afe4f73f596230546297b54a6e91'
M,T=658360,2637


def circulation(bank,channel):
    rows=bank[bank[:,1]==channel]
    consent=rows[:,0].astype('i8')*T+rows[:,2]
    _,j,rev,n=np.unique(consent,return_index=True,return_inverse=True,return_counts=True)
    total=np.bincount(rev.ravel(),rows[:,3])
    j=j[(total==0)|(total==n)]
    a,_,z,y=rows[j].T
    b=z+M
    src,dst=np.where(y,a,b),np.where(y,b,a)
    ix=csr_matrix((np.ones(len(a),'i1'),(src,dst)),shape=(M+T,M+T))
    _,groups=connected_components(ix,directed=True,connection='strong')
    ok=groups[a]==groups[b]
    need(ok.any(),'Empty alternating graph')
    return csr_matrix((y[ok].astype('f')-.5,(a[ok],z[ok])),shape=(M,T))


class Studies:
    def __init__(self,receiver,root):
        with np.load(check(Path(root)/'phase15_2026-12-19/molecular/mapping.npz',REGISTRY))as z:
            bank=z['y']
        need(bank.shape==(1453140,4) and bank[:,0].min()==0 and bank[:,0].max()==M-1 and
             set(np.unique(bank[:,3]))=={0,1} and set(np.unique(bank[:,1]))=={0,1,2} and
             np.all(bank[bank[:,1]==2,3]==1),'Unknown historical event schema')
        self.source=receiver
        self.active,self.weak=[
            csr_matrix((np.ones(int(m.sum()),'f'),(bank[m,0],bank[m,2])),shape=(M,T))
            for m in (bank[:,3]==1,bank[:,3]==0)]
        self.cycle=[circulation(bank,k)for k in (0,1)]
        self.pending=None

    def contrasts(self,donors,dice,ids):
        response=self.source.contrasts(donors,dice,ids)
        need(self.pending is None,'Finish the pending study evidence first')
        need(donors.shape==dice.shape==(len(ids),384)and
             0<=donors.min()<=donors.max()<M and 0<=dice.min()<=dice.max()<=1,
             'Reference neighbour contract')
        k=256
        weight=np.exp(np.minimum((dice[:,:k]-.70)*16.,0.)).astype('f')
        x=csr_matrix((weight.ravel(),donors[:,:k].astype('i4').ravel(),
                      np.arange(len(ids)+1,dtype='i4')*k),shape=(len(ids),M))
        def at(mat):
            val=(x@mat).toarray()[np.arange(len(ids))[:,None],ids.clip(min=0)]
            return np.where(ids>=0,val,0.).astype('f')
        mass=np.stack([np.log1p(at(self.active)),np.log1p(at(self.weak))],axis=-1)
        cyc=np.arcsinh(2.*(at(self.cycle[0])+at(self.cycle[1])))
        self.pending=(ids.copy(),mass,cyc)
        return response

    def consume(self,ids):
        need(self.pending is not None,'Historical retrieval did not run')
        target,mass,cyc=self.pending
        np.testing.assert_array_equal(target,ids)
        self.pending=None
        return mass,cyc
