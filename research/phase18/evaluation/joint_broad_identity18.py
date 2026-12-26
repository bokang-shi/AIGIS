"""Canonical chemistry groups for a caller-provided library, with no test data."""
import hashlib
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
def need(value,reason):
 if not value:raise ValueError(reason)
def code(x):
 return np.unique(x,return_inverse=True)[1].reshape(-1).astype('i4')
def groups(n,edges):
 rows=[];columns=[]
 for i,v in edges:
  _,first,index=np.unique(v,return_index=True,return_inverse=True)
  rows.append(i);columns.append(i[first[index.ravel()]])
 rr=np.concatenate(rows);cc=np.concatenate(columns)
 mat=coo_matrix((np.ones(len(rr),bool),(rr,cc)),shape=(n,n))
 return connected_components(mat,directed=False,return_labels=True)[1].astype('i4')
def fingerprint(packed):
 x=np.asarray(packed)
 need(x.ndim==3 and x.shape[1:]==(5,256)and x.dtype==np.uint8 and len(x)>0,'Use complete packed single-parent chemistry')
 first=np.ascontiguousarray(x[:,0])
 need(first.any(1).all(),'Missing radius-two fingerprints')
 return first,first.view('V256').ravel()
def canonical(packed,keys,neutral):
 """One deterministic vote per connected component of all matched aliases."""
 bits,signature=fingerprint(packed)
 raw=np.asarray(keys);alt=np.asarray(neutral)
 n=len(bits)
 need(raw.shape==alt.shape==(n,) and raw.dtype.kind in 'US'and alt.dtype.kind in 'US','Missing connectivity keys')
 raw=raw.astype('U');alt=alt.astype('U')
 need((np.char.str_len(raw)==14).all()and(np.char.str_len(alt)==14).all(),'Expected 14-letter single-parent keys')
 indices=np.arange(n)
 comp=groups(n,((indices,signature),(np.tile(indices,2),np.concatenate((raw,alt)))))
 # Inputs are canonicalized independently of protein outputs or assay context.
 tie=np.array([hashlib.sha256(np.ascontiguousarray(v)).digest()for v in packed],dtype='V32')
 order=np.lexsort((alt,raw,tie,signature))
 first=np.unique(comp[order],return_index=True)[1]
 index=order[np.sort(first)].astype('i4')
 remap=np.empty(len(index),'i4');remap[comp[index]]=np.arange(len(index))
 return index,remap[comp],order.astype('i4')
