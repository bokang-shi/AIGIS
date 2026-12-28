"""Unlabelled chemistry-only graph for an original-axis supplied library.

The graph deliberately accepts no response, target, paper or outcome data.
All radii, ties and sender identities are determined from chemical inputs.
"""
from types import SimpleNamespace as Box
import hashlib
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import expit

def keys(strings,fp):
    from rdkit import Chem
    from rdkit.Chem.MolStandardize.rdMolStandardize import Uncharger
    if not len(strings)==len(fp):raise ValueError('Inconsistent molecule count')
    raw=[];neutral=[];uncharger=Uncharger()
    for text in strings:
        m=Chem.MolFromSmiles(text)
        if m is None:raise ValueError('Invalid structure')
        a=Chem.MolToInchiKey(m)
        b=Chem.MolToInchiKey(uncharger.uncharge(m))
        if not len(a)==len(b)==27:raise ValueError('No stable connectivity key')
        raw.append(a[:14].encode());neutral.append(b[:14].encode())
    return np.asarray(raw,'S14'),np.asarray(neutral,'S14')
def components(raw,neutral,fp):
    n=len(raw)
    if len(neutral)!=n or fp.shape!=(n,5,256) or fp.dtype!=np.uint8:raise ValueError('Chemistry fields')
    unit=np.arange(n)
    # Raw and charge-neutralized keys share one namespace and are both
    # considered. A radius match merges aliases even across key families.
    radius=np.array([hashlib.sha256(row[0]).hexdigest().encode()for row in fp],'S64')
    allkeys=np.column_stack((raw,neutral,radius))
    _,d=np.unique(allkeys,return_inverse=True)
    d=d.ravel()
    matrix=csr_matrix((np.ones(len(d),'i4'),(np.repeat(unit,3),d+n)),shape=(n+d.max()+1,)*2)
    return connected_components(matrix+matrix.T,directed=False)[1][:n]
def canonical(raw,neutral,fp,eligible):
    if not len(fp)or eligible.shape!=(len(fp),)or eligible.dtype!=bool:raise ValueError('Missing chemistry eligibility')
    comp=components(raw,neutral,fp)
    blocked=np.bincount(comp,weights=~eligible)>0
    ok=~blocked[comp]
    order=np.array([hashlib.sha256(row).hexdigest().encode()for row in fp],'S64')
    rank=np.lexsort((neutral,raw,order))
    rank=rank[ok[rank]]
    _,j=np.unique(comp[rank],return_index=True)
    return comp,ok,rank[np.sort(j)]
def search(fp,raw,neutral,eligible,block=192):
    import torch
    comp,ok,rep=canonical(raw,neutral,fp,eligible)
    n=len(fp)
    idx=np.zeros((n,112),'i4');score=np.zeros((n,112),'f')
    if len(rep)>1:
        rows=np.flatnonzero(ok)
        # The archive uses one blend of five Tanimotos. Integer dot products
        # are exact in float32. Resolve ties by the canonical representative
        # order and preserve float16 quantization at the scalar interface.
        matrix=torch.from_numpy(np.unpackbits(fp,axis=-1,bitorder='little')).float()
        mass=matrix.sum(-1)
        anchors=[matrix[rep,i].T.contiguous()for i in range(5)]
        length=min(len(rep)-1,112)
        for lo in range(0,len(rows),block):
            ix=rows[lo:lo+block]
            mix=0.
            for j,w in enumerate((.36,.18,.18,.14,.14)):
                h=(matrix[ix,j]@anchors[j]).round_()
                t=h/(mass[ix,j,None]+mass[rep,j][None,:]-h).clamp_min_(1.)
                if j==0:primary=t
                mix=mix+w*t
            val=(.42*primary+.58*mix).numpy()
            val[comp[ix,None]==comp[rep][None,:]]=-1.
            chosen=np.argsort(-val,kind='stable',axis=1)[:,:length]
            gather=np.take_along_axis(val,chosen,axis=1)
            if np.any(gather<0):raise ValueError('Self selected')
            idx[ix,:length]=rep[chosen]
            score[ix,:length]=gather.astype('f2')
    v=build(idx,score,ok)
    co=v.weights.tocoo()
    assert np.all(comp[co.row]!=comp[co.col])and np.isin(co.col,rep).all()
    return v
def build(idx,score,eligible):
    if not idx.shape==score.shape==(len(eligible),112):raise ValueError('Expected up to 112 distinct peers')
    counts=(score>.325).sum(1)
    degree=np.minimum(counts,12)
    j=np.arange(12)[None,:]
    loc=np.floor(j*(counts-1)[:,None]/np.maximum(degree-1,1)[:,None]).astype('i4')
    use=(j<degree[:,None])&eligible[:,None]
    loc[~use]=0
    peer=np.take_along_axis(idx,loc,axis=1)
    s=np.take_along_axis(score,loc,axis=1)
    strength=np.exp((s-s.max(1,keepdims=True))*3.)*expit((s-.33)*19)*use
    strength/=strength.sum(1,keepdims=True).clip(1.e-8)
    r,c=np.nonzero(use)
    w=csr_matrix((strength[r,c],(r,peer[r,c])),shape=(len(score),len(score)))
    w.eliminate_zeros();w.sort_indices()
    eff=np.asarray(w.multiply(w).sum(1)).ravel()
    total=np.where(eff>0,1./eff.clip(1.e-8),0.)
    trust=expit((score[:,0]-.43)*12)*np.minimum(1.,total/3.)
    if w.diagonal().any()or not np.allclose(w.sum(1).A1,(trust>0).astype('f'),atol=1.e-5):
        raise ValueError('Malformed chemistry neighbourhood')
    return Box(weights=w,exposure=counts,actual=np.diff(w.indptr),nearest=score[:,0],trust=trust)
