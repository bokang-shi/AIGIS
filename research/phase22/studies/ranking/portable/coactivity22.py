"""Construct the experimental high-confidence companion ledger.

Only screened historical ligand–receptor observations are admissible.
Receptor columns use the contracted 2,117-member support order. Returned
identities use the historical 2,637-address master axis. This module does
not load training records, query labels, a query list or previous forecasts.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import beta

CHANNELS=('esm','domain','cavity','cavity_delta_best','old_seq','old_physical','old_mf')

def build(eligible,ligands,targets,signs,links):
    """Return arrays for np.savez_compressed and companions22.load.

    Each historical ligand is an already resolved identity. Pass one row
    per measured pair. Target sign is +1 for active and -1 for measured
    weak. Missing or contradictory observations must be omitted upstream.
    links[name] is a finite compact-axis similarity matrix in the original
    calculation precision. Inputs are read only.
    """
    eligible=np.asarray(eligible)
    if (eligible.shape!=(2117,)or eligible.dtype.kind not in 'iu' or np.any(eligible<0)
        or np.any(eligible>=2637)or np.any(eligible[1:]<=eligible[:-1])):
        raise ValueError('expected the ascending 2,117-member support axis')
    n=len(eligible)
    donor=np.asarray(ligands);t=np.asarray(targets);y=np.asarray(signs)
    if (donor.ndim!=1 or len(donor)==0 or t.shape!=donor.shape or y.shape!=donor.shape
        or donor.dtype.kind not in 'iu' or t.dtype.kind not in 'iu' or y.dtype.kind!='i'
        or (donor<0).any() or (t<0).any() or (t>=n).any() or not np.isin(y,[-1,1]).all()):
        raise ValueError('expected donor, target and signed response vectors')
    index,location=np.unique(donor,return_inverse=True)
    location=location.ravel()
    if np.unique(location.astype('i8')*n+t.astype('i8')).size!=len(y):
        raise ValueError('duplicate or discordant historical measurement')
    def incidence(mask):
        return csr_matrix((np.ones(mask.sum(),'f'),(location[mask],t[mask])),shape=(len(index),n))
    active=incidence(y>0);weak=incidence(y<0)
    co=(active.T@active).toarray().astype('i4')
    against=(active.T@weak).toarray().astype('i4')
    support=co.diagonal().copy()
    np.fill_diagonal(co,0)
    i,j=np.nonzero(co>=3)
    h=co[i,j];miss=against[i,j]
    symmetric=np.minimum((h+1.)/(support[i]+2.),(h+1.)/(support[j]+2.))
    lower=beta.ppf(.05,h+.5,support[i]-h+.5)
    agreement=(h+1.)/(h+miss+2.)
    def extract(name):
        matrix=links[name]
        if matrix.shape!=(n,n)or matrix.dtype.kind!='f':raise ValueError('similarity matrix '+name)
        values=matrix[i,j].astype('f')
        if not np.isfinite(values).all():raise ValueError('nonfinite comparison '+name)
        return values
    sequence,domain,site,delta,similarity,physical,annotation=[extract(k)for k in CHANNELS]
    affinity=(sequence+site+delta+domain)*.25
    linked=(affinity>=.75)&((physical>.5)|(similarity>.25))
    accepted=linked&(lower>=.5)&(symmetric>=.5)&(agreement>=.7)
    confidence=.48*affinity+.24*similarity+.18*physical+.10*annotation
    ranking=lower+.2*agreement+.1*symmetric+.18*confidence
    keep=np.flatnonzero(accepted)
    order=keep[np.lexsort((j[keep],-ranking[keep],i[keep]))]
    row=eligible[i[order]]
    sizes=np.bincount(row.astype('i8'),minlength=2637)
    col=np.arange(len(order))-(sizes.cumsum()-sizes)[row]
    ids=np.full((2637,int(sizes.max())+1),-1,'i2')
    value=np.zeros_like(ids,'f')
    ids[row,col]=eligible[j[order]]
    value[row,col]=ranking[order]
    return dict(companions=ids,score=value)
