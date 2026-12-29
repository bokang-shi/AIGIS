"""Model-facing tensors constructed exclusively from lists and a validated speaker graph."""
from types import SimpleNamespace as Box
import numpy as np
import ballot_fields20 as votes

SPEAKER=('fingerprint0','fingerprint1','fingerprint2','fingerprint3','fingerprint4',
         'similarity','complement','reciprocal_position','side','overlap','agrees','sender_knows_first',
         'receiver_knows_first','sender_first_votes','sender_any_votes','mean_agreement','novelty',
         'inclusion','near_above','nearest_deficit')
SCALE={'prior':10.,'prior_length':10.,'supply_log':10.,'contact_count':24.,'close_peers':12.,
       'common_max':10.,'common_mean':10.,'supply_count':8.,'count':24.,'leader_count':12.,
       'rank_mean':10.,'agreement_peak':9.,'agreement_mean':9.,'focus':4.,
       'chem_effective':12.,'common_effective':12.}
PAD=11


def normalize(matrix,names):
    if not all(k in names for k in SCALE):
        raise ValueError('Missing physical scale')
    return (matrix.astype('f')/np.asarray([SCALE.get(k,1.) for k in names],dtype='f')).clip(-3,3).astype('f2')


def block(order,g,rows,batch):
    """Sender features and sparse rank incidence at the supplied slate."""
    rx=g.edge[rows]
    valid=rx>=0
    sender=np.where(valid[:,:,None],order[rx.clip(min=0)],-1)
    sim=g.sim[rows].astype('f8')
    p=np.sum(sim*votes.PRIMARY,axis=2)
    c=np.sum(sim*votes.SECONDARY,axis=2)
    ids,r=votes._ballot(order[rows],sender,(.1+.9*p)**2*valid)
    np.testing.assert_array_equal(ids,batch.ids)
    inside=r>0
    top=r==1
    own=inside[:,:10]
    repeated=(inside.sum(2)[:,:,None]-1).clip(min=0)
    first=(top.sum(2)[:,:,None]-1).clip(min=0)
    listed=inside.sum(1)
    established=own.sum(1)
    voters=valid.sum(1)[:,None]
    left=(voters-1).clip(min=1)
    count=(sender>=0).sum(2)
    saved=np.zeros((*rx.shape,len(SPEAKER)),'f2')
    saved[:,:,:5]=sim
    features=(p,c,1./np.arange(1.,rx.shape[1]+1.),np.arange(rx.shape[1])>=votes.K,
        established/10.,top[:,0],own[:,0],top[:,:10].any(1),
        (top*first).sum(1)/left,(top*repeated).sum(1)/left,
        (inside*repeated).sum(1)/(listed.clip(min=1)*left),
        (listed-established)/count.clip(min=1),listed/count.clip(min=1),
        p>=.45,p.max(1,keepdims=True)-p)
    for j,x in enumerate(features,5):
        saved[:,:,j]=x
    assert j+1==len(SPEAKER)
    saved[~valid]=0.
    rank=np.where(valid[:,None,:],r,PAD).astype('u1')
    mask=ids>=0
    assert np.isfinite(saved).all() and np.all((rank>10)==~valid[:,None,:])
    return Box(v=normalize(batch.x,batch.names),geometry=saved,ballot=rank,mask=mask)


def sample(molecular,graph,step=384):
    for rows,original in votes.extract(molecular,graph,step=step):
        yield rows,original,block(molecular,graph,rows,original)
