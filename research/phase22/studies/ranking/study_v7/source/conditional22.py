"""Prototype supplementary decision from molecular forecasts and historical signed assays.

The row count and catalogue are variable. The caller supplies aligned arrays of
master-axis target integers. Molecular forecasts are four ten-target slates
named base, gain, rank and sign. No evaluation cohort or group is read here.
The personal utility shortlist must include a proposed challenger. A Joint
decision additionally takes a distinct-owner neighbourhood supplied by the
caller. Empty or undersized libraries retain the incoming prediction.
"""
import numpy as np
from scipy.special import bdtrc
from scipy.sparse import csr_matrix
from types import SimpleNamespace as NS
K=10
def histories(row,target,active,blocked,proteins):
    """Rows represented by one concordant sign per historical ligand and receptor."""
    assert row.shape==target.shape==active.shape
    assert blocked.ndim==1 and blocked.dtype==bool
    assert np.isin(active,[-1,1]).all()
    assert row.min()>=0 and row.max()<len(blocked)
    assert target.min()>=0 and target.max()<proteins
    def build(y):
        k=(~blocked[row])&(active==y)
        q=csr_matrix((np.ones(k.sum(),'f'),(row[k],target[k])),shape=(len(blocked),proteins))
        assert not (q.data>1.).any()
        return q
    pos=build(1);neg=build(-1)
    assert pos.multiply(neg).nnz==0
    # Rows are proposed targets and columns are incumbents.
    return (pos.T@neg).toarray().astype('i4')
def position(menu,target):
    return np.where(menu[:,None,:]==target[:,:,None],np.arange(K,dtype='i2')+1,K+1).min(2)
def confidence(wins,losses):
    count=wins+losses
    p=np.ones(wins.shape,'f8')
    a=wins>0
    p[a]=bdtrc(wins[a]-1,count[a],.5)
    return p
def pool(sign,idx,candidate,former):
    """One sign vote per owner. Missing both gives no vote."""
    n=len(candidate)
    support=np.zeros(n,'i2')
    for j in range(idx.shape[1]):
        other=sign[idx[:,j]]
        x=position(other,candidate[:,None])[:,0]
        y=position(other,former[:,None])[:,0]
        support+=(x<y)
    return support
def concordance(gain,base,rank,sign):
    return (position(base,gain)>K)&(position(rank,gain)<=K)&(position(sign,gain)<=K)
def personal(d,base,rank,sign,inc,history):
    valid=d!=inc[:,:1]
    w=history[d,inc[:,:1]]
    loss=history[inc[:,:1],d]
    p=confidence(w,loss)
    aliases=concordance(d,base,rank,sign)
    return NS(valid=valid,wins=w,losses=loss,p=p,novel=aliases,sign=position(sign,d),prior_sign=position(sign,inc[:,:1]),prior_rank=position(rank,inc[:,:1]),prior_gain=position(d,inc[:,:1]))
def _network(ids,allowed,owners,region):
    if ids.ndim!=2 or len(ids)!=len(allowed) or ids.min()<0 or ids.max()>=len(ids):raise ValueError('neighbour addresses')
    if owners is None or region is None:raise ValueError('owner and library labels required')
    peers=ids[allowed]
    if not allowed[peers].all():raise ValueError('excluded sender')
    if not (region[allowed,None]==region[peers]).all():raise ValueError('cross-library edge')
    if not (owners[allowed,None]!=owners[peers]).all():raise ValueError('self edge')
    if not (np.diff(np.sort(owners[peers],axis=1),axis=1)>0).all():raise ValueError('repeated owner')
def calculate(inc,base,gain,rank,sign,allowed,history,neighbors=None,owners=None,region=None,
              *,alpha=.001,fraction=1./3,preference=.50,minimum=6):
    n=len(inc);q=np.arange(n)
    if history.ndim!=2 or history.shape[0]!=history.shape[1] or allowed.shape!=(n,) or allowed.dtype!=bool:
        raise ValueError('history and eligibility shapes')
    for v in (inc,base,gain,rank,sign):
        if not v.shape==(n,K) or v.dtype.kind not in 'iu':raise ValueError('expected a ten')
        if not np.all((v>=0)&(v<len(history))) or not (np.diff(np.sort(v,axis=1),axis=1)>0).all():
            raise ValueError('target addresses')
    f=personal(gain,base,rank,sign,inc,history)
    admitted=(f.p<=alpha)&((f.wins+f.losses)>=minimum)&f.valid&allowed[:,None]
    support=f.novel.astype('i2')
    if neighbors is None:
        # Require molecular and historical indications in the same direction.
        admitted&=f.novel&(f.sign<f.prior_sign)&(f.prior_gain<=3)&(f.prior_rank<=3)
        size=1
    else:
        _network(neighbors,allowed,owners,region)
        size=neighbors.shape[1]
        support=np.zeros_like(support)
        recipients=allowed&(size>=6)
        reference=gain[recipients]
        for j in range(size):
            g=neighbors[recipients,j]
            support[recipients]+=((reference[:,:,None]==gain[g,None,:])&f.novel[g,None,:]).any(2)
        admitted&=recipients[:,None]&(support>=size*fraction-1.e-6)
    score=(support.astype('f')/max(1,size) + .05*(f.wins-f.losses)/(f.wins+f.losses+4.) +
           .15*np.power(np.arange(1,K+1)[None]*position(rank,gain)*f.sign,-.25)*f.novel +
           .03*np.exp(.32*(1.-f.sign))*(f.sign<=K))
    gain_slot=np.where(admitted,score,-100.).argmax(1)
    candidate=gain[q,gain_slot]
    vote=admitted.any(1)
    if neighbors is None:
        second=(f.sign[q,gain_slot]<f.prior_sign[:,0]).astype('i2')
    else:
        second=pool(sign,neighbors,candidate,inc[:,0])
        vote&=second>=size*preference-1.e-6
    source=position(inc,candidate[:,None])[:,0]
    columns=np.broadcast_to(np.arange(K),(n,K)).copy()
    columns-=(columns<source[:,None])&(columns>=1)&vote[:,None]
    proposal=np.take_along_axis(inc,columns,axis=1)
    proposal[vote,0]=candidate[vote]
    return NS(orders=proposal,changed=vote,slot=gain_slot,rival=candidate,previous=source,confidence=f.p[q,gain_slot],
              nomination=support[q,gain_slot],sign=second,wins=f.wins[q,gain_slot],losses=f.losses[q,gain_slot])
