"""Opt-in, supplied-library only. No role moves, fresh proposals or assay labels."""
import numpy as np
from scipy.special import logit
from pair_credible19 import prior,guard
from pair_consensus19 import Evidence
from context_ballot19 import split
from library_graph19 import components

def take(a,b):
    return np.take_along_axis(a,b,axis=1)

def local(known,veto,fp,raw,neutral,order,nominees,probability):
    n=len(fp)
    if fp.dtype!=np.uint8 or fp.shape!=(n,5,256)or not n or not fp[:,0].any(1).all():raise ValueError('fingerprints')
    if known.shape!=(20429,)or known.dtype!=bool or known.sum()!=1593:raise ValueError('support')
    for k in (raw,neutral):
        if k.shape!=(n,)or k.dtype.kind not in 'US'or not np.all(np.char.str_len(k)==14):raise ValueError('identities')
    if veto.shape!=(n,)or veto.dtype!=bool:raise ValueError('clearance')
    for x,w in ((order,10),(nominees,18)):
        if x.shape!=(n,w)or x.dtype.kind not in 'iu'or x.min()<0 or x.max()>=len(known):raise ValueError('order')
        if np.any(np.diff(np.sort(x.astype('i4'),1),axis=1)==0):raise ValueError('repeated target')
    if probability.shape!=(3,n,18,3)or not np.isfinite(probability).all()or probability.min()<0 or probability.max()>1:
        raise ValueError('three trained heads per seed')
    alias=components(raw.astype('S14'),neutral.astype('S14'),fp)
    eligible=np.bincount(alias,weights=veto)[alias]==0
    observed,sign,reported=np.moveaxis(np.mean(probability,axis=0,dtype='f8'),2,0)
    match=order[:,:,None]==nominees[:,None,:]
    where=match.argmax(2)
    use=match.any(2)&known[order]&eligible[:,None]
    def score(prob):
        aligned=take(prob,where)
        return np.where(use,logit(np.clip(aligned,1.e-6,1.-1.e-6)),0.)
    active=score(.5*(observed*sign+reported))
    signed=score(sign)
    return alias,use,active,signed
def head(fp,alias,use,order,active,signed):
    all_,near,far=split(order,alias,use[:,:2].all(1),None,fp)
    score=.5*(active+signed)
    margin=score[:,0]-score[:,1]
    leader=guard(near,order,margin)
    return leader,all_,near,far,margin
def side(order,first,*arrays):
    back=(order[:,:,None]==first[:,None,:]).argmax(1)
    assert np.array_equal(take(order,back),first)
    return tuple(take(x,back)for x in arrays)
def support(fp,alias,use,order,first,depth):
    """Leave the recipient's entire alias out. Conflicted speakers abstain."""
    n=len(fp)
    _,group=np.unique(alias,return_inverse=True);group=group.ravel()
    r=fp[:,0].copy().view('V256').ravel()
    # Choose one chemistry representative for a transitive alias. Repeating
    # an exact record does not change either the chemistry or its lone vote.
    perm=np.lexsort((r,group));g=group[perm]
    select=perm[np.r_[True,g[1:]!=g[:-1]]]
    x=np.unpackbits(fp[select,0],axis=1).astype('f')
    mass=x.sum(1)
    a,b=np.triu_indices(depth,1);k=len(a)
    def key(ids):
        left=ids[:,a].astype('i8');right=ids[:,b].astype('i8')
        code=np.minimum(left,right)*20429+np.maximum(left,right)
        return code.ravel(),(left<right).ravel()
    # Top sets are identical before and after the first-pair correction.
    pairs,fwd=key(first);old,yes=key(order)
    local=use[:,a]&use[:,b]
    can=local.ravel()
    g=np.repeat(group,k)
    # Lookup a single consistent direction per alias and unordered pair,
    # including multiple members of an alias reaching different positions.
    occ=np.flatnonzero(can)
    cells=np.unique(old[occ])
    per=np.lexsort((g[occ],old[occ]));ii=occ[per]
    where=np.r_[0,1+np.flatnonzero((g[ii][1:]!=g[ii][:-1])|(old[ii][1:]!=old[ii][:-1]))]
    total=np.zeros(n*k,'i4');plus=total.copy()
    top=int(np.max(g)+1)
    if not len(occ):return total.reshape(n,k),plus.reshape(n,k)
    valid=np.minimum.reduceat(yes[ii],where)==np.maximum.reduceat(yes[ii],where)
    unique=ii[where[valid]]
    assert len(np.unique(old[unique]*top+g[unique]))==len(unique)
    order0=np.argsort(pairs,kind='stable')
    ranges=np.searchsorted(pairs[order0],cells)
    limits=np.searchsorted(pairs[order0],cells,side='right')
    starts=np.searchsorted(old[unique],cells)
    ends=np.searchsorted(old[unique],cells,side='right')
    for start,end,j,m in zip(ranges,limits,starts,ends):
        # The rule below requires three separate voters.
        if m-j<3:continue
        source=unique[j:m]
        voters=g[source]
        bank=x[voters].T
        for offset in range(start,end,256):
            q=order0[offset:min(offset+256,end)]
            ix=g[q]
            h=x[ix]@bank
            union=mass[ix,None]+mass[voters][None]-h
            near=(5*h>=2*union)&(union>0)&(ix[:,None]!=voters)
            total[q]=near.sum(1)
            plus[q]=(near&(fwd[q,None]!=yes[source][None,:])).sum(1)
    assert np.all((plus>=0)&(plus<=total))
    return total.reshape(n,k),plus.reshape(n,k)
def insert(before,move,depth):
    """A challenger passes only those it directly defeats. No transitive edges."""
    n=len(before)
    idx=np.broadcast_to(np.arange(depth),(n,depth)).copy()
    i=np.arange(n)
    for j in range(2,depth):
        for k in range(j,0,-1):
            u=idx[:,k-1].copy()
            win=(idx[:,k]==j)&move[i,u,j]
            idx[win,k]=u[win];idx[win,k-1]=j
    result=before.copy();result[:,:depth]=take(before,idx)
    return result
def expansion(fp,alias,use,order,first,x,y,depth):
    count,wins=support(fp,alias,use,order,first,depth)
    valid,active,signed=side(order,first,use,x,y)
    a,b=np.triu_indices(depth,1)
    both=valid[:,a]&valid[:,b]
    # Reversing the initially accepted head pair a second time is forbidden.
    enabled=both&(count>=3)&(b>=2)
    weight=(2.*wins-count)/np.sqrt(count.clip(1))
    scale=1.645
    margins=.5*((active[:,a]-active[:,b])+(signed[:,a]-signed[:,b]))
    choices=dict(primary=weight>scale+prior(margins),
        preserve=(a>0)&(weight>scale+prior(margins)),
        sensitive=(weight>scale+prior(margins))&(signed[:,a]<=signed[:,b]),
        exposure=weight>scale+prior(active[:,a]-active[:,b]),
        exposure_only=weight>scale,stable=(weight/count.clip(1)**.25)>scale+prior(margins))
    out={}
    for name,choice in choices.items():
        win=np.zeros((len(order),depth,depth),bool)
        win[:,a,b]=choice&enabled
        z=insert(first,win,depth)
        assert np.array_equal(first[~valid],z[~valid])
        assert np.array_equal(np.sort(first,1),np.sort(z,1))
        out[name]=z
    return out
def controls(order,all_,near,far,margin,repetitions=12):
    """Simulation only. Recipient-conditional draws control degree and pair."""
    limit=np.minimum(near.voters,far.voters)
    out={}
    for i in range(repetitions):
        rng=np.random.default_rng(912371+i)
        for name,v,k in (('mixed',all_,near.voters),('close',near,limit),('other',far,limit)):
            hit=np.zeros(len(k),'i4');use=k>0
            hit[use]=rng.hypergeometric(v.other[use],(v.voters-v.other)[use],k[use])
            value=Evidence(hit,k,v.available)
            out[name+'_'+str(i)]=guard(value,order,margin)
    return out
