"""Experimental chemistry-only peer selection. No fitted data or benchmark paths."""
import hashlib
import numpy as np

SALTS=(32749,92083,57347)
def split_keys(packed,salt):
    """Partition unique chemistry representatives independently of their presentation order."""
    packed=np.asarray(packed)
    if packed.shape[1:]!=(5,256) or packed.dtype!=np.uint8:raise ValueError('Use five 2048-bit fingerprints.')
    prefix=('AIGIS-Joint-v1-'+str(int(salt))+'-').encode('ascii')
    return np.fromiter((int.from_bytes(hashlib.sha256(prefix+x.tobytes()).digest()[:8],'little')%10 for x in packed),
         count=len(packed),dtype=np.int8)

def counts(u):
    """Number of one-bits in a packed binary array's last dimension."""
    if hasattr(np,'bitwise_count'):
        return np.bitwise_count(u).sum(-1,dtype='i4')
    lookup=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(1,dtype='u1')
    return lookup[u].sum(-1,dtype='i4')
def diversity(fp,areas,candidates,prefix):
    """Maximum radius-two Tanimoto to any previously selected peer."""
    length=len(candidates)
    best=np.zeros(length,'f')
    for a in range(0,length,3072):
        sl=slice(a,a+3072);j=candidates[sl];p=prefix[sl]
        overlap=counts(fp[j,None]&fp[p])
        best[sl]=(overlap/(areas[j,None]+areas[p]-overlap).clip(min=1)).max(1)
    return best
def select(packed,pool,edge,setting):
    """Select twelve votes from up to 120 sorted, distinct-identity proposals.

    packed is the original uint8 [N,5,256] supplied library. pool [N,120] is
    sorted by .42*circular + .58*blend with the established canonical tie order.
    Inert or absent positions may be -1. edge carries both similarities.
    Each candidate must belong to another chemical identity group. The caller
    enforces this property using the released duplicate guard.
    """
    density,method=setting.split('_')
    if density not in ('fixed','thin') or method not in ('near','center','diverse','redundant'):
        raise ValueError('Unknown density or chemistry selection')
    n=len(packed)
    if pool.shape!=(n,120) or edge.shape!=(n,120,2) or packed.shape!=(n,5,256):
        raise ValueError('Shape mismatch')
    if np.any((pool< -1)|(pool>=n)) or not np.isfinite(edge).all():raise ValueError('Invalid input')
    rows=np.arange(n)
    if np.any(pool==rows[:,None]):raise ValueError('Self peer')
    ok=(pool>=0)&(edge[:,:,0]>.33)
    degree=ok.sum(1)
    budget=ok[:,:12].sum(1) if density=='fixed' else (degree+9)//10
    if not np.all((budget<=12)&(budget<=degree)):raise ValueError('Invalid budget')
    order=np.argsort(~ok,axis=1,kind='stable')
    ids=np.take_along_axis(pool,order,axis=1)
    sims=np.take_along_axis(edge,order[:,:,None],axis=1)
    score=.42*sims[:,:,0]+.58*sims[:,:,1]
    fp=packed[:,0];areas=counts(fp)
    out=np.full((n,12),-1,'i4');values=np.zeros((n,12,2),'f')
    for j in range(12):
        a=rows[budget>j]
        if not len(a):continue
        lo=j*degree[a]//budget[a];hi=(j+1)*degree[a]//budget[a]
        mid=(lo+hi-1)//2
        if not j or method=='near':take=np.full(len(a),j)
        elif method=='center':take=mid
        else:
            # Restrict the two contrastive arms to identical chemistry calipers
            # around the same centroid. Priority in ties is original peer rank.
            width=(hi-lo).max()
            columns=lo[:,None]+np.arange(width)
            valid=columns<hi[:,None]
            columns=np.where(valid,columns,mid[:,None])
            valid&=np.abs(score[a[:,None],columns]-score[a,mid,None])<=.02
            valid&=np.abs(sims[a[:,None],columns,0]-sims[a,mid,0,None])<=.02
            h,k=np.nonzero(valid)
            probe=ids[a[h],columns[h,k]]
            highest=diversity(fp,areas,probe,out[a[h],:j])
            criterion=np.full(columns.shape,np.inf,'f')
            criterion[h,k]=highest if method=='diverse' else -highest
            take=columns[np.arange(len(a)),criterion.argmin(1)]
        out[a,j]=ids[a,take];values[a,j]=sims[a,take]
    ordered=np.sort(out,axis=1)
    if not np.array_equal((out>=0).sum(1),budget) or ((ordered[:,1:]==ordered[:,:-1])&(ordered[:,1:]>=0)).any():
        raise ValueError('Inconsistent count or repeated peer')
    return out,values
def route(signed,full,alternative,known):
    """Apply the alternative only if the supported history includes the signed leader."""
    signed=np.asarray(signed);known=np.asarray(known)
    if known.ndim!=1 or known.dtype!=bool or signed.ndim!=2 or signed.shape[1]!=10:
        raise ValueError('Expected known flags and ten signed predictions')
    for x in (signed,full,alternative):
        if x.shape!=signed.shape or ((x<0)|(x>=len(known))).any() or (np.diff(np.sort(x,axis=1),axis=1)<=0).any():
            raise ValueError('Invalid proposed order')
    return np.where(known[signed[:,0],None],alternative,full)

