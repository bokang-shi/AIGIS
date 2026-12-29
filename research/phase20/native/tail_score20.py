"""Molecule-conditional target support from frozen, disjoint historical responses."""
from pathlib import Path
from types import SimpleNamespace as Box
import hashlib,json
import numpy as np
from scipy.special import expit,logsumexp

WIDTH=96
SIZE=2117
BINS=160
BATCH=64
RAW=('direct','protein','scrambled','consensus','relocated','panel')
HEAD=('assigned_list','permuted_list','presence_list','reports_list',
      'assigned_sign','permuted_sign','presence_sign','reports_sign')
CHANNELS=('protein','direct','consensus','panel','assigned','reports',
          'presence','response','purity')
NL=len(CHANNELS)
CAP=6
MARGIN=12


def demand(x,why):
    if not x:raise ValueError(why)


def sha(f):
    with Path(f).open('rb')as fp:
        return hashlib.file_digest(fp,'sha256').hexdigest()


def sig(v):
    return hashlib.sha256(np.ascontiguousarray(v).view('u1')).hexdigest()


def aligned(head,names,posterior):
    """Return the molecular features available in every omission."""
    ix=[list(names).index(k)for k in RAW]
    demand(len(set(names))==len(names) and set(head)==set(HEAD)and
       posterior.ndim==3 and posterior.shape[1:]==(SIZE,len(names)), 'Bad coverage')
    base=np.stack([head[k]for k in HEAD],axis=-1)
    np.testing.assert_array_equal(base[...,-1],base[...,-2])
    p=posterior[...,ix].astype(np.float16).astype('f')
    out=np.concatenate((base,p),axis=2,dtype=np.float32)
    demand(len(out)>0 and np.isfinite(out).all(),'Non-finite inputs')
    return out


def probabilities(r):
    # Natural-log molecular mass, normalized within one receptor axis.
    h=r[:,:,:4]
    gp=r[:,:,len(HEAD):]
    log_active=-np.logaddexp(0.,-gp)
    classes=h-logsumexp(h,axis=1,keepdims=True)
    full=log_active-logsumexp(log_active,axis=1,keepdims=True)
    sign=-np.logaddexp(0.,-r[:,:,4])
    calibrated=classes[:,:,3]+sign
    calibrated-=logsumexp(calibrated,axis=1,keepdims=True)
    return np.stack((full[:,:,1],full[:,:,0],full[:,:,3],full[:,:,5],
                    classes[:,:,0],classes[:,:,3],classes[:,:,2],calibrated,sign),axis=-1)


def bins(a):
    return np.clip(np.floor((a+20.)*8.),0,BINS-1).astype(np.int32)


def prepared(x):
    """Construct the 96 proposals and local-context descriptors without labels."""
    demand(0<len(x)<=BATCH and x.shape[1:]==(SIZE,len(HEAD)+len(RAW)), 'Shape')
    a=probabilities(x)
    n=len(x)
    order=np.argsort(-a,axis=1,kind='stable')
    pos=np.empty_like(order,dtype='i4')
    label=np.arange(n)[:,None]
    np.put_along_axis(pos,order,np.broadcast_to(np.arange(SIZE)[None,:,None],order.shape),axis=1)
    # 6 × 12 locks can fill at most 72 places. All remaining scores are positive.
    priority=np.sum(1./(1.+pos[:,:,:CAP]),axis=2)
    lock=(pos[:,:,:CAP]<MARGIN).any(axis=2)
    priority+=lock*9.
    take=np.argsort(-priority,axis=1,kind='stable')[:,:WIDTH]
    demand(np.all(lock[label,take].sum(1)==lock.sum(1)), 'Lost a locked proposal')
    v=a[label,take]
    depth=pos[label,take].astype('f')
    peaks=a.max(axis=1,keepdims=True)
    local=x[label,take]
    basic=np.concatenate((local,v,np.log1p(depth),np.exp(v),1./(depth+1),v-peaks),axis=-1)
    # Pressure from the highest alternatives, with and without the candidate.
    best=np.take_along_axis(a,order[:,:13],axis=1)
    total=np.sum(np.exp(a),axis=1,keepdims=True,dtype='f8')
    mass=np.exp(v)/total
    rival=np.where(depth==0,best[:,1:2],best[:,:1])
    diversity=(depth[:,:,:CAP]<=3).sum(2).astype('f')
    consensus=(depth[:,:,:CAP]<12).sum(2).astype('f')
    judgement=np.stack((local[:,:,4]-local[:,:,5],local[:,:,4]-local[:,:,6],
            local[:,:,9]-local[:,:,10],local[:,:,11]-local[:,:,12],
            v[:,:,0]-v[:,:,1],v[:,:,4]-v[:,:,5],v[:,:,4]-v[:,:,6],
            v[:,:,4]-v[:,:,7],v[:,:,0]-v[:,:,7],diversity,consensus),axis=-1)
    ambiguity=np.stack((best[:,0]-best[:,1],best[:,0]-best[:,4],best[:,0]-best[:,12],
                        np.log(total[:,0])-peaks[:,0]),axis=2)
    pooled=np.broadcast_to(ambiguity.reshape(n,1,-1),(n,WIDTH,4*NL))
    context=np.concatenate((v-rival,v-best[:,9:10],judgement,pooled,
           -np.log(np.maximum(1.-mass,1.e-9))),axis=-1,dtype='f')
    view=np.concatenate((basic,context),axis=2,dtype=np.float16)
    demand(np.isfinite(view).all(),'Ill-conditioned slate')
    return Box(ids=take.astype('i2'),mass=v,values=view,basic=basic.shape[2],bins=bins(a))


def histogram(codes):
    """Query-count histogram. No labels enter this calibration."""
    n=len(codes)
    counts=np.empty((SIZE,NL,BINS),dtype='i4')
    target=np.arange(SIZE)*BINS
    for j in range(NL):
        z=codes[:,:,j]+target[None,:]
        counts[:,j]=np.bincount(z.ravel(),minlength=SIZE*BINS).reshape(SIZE,BINS)
    demand(np.all(counts.sum(-1)==n),'Incomplete references')
    return counts


def frequency_match(count,seed):
    # Shuffle within similar exposure and active propensity, using no true marks.
    hits=count[:,:CAP,120:].sum((1,2))   # mass >= exp(-5) across six channels
    total=count[:,5,105:].sum(-1)        # reported-mass channel only
    pressure=np.log1p(hits)+.45*np.log1p(total)
    rng=np.random.default_rng(seed)
    ids=np.lexsort((rng.random(SIZE),pressure))
    # Paired strata of 18-19 adjacent entries, always a derangement.
    output=np.arange(SIZE)
    for group in np.array_split(ids,117):
        choice=rng.permutation(group)
        output[choice]=np.roll(choice,1)
    demand(np.all(output!=np.arange(SIZE))and np.array_equal(np.sort(output),np.arange(SIZE)),
           'Invalid control assignment')
    return output.astype('i2'),np.quantile(np.abs(pressure[output]-pressure),[.5,.9,.99]).tolist()


class References:
    def __init__(self,count,seed):
        demand(count.shape==(SIZE,NL,BINS) and count.min()>=0, 'Corrupt reference')
        n=int(count[0,0].sum())
        demand(n>1 and np.all(count.sum(-1)==n),'Exposure counts')
        self.n=n
        self.assignment,self.gaps=frequency_match(count,seed)
        c=np.cumsum(count[:,:,::-1],axis=2,dtype='i4')[:,:,::-1]
        # Smooth equal values by midrank. The correction for severe ties is
        # explicit, as are both the tied count and the unweighted upper tail.
        self.table=np.stack([c,count],axis=-1)
        self.statics=np.log((n+1.)/(.5+c[:,:,[105,120]])).astype('f')

    def project(self,frame,shuffle=False):
        pos=frame.ids
        if shuffle:pos=self.assignment[pos]
        channel=np.arange(NL)[None,None]
        b=bins(frame.mass)
        actual=self.table[pos[...,None],channel,b]
        above=actual[:,:,:,0].astype('f')
        tied=actual[:,:,:,1].astype('f')
        rarity=np.log((self.n+1.)/(.5+above-.5*tied))
        tie=np.log1p(tied)
        baseline=self.statics[pos].reshape(*pos.shape,-1)
        # Keep receptor identities as dictionary keys only.
        return np.concatenate([rarity,tie,baseline,rarity+frame.mass],axis=-1,dtype='f2')


def combine(block,calibration,mode,cut):
    if mode=='single':return block[...,:cut]
    if mode=='competition':return block
    if mode=='rotated':return np.concatenate([block,calibration[...,1,:]],axis=-1)
    return np.concatenate([block,calibration[...,0,:]],axis=-1)

