"""Repeat the same calibrated 36-member route on complete and complementary libraries."""
import hashlib
from types import SimpleNamespace as NS
import numpy as np
from library_graph19 import canonical
from library_profile19 import KEYS
from library_direct19 import slots,take
from signed_service19 import ids,verify
from series_depth19 import terms
from series_rate19 import rerank
import censored_peers19 as peers
import portable_depth19 as prior
NAMES=('by_hash','resample','radius','alternating_radius','shape','alternating_shape')
CLASSES={'full':np.arange(6),'random':np.array([0,1]),'similar':np.array([2,4]),
         'spaced':np.array([3,5]),'mixture':np.arange(2,6)}

def segmentation(fp,raw,neutral,safe):
    """Assign all admitted aliases together, including transitive components."""
    component,allowed,rep=canonical(raw,neutral,fp,safe)
    output=np.full((len(fp),len(NAMES)),-1,'i1')
    if len(rep)<2:return output
    groups=np.array([hashlib.sha256(row).digest() for row in fp[rep]],'V32')
    def choose(k,order,interleave=False):
        labels=np.empty(len(component),'i1')
        labels[component[rep[order]]]=((np.arange(len(rep))%2)if interleave else np.arange(len(rep))>=len(rep)//2)
        output[allowed,k]=labels[component[allowed]]
    choose(0,np.arange(len(rep)))
    choose(1,np.argsort([hashlib.sha256(b'second'+h.tobytes()).hexdigest()for h in groups],kind='stable'))
    for start,views,seed in ((2,(0,1),1484),(4,(2,3,4),2257)):
        # A deterministic random hyperplane tree orders 24-bit signatures.
        # Its first split separates similar molecules. Its parity split
        # instead separates adjacent molecular signatures whenever possible.
        rng=np.random.default_rng(seed)
        votes=0.
        for v in views:
            x=np.unpackbits(fp[rep,v],axis=1).astype('f')
            vectors=(2*rng.integers(0,2,(2048,24),dtype=np.int32)-1).astype('f')
            votes=votes+x@vectors
        bits=(votes>=0).astype('i8')
        code=bits@(1<<np.arange(bits.shape[1]))
        scan=np.argsort(code,kind='stable')
        choose(start,scan);choose(start+1,scan,True)
    for col in output.T:
        counts=np.bincount(col[rep])
        verify(len(counts)==2 and abs(int(counts[0])-int(counts[1]))<=1,'identity balance')
        verify(np.all(col[allowed]>=0)and np.all(col[~allowed]<0),'blocked component')
    return output

def base(forest,fp,raw,neutral,primary,native,score,safe):
    field=prior.field_for(forest,fp,raw,neutral,primary,native,score,safe)
    v=prior.make(field,forest.app.ok,fp,raw,neutral,safe,'blend')
    x=prior.batch(v,'own')
    t=terms(x,10)
    admitted,exposure=peers.alternatives(x,t,v.packed,forest.app.ok,safe)
    return dict(soft=admitted['soft'],local=admitted['local'],wide=admitted['offered'],pre=v.original,head=x.start,
                support=v.clear,confidence=v.strength[:,0]-v.strength[:,1],opportunity=exposure['eligible_pairs'])

def issue(forest,fp,raw,neutral,primary,native,score,safe,*,compare=None):
    _,allowed,_=canonical(raw,neutral,fp,safe)
    part=segmentation(fp,raw,neutral,safe)
    def call(j):
        return base(forest,fp[j],raw[j],neutral[j],primary[j],native[j],{k:score[k][j]for k in KEYS},allowed[j])
    all_=call(np.arange(len(primary)))
    for key,x in all_.items():
        if x.ndim==2:
            ids(x,forest.app.ok)
            np.testing.assert_array_equal(x[~all_['support']],primary[~all_['support']])
    if compare:
        for k,v in compare.items():np.testing.assert_array_equal(all_[k],v)
    result=dict(partition=part,primary=primary)
    result.update({k:x.copy()for k,x in all_.items()})
    for key,v in all_.items():
        start=primary if v.ndim==2 else np.zeros_like(v)
        result['split_'+key]=np.repeat(start[None,...],len(NAMES),axis=0)
    if np.any(part>=0):
        for t,column in enumerate(part.T):
            for label in (0,1):
                j=np.flatnonzero(column==label)
                if len(j)<2:continue
                out=call(j)
                for key,x in out.items():result['split_'+key][t,j]=x
    return result

def advance(order,permits,limit=10):
    n=len(order);j=np.arange(n)
    rank=np.broadcast_to(np.arange(10),(n,10)).copy()
    for i in range(1,limit):
        for k in range(i,0,-1):
            previous=rank[:,k-1].copy()
            go=(rank[:,k]==i)&permits[j,previous,i]
            rank[go,k-1]=i;rank[go,k]=previous[go]
    return take(order,rank)

def compare(x,condition,source='soft',group='full',basis='soft'):
    base=x[basis];chosen=CLASSES[group];sub=x['split_'+source][chosen]
    allowed=x['split_support'][chosen]&x['support'][None,:]
    ranks=np.stack([slots(s,base)for s in sub])
    present=(ranks<=10)&allowed[:,:,None]
    a=ranks[:,:,:,None];b=ranks[:,:,None,:]
    eligible=present[:,:,:,None]&present[:,:,None,:]
    count=eligible.sum(0)
    favour=((b<a)&eligible).sum(0)
    n=len(sub)
    if condition=='consensus':passage=favour>=n-1 if n>2 else favour==2
    elif condition=='strict':passage=favour==n
    elif condition=='loose':passage=(favour>=3)&(favour>count-favour)
    elif condition=='majority':passage=favour>n/2.
    elif condition=='mean':
        prior0=np.log(np.arange(1,11))
        rate=(np.where(present,np.log(ranks),prior0[None,None,:])).mean(0)
        value=.5*(prior0+rate)
        return take(base,np.argsort(value,axis=1,kind='stable'))
    else:raise ValueError('unknown ordering rule')
    return advance(base,passage)

def replace(x,start,*,lock=3,required=5,source='soft'):
    # A proposed challenger must recur across partitions more often than a
    # discarded member. No more than one swap, at the discarded slot.
    if not 1<=lock<10:raise ValueError('protection')
    sub=x['split_'+source]
    eligible=x['split_support']&x['support'][None,:]
    voters=np.where(eligible[:,:,None],sub,-1).transpose(1,0,2)
    candidates=voters.reshape(len(start),-1)
    popularity=np.sum((candidates[:,:,None]==candidates[:,None,:]),2)
    old=np.sum((start[:,:,None]==candidates[:,None,:]),2)
    outside=~(start[:,:,None]==candidates[:,None,:]).any(1)
    qualified=(candidates>=0)&outside&(popularity>=required)
    rank=np.arange(10)[None,:]+1.
    # Score by vote count first and reciprocal rank second.
    utility=popularity+np.sum((voters[:,:,None,:]==candidates[:,None,:,None])/rank,axis=(1,3))/7.
    choice=np.argmax(np.where(qualified,utility,-np.inf),1)
    discard=9-np.argmin(old[:,lock:][:,::-1],1)
    i=np.arange(len(start))
    accept=qualified[i,choice]&(old[i,discard]<popularity[i,choice])
    y=start.copy();j=i[accept]
    y[j,discard[j]]=candidates[j,choice[j]]
    np.testing.assert_array_equal(y[:,:lock],start[:,:lock])
    return y

def predict(x,known,*,operation='consensus'):
    out=compare(x,'consensus')
    if operation=='member':out=replace(x,out)
    elif operation!='consensus':out=compare(x,operation)
    ids(out,known)
    np.testing.assert_array_equal(out[~x['support']],x['primary'][~x['support']])
    return out
