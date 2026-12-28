"""Independent temporal policies, explicitly limited to ≤2 late exchanges.

Usage: packet, orders = temporal.independent(smiles)
       choices = alternatives(packet, orders)
No queried neighbours, class labels or cohort properties are needed.
"""
from itertools import combinations
import numpy as np

FLAGS=('active','weak','observed','conditional')
RULES=('screen_strict','recover_strict','selective','explore')
SUPPLY=('admitted','native')
DEFAULT='admit_true'
SECOND='minor_impact_aligned'
PAIRS=(DEFAULT,SECOND)
VIEWS=tuple(k+end for k in PAIRS for end in ('','_balanced','_screen'))
PRECISION=10_000_000
PAD=2637

def require(value,message):
    if not value:raise ValueError(message)
def compare(packet,orders):
    ids=packet.native;closed=packet.blocked
    require(isinstance(ids,np.ndarray) and ids.ndim==2 and ids.shape[1]==72 and ids.dtype.kind in 'iu',
            'expected [batch,72] native target IDs')
    require(ids.min(initial=0)>=-1 and ids.max(initial=0)<PAD,'unknown target or padding')
    got=np.sort(ids,axis=1)
    require(np.all((np.diff(got,axis=1)>0)|(got[:,1:]<0)),'duplicate native target')
    require(closed.shape==(len(ids),)and closed.dtype==bool,'invalid identity veto')
    for k in FLAGS:
        value=packet.raw[k]
        require(value.shape==ids.shape and value.dtype.kind=='f'and np.isfinite(value[ids>=0]).all(),
            'invalid '+k+' calibration')
    for name in VIEWS:
        a=orders[name]
        require(a.shape==(len(ids),10)and a.dtype.kind in 'iu'and np.all((a>=0)&(a<PAD)),'invalid order')
        require((np.diff(np.sort(a,1),axis=1)>0).all(),'duplicate displayed target')
def measures(x):
    """Constraint surrogates in 1e-7 integer units to make ties portable."""
    def logistic(v):
        return 1./(1.+np.exp(-np.clip(v.astype('d'),-60.,60.)))
    a,w,o,c=[logistic(x[k])for k in FLAGS]
    scales=[a,o*c,w,o*(1.-c)]
    return np.rint(PRECISION*np.stack(scales)).astype('i4')
def enumerate_set(original,ids,fields,supplied):
    """Batch-local exact enumeration on the 72 nominees in sorted ID order."""
    size,width=ids.shape
    rows=np.arange(size)
    match=ids[:,:,None]==original[:,None,:]
    allowed=(ids>=0)&~match.any(2)
    known=match.any(1)
    prior=match.argmax(axis=1)
    entering=np.where(allowed,ids,PAD)
    order=np.argsort(entering,axis=1,kind='stable')
    # Keep a fixed-width arithmetic rule. Clipping to the largest admissible
    # count in this block removes only invalid contenders from the search.
    upto=int(allowed.sum(1).max(initial=0))
    targets=entering[rows[:,None],order[:,:upto]]
    offered=supplied[rows[:,None],order[:,:upto]]
    values=fields[:,rows[:,None],order[:,:upto]]
    best={(pool,name):np.zeros(size,'i4')for pool in SUPPLY for name in RULES}
    result={k:original.copy() for k in best}
    for number in (1,2):
        if upto<number:break
        if number==1:
            first=np.arange(upto);second=None
            incoming=values
            available=targets<PAD
            memory=offered&available
        else:
            first,second=np.triu_indices(upto,1)
            incoming=values[:,:,first]+values[:,:,second]
            available=targets[:,second]<PAD
            memory=available&offered[:,first]&offered[:,second]
        # Strict greater-than preserves the lexicographic tie order, with
        # fewer exchanges taking priority over any two-item tie.
        for slots in combinations(range(5,10),number):
            valid=known[:,slots[0]]
            out=fields[:,rows,prior[:,slots[0]]]
            if number==2:
                valid=valid&known[:,slots[1]]
                out=out+fields[:,rows,prior[:,slots[1]]]
            if not valid.any():continue
            gain=np.minimum(incoming[0]-out[0,:,None],incoming[1]-out[1,:,None])
            avoid=np.minimum(out[2,:,None]-incoming[2],out[3,:,None]-incoming[3])
            for pool,source in zip(SUPPLY,(memory,available)):
                ok=source&valid[:,None]
                if not ok.any():continue
                strict=(gain>=0)&(avoid>=0)&ok
                selective=ok&(3*gain+avoid>=0)
                explore=ok&(gain+avoid>=0)
                for name,test,val in zip(RULES,(strict,strict,selective,explore),(avoid,gain,avoid,gain)):
                    maximum=np.where(test,val,-1)
                    arg=maximum.argmax(1)
                    score=maximum[rows,arg]
                    token=(pool,name);improve=score>best[token]
                    if not improve.any():continue
                    best[token][improve]=score[improve]
                    i=rows[improve];j=arg[improve];hit=first[j]
                    new=original[i].copy()
                    if number==1:new[:,slots[0]]=targets[i,hit]
                    else:
                        other=second[j]
                        swap=(values[0,i,other]+values[1,i,other])>(values[0,i,hit]+values[1,i,hit])
                        new[:,slots[0]]=targets[i,np.where(swap,other,hit)]
                        new[:,slots[1]]=targets[i,np.where(swap,hit,other)]
                    result[token][i]=new
    return result
def alternatives(packet,orders,*,anchor=DEFAULT,block=32):
    """Keep all protected inputs, replacing only suffix targets with valid native scores."""
    compare(packet,orders)
    require(anchor in PAIRS and isinstance(block,int)and block>0,'unrecognized mode')
    ids=packet.native;original=orders[anchor];blocked=packet.blocked
    result={s+'__'+r:original.copy()for s in SUPPLY for r in RULES}
    eligible=np.flatnonzero(~blocked)
    for start in range(0,len(eligible),block):
        take=eligible[start:start+block]
        online=ids[take]
        values=measures({k:np.where(online>=0,packet.raw[k][take],0.)for k in FLAGS})
        seen=np.hstack([orders[name][take]for name in VIEWS])
        stream=(online[:,:,None]==seen[:,None,:]).any(2)&(online>=0)
        options=enumerate_set(original[take],online,values,stream)
        for (s,r),v in options.items():result[s+'__'+r][take]=v
    for v in result.values():
        require(np.array_equal(v[blocked],original[blocked]),'protected identity changed')
        require(np.array_equal(v[:,:5],original[:,:5]),'leading positions changed')
        require(np.all((v!=original).sum(1)<=2)and np.all((v>=0)&(v<PAD)),'invalid replacement')
        require((np.diff(np.sort(v,1),axis=1)>0).all(),'duplicate after exchange')
    return result
