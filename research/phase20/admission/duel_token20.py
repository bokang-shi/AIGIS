"""Immutable width expansion, compact-address checks and blind signal retrieval."""
import numpy as np
from types import SimpleNamespace as NS
import admit20 as c

WIDTH=72+3*128
CUT=72
TOTAL=23
STAMP='6ae2a48591a29a450499942969d08aa4745e823b07be155b3ee6ae12ebe0ca5a'
SOURCE=c.STORE/'broad_A'
def expand(native,top):
    """For one or many queries, retain every nomination and pad with -1."""
    n=len(native)
    if native.shape!=(n,CUT)or top.shape!=(n,128,3)or not n:raise ValueError('Nominee shape')
    if (native>=c.S).any()or(native< -1).any()or(top<0).any()or(top>=c.S).any():raise IndexError('Nominee')
    code=np.sort(native,axis=1)
    assert not np.any((code[:,1:]>=0)&(np.diff(code,axis=1)==0))
    assert (native>=0).sum(1).min()>=10
    r=np.arange(n)[:,None]
    extra=np.zeros((n,c.S+1),bool)
    extra[r,top.reshape(n,-1)]=True
    extra[r,native]=False
    sizes=extra.sum(1)
    assert np.all(sizes<=WIDTH-CUT)
    rows,targets=np.nonzero(extra)
    ids=np.full((n,WIDTH),-1,'i2');ids[:,:CUT]=native
    ids[rows,CUT+np.arange(len(rows))-(sizes.cumsum()-sizes)[rows]]=targets
    rank=np.zeros((*ids.shape,3),'i1')
    # First place gets 127, rank 128 gets 1, omissions zero. The logarithm
    # resolves the most decision-relevant ranks in the first ten positions.
    discounts=np.rint(1.+126.*(1.-np.log(np.arange(1,129))/np.log(128))).astype('i1')
    temp=np.zeros((n,c.S+1),'i1')
    for j in range(3):
        t=top[:,:,j]
        assert not np.any(np.diff(np.sort(t,axis=1),axis=1)==0)
        temp.fill(0)
        temp[r,t]=discounts
        rank[:,:,j]=temp[r,ids]
    return ids,rank
def index(eligible,q):
    doc=c.note(SOURCE/'packet.json',STAMP)
    assert doc['labels_opened']==False and doc['labels']==0
    assert doc['targets']==c.sig(eligible)and doc['query']==c.sig(q)
    assert doc['files']==c.code(doc['files'])
    z=c.read(c.pin(SOURCE/'mask.npz',doc['positions']))
    c.eq(z['eligible'],eligible);c.eq(z['q'],q)
    assert doc['top']==c.sig(z['top'])
    bits=np.unpackbits(z['bits'],count=c.S,axis=1)
    addresses=np.flatnonzero(bits.ravel()).astype('i4')
    assert doc['entries']==c.sig(addresses)
    del bits
    raw=np.empty((len(addresses),20),'i1')
    offset=0
    for item in doc['chunks']:
        path=SOURCE/item['name'];assert path.stat().st_size==item['bytes']
        x=c.read(c.pin(path,item['key']))['x']
        assert x.dtype==np.int8 and x.shape==(item['n'],20)
        raw[offset:offset+len(x)]=x;offset+=len(x)
    assert offset==len(addresses)and doc['values']==c.sig(raw)
    return NS(addresses=addresses,top=z['top'],signal=raw)
def batch(d,native,rows):
    ids,rank=expand(native,d.top[rows])
    want=(rows[:,None]*c.S+ids).astype('i4')
    good=ids>=0
    loc=np.searchsorted(d.addresses,want[good])
    c.eq(d.addresses[loc],want[good])
    out=np.zeros((*ids.shape,TOTAL),'i1')
    out[:,:,:20][good]=d.signal[loc]
    out[:,:,20:]=rank
    return ids,out
def fresh(native,raw,curve,gp):
    """Build the same packet after the three historical mask calls."""
    from scipy.special import log_expit
    from broad_packet20 import signals
    if raw.shape!=(len(native),c.S,3,2)or not np.all(np.isfinite(raw)):raise ValueError('Mask forecasts')
    active=raw[:,:,:,0]+log_expit(raw[:,:,:,1])
    top=np.argsort(-active,axis=1,kind='stable')[:,:128].astype('i2')
    ids,rank=expand(native,top)
    r,i=np.nonzero(ids>=0)
    out=np.zeros((*ids.shape,TOTAL),'i1')
    out[r,i,:20]=signals(raw,curve,gp,r,ids[r,i])
    out[:,:,20:]=rank
    return ids,out

