"""Original-axis opt-in transfer using only a fresh Independent Prediction call.

Accepts individual forecasts and a supplied alias-safe chemistry graph.
No fixed query index, laboratory, document or benchmark outcome is used.
The roster remains the original 2,117 eligible targets. This is a second
application, separate from research orders requiring prior Joint forecasts.
"""
from types import SimpleNamespace as Box
import numpy as np
from scipy.special import expit
from scipy.sparse import csr_matrix
from signed_service19 import SignedGraph,verify,ids,scatter,decide,signed,D

GRAPH='d4ec75cd5db2f5472c2de3563364410572c7870c1aaa5ca2f4019b1593f4e5bd'
def take(a,j):return np.take_along_axis(a,j,axis=1)
def merge(arrays):
    count=sum(v.shape[1]for v in arrays)
    n=len(arrays[0])
    used=np.zeros((n,D+1),bool);used[:,-1]=True
    num=np.zeros(n,'i4');rows=np.arange(n)
    combined=np.full((n,count),-1,'i2')
    for arr in arrays:
        for k in arr.T:
            use=~used[rows,k]
            combined[rows[use],num[use]]=k[use]
            used[rows,k]=True
            num+=use
    return combined
def slots(source,target):
    result=np.full((len(source),D+1),source.shape[1]+1,'i2')
    result[np.arange(len(result))[:,None],source]=np.arange(1,source.shape[1]+1)
    result[:,-1]=source.shape[1]+1
    return take(result,target)
def stable_top(x,k):
    output=np.full((x.shape[0],k),-1,'i2')
    x=x.tocsr()
    x.sum_duplicates();x.sort_indices()
    for i in range(len(output)):
        start,end=x.indptr[i:i+2]
        scores=x.data[start:end]
        ix=np.argsort(-scores,kind='stable')[:k]
        ix=ix[scores[ix]>1.e-7]
        output[i,:len(ix)]=x.indices[start:end][ix]
    return output
def at(x,candidates):
    row,pos=np.nonzero(candidates>=0)
    v=np.zeros(candidates.shape,'f')
    v[row,pos]=np.asarray(x[row,candidates[row,pos]]).ravel()
    return v
def features(app,graph,primary,native,active,weak):
    primary=ids(primary,app.ok)
    native=ids(native,app.ok)
    verify(primary.shape==(len(native),10)and (primary>=0).all(),'Primary top ten required')
    verify(active.shape==weak.shape==native.shape,'Wrong score shape')
    a=expit(np.asarray(active,'f'));w=expit(np.asarray(weak,'f'))
    strength=np.arange(1,11,dtype='f')**-1.20
    display=scatter(primary,strength)
    votes=app.votes(primary,native,a,w)
    weight=graph.weights
    verify(weight.shape==(len(primary),len(primary))and not weight.diagonal().any(),'Invalid peers')
    peer=weight@display
    x,y=weight@votes[0],weight@votes[1]
    suggested=x@app.bank['plus_plus']+y@app.bank['minus_plus']
    near=x@app.bank['strict']
    candidates=merge([primary,native,stable_top(peer,18),stable_top(suggested,16),stable_top(near,12)])
    vote0=at(peer,candidates)
    score0=at(weight@scatter(native,a),candidates)
    opposite=at(weight@scatter(native,w),candidates)
    panel=app.project(votes,candidates,'empirical',weight)
    bio=app.project(votes,candidates,'strict',weight)
    active0=at(scatter(native,a),candidates)
    weak0=at(scatter(native,w),candidates)
    boundary=slots(primary,candidates)
    rank=-np.log(boundary.astype('f'))-.20*(boundary>10)
    truth=graph.trust[:,None]
    # A vote of .075 is about one middle-to-tail appearance per neighbour.
    nomination=truth*np.log1p(vote0/.075)
    evidence=truth*np.log((score0+.04)/(opposite+.04))
    prior=np.log((.04+active0)/(.04+weak0))
    return Box(candidates=candidates,level=truth,rank=rank,prior=prior,
            nomination=nomination,evidence=evidence,empirical=truth*signed(panel),
            biology=truth*signed(bio),panel=panel,bio=bio)
def alternative(frame,name):
    t=frame
    # The harmonic peer vote and signed projection operate in different units.
    w=t.nomination
    empirical,biology=t.empirical,t.biology
    initial=t.rank+1.15*w
    bridge=initial+.24*t.evidence+.12*t.prior
    if name=='spacing':return initial,initial
    if name=='direct':return bridge,bridge
    if name=='match':return bridge+1.70*empirical,bridge+.48*biology
    if name=='protect':return bridge+.90*empirical,bridge+.20*biology
    if name=='strong':return bridge+2.60*empirical,bridge+.78*biology
    raise ValueError('Method')
def order(app,primary,frame,mode):
    entry,place=alternative(frame,mode)
    final=decide(frame.candidates,entry,place,app.ok)
    keep=frame.level.ravel()<=0.
    final[keep]=primary[keep]
    return final
