"""Exact finite-slate maximization with singleton and symmetric pair credit.

If u[i] = E[Y_i / D] and c[i,j] = E[Y_i Y_j / D], expected average
precision through rank K has a subset recurrence. D=max(1,total positives)
in the complete evaluation population of one query. This optimizer is exact
for the input utilities. Estimated probabilities are uncertain and a utility
regularizer, if supplied, changes the objective.
"""
from __future__ import annotations
import os,itertools
from functools import lru_cache
import numpy as np
try:
 from numba import njit,prange
 HAVE_ACCEL=True
except ImportError:
 HAVE_ACCEL=False
@lru_cache(48)
def topology(width,k):
 n=1<<width
 size=np.array([x.bit_count() for x in range(n)],'i1')
 low=np.array([(x&-x).bit_length()-1 for x in range(n)],'i1')
 members=np.zeros((n,width),'i1')
 valid=np.nonzero((size>0)&(size<=k))[0].astype('i4')
 for m in valid:
  # In an exact tie keep earlier original candidates ahead.
  members[m,:size[m]]=[i for i in range(width-1,-1,-1)if m&(1<<i)]
 return size,low,members,valid
def numpy_dp(u,c,k,shift):
 n,width=u.shape
 size,low,members,valid=topology(width,k)
 out=np.empty((n,k),'i2')
 for first in range(0,n,2048):
  stop=min(n,first+2048)
  a=np.ascontiguousarray(u[first:stop].T);b=np.ascontiguousarray(c[first:stop].transpose(1,2,0))
  old=np.full((1<<width,len(a.T)),-np.inf,'d');parent=np.zeros(old.shape,'i1')
  old[0]=0
  for m in valid:
   for last in members[m,:size[m]]:
    prev=int(m)^(1<<int(last))
    z=a[last].copy()
    for h in members[prev,:size[prev]]:z+=b[last,h]
    v=old[prev]+z/(int(size[m])+shift)
    pick=v>old[m]
    parent[m,pick]=last
    np.maximum(v,old[m],out=old[m])
  terminal=np.flatnonzero(size==k);m=terminal[old[terminal].argmax(0)]
  idx=np.arange(len(m))
  for j in range(k-1,-1,-1):
   last=parent[m,idx].astype('i4')
   out[first:stop,j]=last;m^=(1<<last)
  assert (m==0).all()
 return out
if HAVE_ACCEL:
 @njit(parallel=True,cache=False)
 def accelerated(u,c,k,shift,size,low,members,valid):
  n,width=u.shape;end=1<<width
  result=np.empty((n,k),np.int16)
  for q in prange(n):
   values=np.empty(end,np.float64);lastpos=np.empty(end,np.int16)
   utility=np.empty((end,width),np.float64)
   values[0]=0.
   for j in range(width):utility[0,j]=u[q,j]
   optimum=-np.inf;chosen=0
   for index in range(len(valid)):
    mask=valid[index];r=size[mask]
    # Update the incident contribution of every possible next item, using
    # a one-bit-smaller state that has already been evaluated.
    if r<k:
     pos=low[mask];prev=mask^(1<<pos)
     for j in range(width):utility[mask,j]=utility[prev,j]+c[q,pos,j]
    best=-np.inf;tail=0
    for t in range(r):
     j=members[mask,t];prev=mask^(1<<j)
     value=values[prev]+utility[prev,j]/(r+shift)
     if value>best:
      best=value;tail=j
    values[mask]=best;lastpos[mask]=tail
    if r==k and best>optimum:
     optimum=best;chosen=mask
   for j in range(k-1,-1,-1):
    tail=lastpos[chosen]
    result[q,j]=tail
    chosen^=(1<<tail)
  return result
def order(single,pair,k,protect=0,engine='auto'):
 single=np.asarray(single,dtype='d');pair=np.asarray(pair,dtype='d')
 n,width=single.shape
 if not 0<k<=width<=16 or not 0<=protect<k:raise ValueError('width, k or protected count')
 if pair.shape!=(n,width,width)or not np.isfinite(single).all()or not np.isfinite(pair).all():
  raise ValueError('non-finite or mismatched credit matrices')
 if not np.allclose(pair,pair.transpose(0,2,1),atol=1.e-9,rtol=1.e-7):raise ValueError('asymmetric matrix')
 if engine not in ('auto','numpy','numba'):raise ValueError(engine)
 if engine=='numba'and not HAVE_ACCEL:raise RuntimeError('Numba unavailable')
 n_select=k-protect;free=width-protect
 if free>14:raise ValueError('reduce the number of free slots')
 u=np.ascontiguousarray(single[:,protect:]+pair[:,:protect,protect:].sum(1))
 c=np.ascontiguousarray(pair[:,protect:,protect:])
 if HAVE_ACCEL and engine!='numpy':
  result=accelerated(u,c,n_select,protect,*topology(free,n_select))
 else:
  result=numpy_dp(u,c,n_select,protect)
 pref=np.broadcast_to(np.arange(protect,dtype='i2'),(n,protect))
 out=np.hstack([pref,result+protect])
 assert out.shape==(n,k)and np.all(out>=0)and np.all(out<width)
 assert (np.diff(np.sort(out,1),axis=1)>0).all()
 return out
def value(u,c,rank):
 n,k=rank.shape
 q=np.arange(n)[:,None];credits=u[q,rank].copy()
 for j in range(1,k):
  credits[:,j]+=c[q,rank[:,j:j+1],rank[:,:j]].sum(1)
 return (credits/np.arange(1,k+1)).sum(1)
def tests():
 rng=np.random.default_rng(9206)
 for width,k,protect in [(7,5,2),(6,6,0),(7,4,0),(5,3,1)]:
  single=rng.normal(size=(6,width));m=rng.normal(size=(6,width,width));pair=.5*(m+m.transpose(0,2,1))
  baseline=order(single,pair,k,protect,'numpy')
  if HAVE_ACCEL:np.testing.assert_array_equal(baseline,order(single,pair,k,protect,'numba'))
  actual=value(single,pair,baseline)
  opt=np.full(len(single),-np.inf)
  for suffix in itertools.permutations(range(protect,width),k-protect):
   seq=np.asarray((*range(protect),*suffix))
   opt=np.maximum(opt,value(single,pair,np.broadcast_to(seq,(len(single),k))))
  np.testing.assert_allclose(actual,opt,atol=1.e-10)
  neq=order(single[:1],pair[:1],k,protect)
  np.testing.assert_array_equal(neq,baseline[:1])
 y=rng.random((36,12))<.27
 total=y.sum(1,keepdims=True).clip(1)
 z=y/total;c=z[:,:,None]*y[:,None,:]
 ranked=order(z,c,10,3)
 b=np.take_along_axis(y,ranked,1)
 truth=(b*b.cumsum(1)/np.arange(1,11)).sum(1)/total.ravel()
 np.testing.assert_allclose(value(z,c,ranked),truth,rtol=1.e-11)
 # Full ties preserve prefix and stable source order.
 z=np.zeros((5,12));np.testing.assert_array_equal(order(z,z[:,:,None]*z[:,None,:],10),np.tile(np.arange(10),(5,1)))
 print('exact singleton/pair credit passed exhaustive, denominator, prefix and singleton tests, acceleration',HAVE_ACCEL)
if __name__=='__main__':tests()

