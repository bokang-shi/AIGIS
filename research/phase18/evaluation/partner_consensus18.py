"""Score historical partner convergence across chemistry-ranked donors.

This module accepts only historical scores, direct chemical evidence and the
approved reviewed axis. It has no cohort, fold, study or outcome inputs.
"""
import numpy as np
from partner_service18 import check,take,donor_credit,N
STREAM=('dominant','untrained','positive')
FIELDS=('combined','main','learned','fixed','third','coverage','effective','exposure','frequency','annotation')
def distributions(obj,reference,full,annotations):
 r=np.asarray(reference)
 f=np.asarray(full,dtype='f');a=np.asarray(annotations,dtype='f')
 check(f.shape==a.shape==r.shape==(N,),'Historical features')
 check(np.isfinite(f).all()and np.isfinite(r).all()and np.isfinite(a).all()and r.min()>=0,'Historical bounds')
 h=np.log1p(r).astype('f')
 balanced=.62*h+.85*f-.65*a
 broad=.5*h+f
 correction=(2.5*balanced,balanced,2.5*broad)
 orders=[]
 for arm,adjust in zip(STREAM,correction):
  ids=obj.ids[arm]
  score=obj.score[arm].astype('f')+adjust[ids]
  order=np.argsort(-score,axis=1,kind='stable')
  orders.append(take(ids,order))
 return np.stack(orders,axis=1),[f,h,a]
def project(slate,prop,q,w,n_donors=6,prefix=16):
 # Sum votes for the same target over role-specific histories. We keep
 # several views separately so a historical-only control can omit any of them.
 n=len(q)
 key=np.argsort(-w,axis=1,kind='stable')[:,:n_donors]
 ix=take(q,key);mass=take(w,key).clip(0)
 mass/=mass.sum(1,keepdims=True).clip(1.e-8)
 x=slate[ix,:,:prefix]
 # Build (query, donor, candidate) triplets in stable occurrence order.
 # A present donor must have a positive mass.
 code=(np.arange(n,dtype='i4')[:,None]*n_donors+np.arange(n_donors,dtype='i4')[None,:])
 raw=code[:,:,None,None]*N+x
 pick=mass>0
 k=raw[pick].reshape(-1)
 # Reciprocal credit decays gently. Agreement between distinct donors is
 # calculated after pooling all views of a given donor at that candidate.
 i=np.argsort(k,kind='stable')
 d=np.r_[0,1+np.flatnonzero(np.diff(k[i]))]
 u=k[i[d]];which=u//N
 donor=which%n_donors;query=which//n_donors
 weights=(1.+np.arange(prefix,dtype='f'))**-.52
 r=weights[i%prefix]
 split=(i//prefix)%len(STREAM)
 f=np.column_stack([np.add.reduceat(r*(split==j),d) for j in range(len(STREAM))])
 score=.49*f[:,0]+.32*f[:,1]+.19*f[:,2]
 h=mass[query,donor]
 a=score*h
 qq=(query*N+u%N)
 j=np.argsort(qq,kind='stable')
 b=np.r_[0,1+np.flatnonzero(np.diff(qq[j]))]
 unique=qq[j[b]]
 targets=unique%N
 def pool(z):return np.add.reduceat(z[j],b,axis=0,dtype='f8').astype('f')
 combined=pool(a);main=pool(score*(donor==0));named=pool(f*h[:,None])
 coverage=pool(h*(score>.11))
 effective=combined**2/pool(a*a).clip(1.e-8)
 result=np.column_stack([combined,main,named,coverage,effective,*(v[targets]for v in prop)])
 count=np.bincount(unique//N,minlength=n)
 check(count.min()>=prefix,'Proposal occupancy')
 return unique,result,count
def priorities(values):
 combined,main,learned,fixed,third,cover,eff,prior,freq,anno=values.T
 # The partner votes discount highly connected donors. A winning partner
 # can recur for several donors, or have locally strong chemistry evidence.
 consensus=.55*combined+.25*main+.20*np.sqrt(combined*main)
 corroboration=consensus*(.62+.28*cover+.10*eff.clip(1,3))
 separate=.19*main+.42*learned+.39*fixed
 exceptional=combined*(.4+.46*cover+.14*eff.clip(1,3))
 eligible=(.55*combined+.45*main)*np.exp(.19*prior+.14*freq-.14*anno)
 return dict(consensus=consensus,corroboration=corroboration,distinct=exceptional,prior=eligible,
       linked=learned,fixed=fixed,high=separate,primary=main)
def pool_winners(unique,features,count,score,width=16):
 n=len(count)
 check(count.min()>=width,'Candidate coverage')
 # Preserve target index as the deterministic tie order after repeated
 # historical feature values.
 order=np.lexsort((unique,-score,unique//N))
 rank=np.arange(len(order))-np.repeat(np.cumsum(count)-count,count)
 j=order[rank<width].reshape(n,width)
 return (unique[j]%N).astype('i2'),score[j],features[j]
def proposals(obj,slate,prop,chem_ids,features,variants=('corroboration',)):
 q,w=obj.eligible(chem_ids,features)
 n=len(q);result={}
 for lo in range(0,n,384):
  sl=slice(lo,lo+384)
  u,info,counts=project(slate,prop,q[sl],w['positive'][sl])
  controls=priorities(info)
  for k in variants:
   v=controls[k]
   name=(k+'_ids',k+'_score',k+'_fields')
   items=pool_winners(u,info,counts,v)
   for key,out in zip(name,items):
    if key not in result:result[key]=np.empty((n,)+out.shape[1:],out.dtype)
    result[key][sl]=out
 return result
