"""Experimental union of direct receiver nominations and analogue measurements.

The returned arrays describe 12 receiver slots plus up to 24 distinct
chemistry-supported slots. Padding is masked before ranking or learning.
"""
import numpy as np
def rank(z):return 1+np.argsort(np.argsort(-z,axis=1,kind='stable'),axis=1,kind='stable')
def take(x,j):return np.take_along_axis(x,j,axis=1)
def known_bank(seats,cid,cv):
 direct=seats['ids'][:,:12].astype('i4');n=len(direct)
 chems=cid.astype('i4');f=cv.astype('f')
 exist=f[:,:,0]>0
 assert np.all(exist.any(1))
 ids=np.concatenate([direct,chems],1)
 equal=ids[:,:,None]==chems[:,None,:];equal &=exist[:,None,:]
 valid=np.concatenate([np.ones_like(direct,bool),exist&~equal[:,:12,:].any(1)],1)
 have=equal.any(2)
 x=f[np.arange(n)[:,None],equal.argmax(2)]*have[:,:,None]
 named={}
 def add(k,val):
  if val.ndim==1:val=np.broadcast_to(val[:,None],valid.shape)
  assert val.shape==valid.shape
  named[k]=val.astype('f')
 for j,name in enumerate(('usual','broad','peak','effective_count','active','peak_active','broad_active','baseline','kind','exact','potency','support','promiscuity','nearest','specific','sharpness','agreement','breadth')):
  if j in (13,14,15,17):add('global_'+name,f[:,0,j])
  else:add('path_'+name,x[:,:,j])
 # The same union supplies all comparators and training heads. Only evidence
 # and ranks enter a head. Absolute biochemical identities are never features.
 cols=list(seats['columns']);z=seats['x'][:,:12].astype('f')
 for k in ('observations','standard','response','transported','local','excess','active','residual','within','within_gap','within_span','prior','direct_strength','recipient_strength','nearest_profile','concentration_chemical'):
  a=z[:,:,cols.index(k)]
  if k in ('direct_strength','recipient_strength','nearest_profile','concentration_chemical'):add('query_'+k,a[:,0])
  else:
   val=np.full(valid.shape,np.nan,'f');val[:,:12]=a;add('existing_'+k,val)
 early=np.zeros_like(ids,'f');early[:,:12]=1/np.sqrt(1.+np.arange(12))
 add('anchor',early);add('documented',have);add('joint',have&(early>0))
 rank_sp=x[:,:,2]*(.1+.9*x[:,:,4])
 rank_risk=rank_sp*(.25+.75*x[:,:,5])*(.9+.1*x[:,:,16])
 rank_smooth=np.sqrt(x[:,:,0]*x[:,:,2])*(.18+.5*x[:,:,4]+.32*x[:,:,5])
 rank_any=x[:,:,2]
 order={}
 for k,m in [('sharp',rank_sp),('conservative',rank_risk),('overlap',rank_smooth),('association',rank_any)]:
  ordinal=np.where(have,1./np.sqrt(rank(np.where(valid,m,-np.inf))),0.)
  add(k+'_rank',ordinal)
  add(k+'_margin',m)
  order[k]=m+.0000001*early
 order['combined']=.55*named['sharp_rank']+.45*early
 return dict(ids=ids,valid=valid,x=np.stack(list(named.values()),2),names=list(named),order=order)
def choose(bank,value,num=12):
 score=np.where(bank['valid'],value,-np.inf)
 ix=np.argsort(-score,axis=1,kind='stable')[:,:num]
 ids=take(bank['ids'],ix)
 assert take(bank['valid'],ix).all() and (np.diff(np.sort(ids,axis=1),axis=1)>0).all()
 return ids,ix
def precomputed(bank):
 return {k:choose(bank,v,10)[0]for k,v in bank['order'].items()}
