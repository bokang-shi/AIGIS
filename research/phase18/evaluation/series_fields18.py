"""Label-free first-study evidence for a caller-specified library.

There is no assay, query, study, source or target-ID feature. The model sees
the five historical changes in observation logits, the conditional activity
logit, the frozen historical baseline and protein axes. The latter remove
shared low-rank receptor patterns prior to testing library coherence.
"""
import numpy as np
from scipy.sparse import csr_matrix
MIX=np.asarray([.26,.26,.13,.20,.15],'f')
LOCAL=('prior','directed','alignment','contrast','relations','annotation','residual',
       'reply','penalty','stable','joint_biology')
BACKGROUND=('affinity','unusual','selective','residual_lift','residual_z','sign_lift')
SERIES=('cohort','coincident','uplift','distinct','concentration','specific',
  'partial','partial_z','partial_match','peer_activity','direction','credible','strong_match')
COLUMNS=LOCAL+BACKGROUND+SERIES
def enforce(ok,message):
 if not ok:raise ValueError(message)
def mixture(raw):
 out=MIX[0]*raw[:,0].astype('f')
 for j in range(1,5):out+=MIX[j]*raw[:,j].astype('f')
 return out
class Comparison:
 """Independent fields and supplied-library moments on a common risk axis."""
 def __init__(self,raw,prior,basis,rows,reps,peers,scores,*,groups=None):
  n,p,k=raw.shape
  rows=np.asarray(rows);reps=np.asarray(reps)
  enforce(raw.dtype.kind=='f'and p==6 and prior.shape==(5,k)and len(basis)==k,'Channel contract')
  enforce(len(rows)>0 and rows.ndim==1 and min(rows)>=0 and max(rows)<n,'Focal rows')
  enforce(len(reps)>=2 and len(np.unique(reps))==len(reps)and min(reps)>=0 and max(reps)<n,'Representative rows')
  enforce(peers.shape==scores.shape==(len(rows),12)and peers.min()>=-1 and peers.max()<n,'Peer shape')
  enforce(np.isfinite(scores).all()and scores.min()>=0. and scores.max()<1.,'Similarity')
  active=(peers>=0)&(scores>.33)
  sorted_rows=np.sort(np.where(active,peers,-1),axis=1)
  enforce(not ((np.diff(sorted_rows,axis=1)==0)&(sorted_rows[:,1:]>=0)).any(),'Duplicate peer')
  i,j=np.nonzero(active);dest=peers[i,j]
  enforce(np.isin(dest,reps).all()and not (dest==rows[i]).any(),'Self or unregistered vote')
  self.subtract=None
  if groups is None:
   enforce(not np.intersect1d(rows,reps).size,'Require disjoint focal inputs for external reference')
   self.count=len(reps)
  else:
   enforce(len(groups)==n and not (groups[rows[i]]==groups[dest]).any(),'Excluded peer')
   codes,idx=np.unique(groups,return_inverse=True)
   idx=idx.ravel()
   freq=np.bincount(idx[reps],minlength=len(codes))
   self.count=(len(reps)-freq[idx[rows]]).astype('f')[:,None]
   enforce(self.count.min()>=1,'No background after self removal')
   self.depart=idx[rows]
   if np.max(freq)==1 and np.all(freq==1):
    where=np.empty(len(codes),dtype='i4');where[idx[reps]]=np.arange(len(reps))
    self.depart=where[self.depart]
    self.subtract='identity'
   else:self.subtract=csr_matrix((np.ones(len(reps),'f8'),(idx[reps],np.arange(len(reps)))),
                                    shape=(len(codes),len(reps)))
  mass=np.maximum(scores-.33,0.)**2*active
  total=mass.sum(1,keepdims=True);norm=mass/total.clip(1.e-7)
  self.weights=csr_matrix((norm[i,j].astype('f'),(i,dest)),shape=(len(rows),n))
  ess=1./(norm*norm).sum(1,keepdims=True).clip(1./12.)
  strength=np.sqrt(total/.28).clip(0.,1.)
  self.reliability=(strength*np.sqrt(ess/(ess+3.))).astype('f')
  self.raw=raw;self.rows=rows;self.reps=reps
  self.prior=np.einsum('j,jk->k',MIX,prior).astype('f')
  self.k=k
  self.basis=basis.astype('f')
  self.coord=np.empty((n,self.basis.shape[1]),'f')
  enforce(np.isfinite(self.basis).all()and np.isfinite(prior).all(),'Historical factors')
  # Factors are derived only from frozen protein states. A later row
  # cannot influence the fitted basis or any other row's projection.
  for start in range(0,n,128):
   sl=slice(start,start+128)
   v=mixture(raw[sl])
   self.coord[sl]=v@self.basis
 def background(self,x):
  table=x[self.reps].astype('f8')
  def mean(values):
   all0=values.sum(0)
   if self.subtract is None:delta=0.
   elif isinstance(self.subtract,str):delta=values[self.depart]
   else:delta=(self.subtract@values)[self.depart]
   return (all0-delta)/self.count
  centre=mean(table)
  var=(mean(table*table)-centre*centre).clip(0.)
  return centre.astype('f'),var.astype('f')
 def batch(self,start,stop):
  n=len(self.rows);r=self.rows;span=slice(start,stop)
  data=self.raw[:,:,span]
  weight=self.weights;power=self.reliability
  m=mixture(data)
  orthogonal=m-self.coord@self.basis[span].T
  observed=data[:,5].astype('f')
  focal=m[r];residual=orthogonal[r]
  mu,var=self.background(m)
  mu2,var2=self.background(orthogonal)
  response_mean,response_var=self.background(observed)
  sd=np.sqrt(var+.20);sd2=np.sqrt(var2+.14)
  amplitude=((focal-mu)/sd).clip(-6.,6.)
  rarity=((residual-mu2)/sd2).clip(-6.,6.)
  sign=observed[r]
  peer=weight@m;agreement=weight@orthogonal
  sign_vote=weight@observed
  spread=np.sqrt(((weight@(m*m))-peer*peer).clip(.03))
  specificity=((peer-mu)/sd).clip(-6.,6.)
  shift=((agreement-mu2)/sd2).clip(-6.,6.)
  consistency=(specificity/(1.+spread/sd))
  common=np.minimum(amplitude,specificity)
  alert=(sign-response_mean)/np.sqrt(response_var+.16)
  # A direction is positive for a receptor that is unusually well
  # supported both for the receiver and for its supplied partners.
  own=data[r,:5].astype('f')
  stable=np.minimum.reduce([own[:,0],own[:,1],own[:,2]])
  bio=np.minimum(.5*(own[:,3]+own[:,4]),focal)
  local=[self.prior[None,span],*tuple(own[:,j]for j in range(5)),residual,
         sign,-np.logaddexp(0.,-sign),stable,bio]
  background=[focal-mu,amplitude,np.maximum(amplitude-1.4,0.),residual-mu2,rarity,alert]
  series=[peer,peer-focal,peer-mu,specificity,consistency,common,agreement-mu2,shift,
          np.minimum(rarity,shift),sign_vote,sign_vote-sign,
          np.minimum(1.5,sign_vote)*np.tanh(specificity),np.maximum(common-1.3,0.)]
  out=np.empty((n,stop-start,len(COLUMNS)),'f')
  for j,value in enumerate((*local,*background)):out[:,:,j]=value
  for j,value in enumerate(series,len(local)+len(background)):out[:,:,j]=power*value
  if not np.isfinite(out).all():raise ValueError('Invalid series features')
  np.clip(out,-10.,10.,out=out)
  return out
def blocked(geometry,width=192):
 for start in range(0,geometry.k,width):
  stop=min(geometry.k,start+width)
  yield start,stop,geometry.batch(start,stop)
