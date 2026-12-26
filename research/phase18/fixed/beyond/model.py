"""Dual logits for observed registration and conditional activity.

The fitted signs use only actually measured ligand-target combinations.
Membership, raw ordering and replacement decisions are evaluated later.
"""
from anchors import *
import numpy as np
from scipy.special import expit,logit
def fields(name):
 if name=='native':return ['native']
 if name=='support':return ['native','support']
 assert name in VIEWS
 return ['native','support',name]
def terms(blocks,names,mode,loc):
 i,j=loc
 out=[];head=[]
 for field in fields(mode):
  out.append(blocks[field][i,j])
  head.extend([field+'__'+name for name in names[field]])
 assert len(head)==len(set(head))
 return np.column_stack(out),head
def design(descriptor,a):
 return ((a.astype('d')-np.asarray(descriptor['centre']))/np.asarray(descriptor['scale'])).clip(-6.,6.)
def predict(descriptor,a,head):
 assert descriptor['columns']==head and a.shape[-1]==len(head)
 w=np.asarray(descriptor['beta']);x=design(descriptor,a)
 return x@w[1:]+w[0]
def fit(a,head,y,w,ridge):
 assert a.shape==(len(y),len(head))and np.isfinite(a).all()
 assert w.min()>0 and np.unique(y).tolist()==[0.,1.]
 # Means and scales are calculated on training addresses only. Sigmoid
 # extrapolation on unfamiliar chemistry is bounded by train-fold clipping.
 params=dict(columns=head,centre=a.mean(0,dtype='d').tolist(),
      scale=a.std(0,dtype='d').clip(.015).tolist(),ridge=ridge)
 X=np.column_stack([np.ones(len(a)),design(params,a)])
 w=w.astype('d');y=y.astype('d')
 p=np.full(X.shape[1],ridge,'d');p[0]=1.e-5
 beta=np.zeros(len(p),'d');beta[0]=logit(w@y/w.sum())
 def cost(b):
  z=X@b
  return w@(np.logaddexp(z,0.)-y*z)+.5*(p*b)@b
 start=prev=cost(beta)
 for epoch in range(36):
  f=expit(X@beta);res=X.T@(w*(f-y))+p*beta
  h=X.T@(X*(w*f*(1-f))[:,None]);h.flat[::len(p)+1]+=p
  update=np.linalg.solve(h,res)
  dec=float(update@res)
  if dec<1.e-9:break
  size=1.
  for attempt in range(40):
   alt=beta-update*size;test=cost(alt)
   if test<=prev-1.e-4*dec*size+2.e-8:
    beta=alt;prev=test;break
   size*=.5
  else:raise ArithmeticError('IRLS step did not descend')
 assert dec<1.e-8 and prev<=start
 params.update(beta=beta.tolist(),increment=dec,loss=prev,initial=start,training=len(y),
               calls=epoch,positives=int(y.sum()))
 return params
def apply(blocks,names,method,loc,head):
 a,columns=terms(blocks,names,method,loc)
 result=predict(head,a,columns)
 assert np.isfinite(result).all()
 return result
def score_block(values,ids,compressed,covered,model,views=None):
 modes=VIEWS if views is None else views
 blocks,names=inspect(compressed,ids,covered,modes)
 blocks['native'],names['native']=baseline(values)
 loc=np.indices(ids.shape)
 j=tuple(w.ravel()for w in loc)
 logits=apply(blocks,names,'support',j,model['registration']).reshape(ids.shape)
 prediction={k:apply(blocks,names,k,j,model[k]).reshape(ids.shape)for k in modes}
 return logits,prediction
