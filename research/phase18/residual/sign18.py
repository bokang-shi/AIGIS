"""Conditional evidence on the fixed challenge slate. Main comparison is label exchange."""
import numpy as np
VARIANTS=('exposure','frequency','exchange','full','recent','early')
HEADS=('response','active','weak')
SEEDS=(173209,338119,409111)
def features(key,decision,known,views,t,x,past,new):
 assert key in VARIANTS
 z,names=decision.features('absence',known,views,t,x)
 if key=='exposure':return z,names
 w={}
 def add(name,v,relative=False):
  assert name not in w and v.shape==t.shape
  w[name]=v
  if relative:
   lead=v.max(1,keepdims=True);second=np.partition(v,-2,axis=1)[:,-2:-1]
   w[name+'_margin']=v-np.where(lead==v,second,lead)
 for prefix,source in [('early',past),('recent',new)]:
  def put(k,v,contrast=False):add(prefix+'_'+k,v,contrast)
  count,prior,variable,studies,near,mass,strength,main,within,permuted,baseline=source.transpose(2,0,1)
  put('size',count);put('prior',prior);put('mixed',variable);put('studies',studies)
  put('near',near,True);put('mass',mass,True);put('influence',strength)
  if key=='frequency'or (key in ('recent','early')and key!=prefix):continue
  if key=='exchange':main,within=permuted,baseline
  put('fit',main,True);put('within',within,True);put('between',main-within)
  put('estimate',prior+main,True);put('local',prior+within,True)
  put('unfavorable',near*(.5-.5*(prior+main).clip(-1,1)),True)
  put('favorable',near*(.5+.5*(prior+main).clip(-1,1)),True)
 if key in ('full','exchange'):
  for s in ('fit','within','estimate'):
   a=w['early_'+s];b=w['recent_'+s]
   add('trend_'+s,b-a);add('confirm_'+s,np.minimum(a,b),True)
 result=np.concatenate((z,np.stack(list(w.values()),2).astype('f')),axis=-1)
 assert np.isfinite(result).all()
 return result,tuple(list(names)+list(w))
def issue(order,known,t,veto,record,response,active,weak):
 # No label, query role, study, target identity index or series grouping enters this decision.
 hits=order[:,:,None]==t[:,None,:]
 assert hits.sum(2).min()==hits.sum(2).max()==1
 def at(x):return np.take_along_axis(x,hits.argmax(2),axis=1)
 p=.5*(at(active)+at(record*response));w=.5*(at(weak)+at(record*(1.-response)))
 # Protect unfamiliar positions. Only rank one can initiate a swap.
 legal=known[order]&known[order[:,0:1]]&(~veto[:,None])
 idx=np.arange(len(order));r=np.arange(1,11)
 prior=r**(-.31)
 a=p*prior
 def select(score,ok):
  best=np.argmax(np.where(legal&ok,score,-np.inf),axis=1)
  # A no-op covers the all-unsupported and veto cases.
  dest=order.copy();dest[idx,best]=order[:,0];dest[:,0]=order[idx,best]
  assert np.array_equal(np.sort(order,1),np.sort(dest,1))
  assert np.array_equal(order[~legal],dest[~legal])
  return dest
 arms={}
 for name,cost in [('active',0.),('moderate',.40),('equal',1.),('double',2.)]:
  s=a-cost*w
  arms[name]=select(s,True)
  if cost==1.:
   arms['matched']=select(s,(p>=.5*p[:,:1])&(w<=w[:,:1]))
   arms['pair']=select(s,(at(record)>=.15)&(at(record)[:,:1]>=.15)|(r==1))
   arms['restrained']=select(s,(p>=.8*p[:,:1])&(w<=w[:,:1]))
   arms['adjacent']=select(s,r<=2)
 return arms
