"""Pure independent adapter on ten existing predictions plus eight dated challengers."""
import numpy as np
MODES=('real','exchange','unpaired','history','absence','local')
HEADS=('record','response','retrieval')
SEEDS=(831019,172291,122717)
def inputs(k):return 'real' if k in ('history','absence','local')else k
def features(mode,known,views,t,x):
 assert mode in MODES and views.shape==(len(t),5,10)and t.shape==(len(x),18)
 assert np.isfinite(x).all()and np.array_equal(t[:,:10],views[:,0]) and (np.diff(np.sort(t,1),axis=1)>0).all()
 n,w=t.shape;fields={}
 def add(key,v,compare=False):
  assert key not in fields and v.shape==(n,w)
  fields[key]=v
  if compare:
   first=np.max(v,1,keepdims=True)
   second=np.partition(v,-2,axis=1)[:,-2:-1]
   fields[key+'_margin']=v-np.where(v==first,second,first)
   fields[key+'_max']=np.broadcast_to(first,v.shape)
 def prior():
  for i in range(5):
   pos=(views[:,i,None,:]==t[:,:,None])
   rank=np.where(pos.any(2),pos.argmax(2)+1,0)
   add('rank'+str(i),rank)
  add('role',known[t])
  crowd=sum((fields['rank'+str(i)]>0).astype('f')for i in (1,2,3,4))
  add('crowd',crowd,True)
  add('leader',sum((fields['rank'+str(i)]==1).astype('f')for i in (1,2,3,4)))
  add('seats',np.broadcast_to(known[t[:,:10]].sum(1,keepdims=True),t.shape))
 if mode!='local':prior()
 if mode!='history':
  obs,a,b,r,peak,all_mass,ap,bp,total,amount,weak=x.transpose(2,0,1)
  add('obs',obs,True);add('rad',r,True);add('peak',peak)
  add('breadth',obs-.36*r)
  add('disagreement',peak-obs)
  add('volume',total);add('registered',all_mass,True)
  add('excess',all_mass-total*.5,True)
  if mode!='absence':
   add('positive',a,True);add('weak',b,True)
   add('positive_mass',ap,True);add('weak_mass',bp)
   add('delta',a-b,True);add('change',ap-bp,True)
   add('positive_count',amount);add('weak_count',weak)
   add('preference',amount-weak)
   add('residual',ap-bp-(amount-weak)*.6,True)
 z=np.stack(list(fields.values()),axis=2).astype('f')
 assert np.isfinite(z).all()
 return z,tuple(fields)
def emit(t,x,scores):
 # Unobserved backgrounds are never assigned negative assay labels.
 p,r,a=[np.clip(scores[k],1.e-7,1-1.e-7)for k in HEADS]
 value=.5*(p*r+a)
 order=np.minimum(np.arange(t.shape[1])+1,11)
 base=np.where(order>10,14.,order)
 credit=.31*np.log(base)
 post=np.log(value)-credit
 def select(z,width=10):
  return np.take_along_axis(t,np.argsort(-z,axis=1,kind='stable')[:,:width],axis=1)
 def keep(z):
  pos=np.argsort(-z[:,:10],axis=1,kind='stable')
  return np.take_along_axis(t[:,:10],pos,axis=1)
 gate=np.arange(len(order))<10
 # Permit at most one new challenger, still requiring displacement by score.
 challenger=np.argmax(post[:,10:],axis=1)+10
 admit=(gate[None]|(np.arange(len(order))[None]==challenger[:,None]))
 hand=-np.log(base)+5.*(x[:,:,1]-.45).clip(0.)-1.25*(x[:,:,2]-.5).clip(0.)
 return {'main':select(post),'rank':keep(post),'membership':select(np.log(value)),
   'weak_cost':select(post-.65*p*(1.-r)),'single':select(np.where(admit,post,-np.inf)),
   'rule':select(hand),'observation':select(np.log(p)-credit),'product':select(np.log(p*r)-credit),
   'retrieval':select(np.log(a)-credit)}
def predict(t,x,views,known,mode,ensemble):
 z,names=features(mode,known,views,t,x)
 scores={}
 for k in HEADS:
  values=[]
  for m in ensemble[k]:
   assert tuple(m.feature_name())==names
   v=m.predict(z.reshape(-1,len(names)),num_threads=2)
   assert np.isfinite(v).all()
   values.append(v.reshape(t.shape))
  scores[k]=np.mean(values,axis=0)
 return emit(t,x,scores),scores
