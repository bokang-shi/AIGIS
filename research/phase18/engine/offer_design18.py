"""Response and exposure calibration for a common competition of 112 offers."""
import numpy as np
GAP=(5,6,9,10,11,12,15,16,17,23,27,32,34,38,39)
NATIVE=(4,5,7,10,12,14,16,18,19,23,24)
def design(x,u,v,addr,direct,control):
 n,k=x.shape[:2]
 assert k==112 and addr.shape==(n,64,3) and np.isfinite(x).all() and np.isfinite(u).all()
 r=x.astype('f');z=u.astype('f')
 region=np.where(np.arange(k)[None]>=64,2,np.where(np.pad(direct,((0,0),(0,48))),0,1))
 pos=np.arange(k)[None]-np.where(region==0,0,np.where(region==1,direct.sum(1,keepdims=True),64))
 assert pos.min()>=0
 base=np.pad(direct,((0,0),(0,48)))
 features=[r]
 def centered(q):return q-q.max(axis=1,keepdims=True)
 f=r[:,:,GAP]
 features.extend([centered(f),f-np.where(base[:,:,None],f,-1.e4).max(axis=1,keepdims=True)])
 win=(addr<20)
 lookup=v[np.arange(n)[:,None,None],np.arange(3)[None,None],np.minimum(addr,19)]
 led=lookup[:,:,:,NATIVE].astype('f')*win[...,None]
 pull=np.concatenate([win/(1.+addr.astype('f')),led.reshape(n,64,-1)],2)
 features.append(np.pad(pull,((0,0),(0,48),(0,0))))
 # Drop neural ordering for the no-teacher diagnostic. This arm still
 # includes the 48 neural proposals and cannot serve as a biology knockout.
 order=np.where((region==2)&(control=='hidden'),0,pos)
 features.append(np.stack([region,order,r[...,15]-r[...,10],r[...,16]-r[...,10],r[...,18]-r[...,24],r[...,1]-r[...,0]],2).astype('f'))
 if control!='hidden':
  alive=z[...,18]>0
  val=z[:,:,:18].reshape(n,k,6,3)
  obs,signal,amount=val.transpose(3,0,1,2)
  joint=obs-np.logaddexp(0.,-signal-.18*amount)
  joint=np.where(alive[...,None],joint,-90.)
  one=np.max(joint,axis=2);mu=joint.mean(2)
  features.extend([z,centered(joint).clip(-16.,0.),centered(obs).clip(-16.,0.),
   np.stack([one,mu,one-mu,joint.std(2),signal.mean(2),signal.std(2),amount.mean(2),mu-r[:,:,0],mu-z[:,:,18]],2)])
 out=np.concatenate(features,axis=2).astype('f',copy=False)
 assert np.isfinite(out).all()and out.shape[:2]==(n,k)
 return out,region

