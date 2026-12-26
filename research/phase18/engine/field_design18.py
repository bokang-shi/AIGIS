"""Within-query features for the direct / extended candidate contest.
No absolute protein, molecule, population, date, scaffold or assay IDs.
"""
import numpy as np
GAPS=(5,6,7,8,9,10,11,12,15,16,17,22,23,27,32,33,34,35,36,38,39)
LOCAL=(4,5,6,7,10,12,13,14,16,17,18,19,20,23,24)
def assemble(a,b,restrict=False,limited=False):
 old,ids=a['ids'],b['ids']
 n,width=ids.shape
 assert width==64 and old.shape==(n,3,20)
 # True native slots are the first 32 distinct old nominees. The broad
 # surface can independently recover a later nominee beyond that cut.
 index=np.arange(width)[None]
 flag=ids[:,:,None,None]==old[:,None]
 present=flag.any(-1)
 is_base=(index<32)&present.any(2)
 assert not np.any(np.diff(is_base.astype('i1'),axis=1)>0)
 assert np.all(is_base.any(1))
 kept=(is_base if restrict else np.ones_like(is_base))
 w=b['features'].astype('f')
 assert w.shape==(n,width,40) and np.isfinite(w).all()
 gaps=w[:,:,GAPS]
 mx=np.where(kept[:,:,None],gaps,-1e5).max(1,keepdims=True)
 prior=np.where(is_base[:,:,None],gaps,-1e5).max(1,keepdims=True)
 u=np.stack((is_base,index/(.1+is_base.sum(1,keepdims=True)),present.sum(2),
             (w[...,15]-w[...,10]),(w[...,16]-w[...,10]),(w[...,1]-w[...,0]),
             (w[...,2]-w[...,0]),w[...,18]-w[...,24],
             w[...,15]-w[...,11],w[...,27]-w[...,23]),axis=2).astype('f')
 x=[w,gaps-mx,gaps-prior,u]
 if not limited:
  which=flag.argmax(-1)
  v=a['features'][np.arange(n)[:,None,None],np.arange(3)[None,None],which]
  v=v[:,:,:,LOCAL].astype('f')
  v=np.where(present[:,:,:,None],v,0.)
  joint=present/(1.+which)
  x.extend((joint.astype('f'),v.reshape(n,width,-1)))
 feat=np.concatenate(x,axis=2)
 assert np.isfinite(feat).all()
 return feat,is_base
