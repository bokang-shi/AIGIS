"""Signed CPU supplement for family-transfer research. No model fitting at inference.

The interface matches spatial_cpu.Spatial but has separate experimental outputs.
A head must be fixed before inspecting a prospective query's outcome.
"""
import hashlib,math
from pathlib import Path
import numpy as np
if __package__:
 from .spatial_cpu import Spatial,_normalize,AXIS_SHA
else:
 from spatial_cpu import Spatial,_normalize,AXIS_SHA
PROJECTION_SHA='104a267a81d62b038f240bd7e122a1959281d18233862b4df09f52514fe8e337'
HEADS=('region','global_score','joint','mixture','standard','cover_joint','cover_standard','cover_global','cover_region')
class Projected(Spatial):
 def __init__(self,sitepack,projection,head='joint',strict_versions=True):
  if isinstance(sitepack,Spatial):
   self.a=sitepack.a;self.support=sitepack.support;self.accessions=sitepack.accessions
   self.axis_sha256=sitepack.axis_sha256;self.observed=sitepack.observed;self.prior=sitepack.prior
   self.conn=sitepack.conn;self.hashes=sitepack.hashes;self.scaffold=sitepack.scaffold;self.counts=sitepack.counts
  else:super().__init__(sitepack,strict_versions=strict_versions)
  if head not in HEADS:raise ValueError('Unregistered head')
  self.head=head
  with Path(projection).open('rb')as fp:
   if hashlib.file_digest(fp,'sha256').hexdigest()!=PROJECTION_SHA:raise ValueError('Unrecognized projection pack')
   fp.seek(0)
   with np.load(fp,allow_pickle=False)as obj:self.p={k:obj[k]for k in obj.files}
  if str(self.p['axis_sha256'])!=AXIS_SHA:raise ValueError('Incompatible axis')
  for v in self.p.values():v.flags.writeable=False
 def _project(self,fp,descriptor):
  a=self.a;p=self.p;chem=_normalize(np.arcsinh(descriptor/a['scale']))@a['phys_proj']*.5
  for j,m in enumerate(a['fp_proj']):
   v=_normalize(np.unpackbits(fp[:,j],axis=1).astype('f'))
   chem+=(v@m)*math.sqrt(.75/5)
  def sim(key):
   u=lambda name:p[key+'_'+name]
   z=np.clip((chem-u('loc'))/u('sd'),-5.,5.)@u('A').T
   z=z-z.mean(1,keepdims=True)
   z=(z/np.sqrt((z*z).mean(1,keepdims=True)+1.e-5))*u('gain')+u('bias')
   emb=_normalize((z/(1.+np.exp(-z)))@u('B').T)
   return (emb@u('vectors').T)*16.
  loc=[];glob=[]
  for j in range(3):
   key='latent'+str(j);slot=sim(key).reshape(len(fp),20429,4)+p[key+'_prior'];mx=slot.max(2)
   loc.append(np.log(np.exp(slot-mx[:,:,None]).sum(2))+mx);glob.append(sim('global'+str(j)))
  l=np.stack(loc).mean(0);g=np.stack(glob).mean(0)
  ls=(l-p['latent_mu'])/p['latent_sd'];gs=(g-p['global_mu'])/p['global_sd']
  l=l-p['latent_ln'];g=g-p['global_ln'];u=.5*(l+g);z=.5*(ls+gs)
  seq=p['sequence'];coverage=p['coverage']
  return dict(region=l+seq,global_score=g+seq,joint=u+seq,mixture=np.logaddexp(l,g)-math.log(2.)+seq,
     standard=z+seq,cover_joint=u+coverage,cover_standard=z+coverage,cover_global=gs+coverage,cover_region=ls+coverage)
 def _block(self,fp,descriptor):return self._project(fp,descriptor)[self.head]
 def all_scores(self,five,physical):
  """Experimental named full-rank channels. Supply already checked parent features."""
  fp=np.asarray(five);p=np.asarray(physical,dtype='f')
  if fp.dtype!=np.uint8 or fp.shape!=(len(fp),5,256)or p.shape!=(len(fp),32)or not len(fp)or not np.isfinite(p).all():
   raise ValueError('Expected [N,5,256] uint8 and [N,32] finite float inputs')
  rows={k:[]for k in HEADS}
  for i in range(0,len(fp),16):
   n=min(16,len(fp)-i);ix=i+np.minimum(np.arange(16),n-1)
   for k,v in self._project(fp[ix],p[ix]).items():
    if not np.isfinite(v).all():raise ArithmeticError('Nonfinite scores')
    rows[k].append(v[:n])
  return {k:np.vstack(v)for k,v in rows.items()}

