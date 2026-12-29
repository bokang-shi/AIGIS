"""Optional inference-time receptor controls calibrated on fixed training queries.

Every transformation uses the query, receptor metadata and training-reference
statistics only. The original receiver remains the unmodified default.
"""
from pathlib import Path
import json,hashlib
import numpy as np
import torch
from receiver18 import Receiver
POLICIES=('original','center','q95_shrink','q95','zscore','extreme','local_tail','anti_hub','popular','conditional','allocation_center','joint_tail','linked_slots','direct_first')
class Reference:
 def __init__(self,model,path):
  file=Path(path)
  receipt=json.loads(file.with_suffix('.json').read_bytes())
  with file.open('rb')as f:self.sha=hashlib.file_digest(f,'sha256').hexdigest()
  if list(receipt['outputs'].values())[0]['sha256']!=self.sha:raise ValueError('Calibration reference checksum mismatch')
  with np.load(file,allow_pickle=False)as x:r={k:x[k]for k in x.files}
  if str(r['fit_sha256'])!=model.fingerprint or str(r['axis_sha256'])!=model.axis or not np.array_equal(r['group'],model.group):
   raise ValueError('Receiver, roster and reference do not agree')
  self.model=model;self.group=model.g
  self.unknown=(self.group!=2).float()
  def profile(key):
   z=r[key]
   y=np.asarray([np.median(z[model.group==g])for g in range(3)],'f')
   return model.tensor(z),model.tensor(y[model.group])
  mu,cmu=profile('within_mean');sd,csd=profile('within_sd')
  q95,c95=profile('within_q95');q999,c999=profile('within_q999')
  q99,c99=profile('within_q99')
  t95,tc95=profile('template_q95')
  self.mean=mu;self.base=cmu
  self.ratio=(csd/sd.clamp_min(.10)).clamp(.5,2.)
  self.p95=q95;self.c95=c95
  self.template_delta=t95-tc95
  self.tail_delta=q95-c95
  # Receptor-specific width is shrunk to protect against sparse high tails.
  self.scale=((q99-q95).clamp_min(.15)+(c99-c95)).clamp_min(.25)
  self.extreme=(c999-c95)/(0.35*(c999-c95)+0.65*(q999-q95).clamp_min(.15))
  counts=model.tensor(r['selection_count'])
  self.freq=torch.log1p(counts/4.)
 def apply(self,e,policy):
  if policy not in POLICIES:raise ValueError('Unknown adjustment '+str(policy))
  out=dict(e);s=e['within'];x=e['template'];u=self.unknown
  if policy=='center':s=s-u*(self.mean-self.base)
  elif policy=='q95_shrink':s=s-.5*u*self.tail_delta
  elif policy=='q95':s=s-u*self.tail_delta
  elif policy=='zscore':s=torch.where(self.group==2,s,(s-self.mean)*self.ratio+self.base)
  elif policy=='extreme':s=torch.where(self.group==2,s,(s-self.p95)*self.extreme+self.c95)
  elif policy=='local_tail':s=torch.where(self.group==2,s,(s-self.p95)/self.scale)
  elif policy=='anti_hub':s=s-.55*u*self.freq
  elif policy=='popular':s=s+.55*u*self.freq
  elif policy=='conditional':s=s+.75*u*(e['response']+.5*e['transported'])
  elif policy=='allocation_center':x=x-.70*u*self.template_delta
  elif policy=='joint_tail':
   s=s-.5*u*self.tail_delta
   x=x-.70*u*self.template_delta
  elif policy=='linked_slots':x=x+.30*(self.group==1)
  elif policy=='direct_first':x=x+.30*(self.group==2)
  out.update(template=x,within=s)
  return out
class CalibratedReceiver(Receiver):
 def __init__(self,bundle,molecule_bank,reference,policy,device='cpu',**opts):
  super().__init__(bundle,molecule_bank,device=device,**opts)
  if policy not in POLICIES:raise ValueError('Unknown adjustment '+str(policy))
  self.policy=policy;self.adjust=Reference(self,reference)
 def evidence(self,*args):return self.adjust.apply(super().evidence(*args),self.policy)
 def predict(self,*args,**kwargs):
  y=super().predict(*args,**kwargs)
  y['policy']=np.asarray(self.policy);y['reference_sha256']=np.asarray(self.adjust.sha)
  return y

