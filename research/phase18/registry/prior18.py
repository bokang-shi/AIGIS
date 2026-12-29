"""Optional measurement-propensity reordering for unsupported reviewed proteins."""
from pathlib import Path
import json,hashlib
import numpy as np
from receiver18 import Receiver
VIEWS=('sequence','geometry','regions','random_regions','dated','annotations','network','coverage','shuffled','intrinsic','early','full')
POLICIES={'original':('full',0.,0.,0.),**{k:(k,.18,0.,0.)for k in VIEWS},
 'full_low':('full',.08,0.,0.),'full_high':('full',.36,0.,0.),'full_both':('full',.18,.10,0.),
 'early_both':('early',.18,.10,0.),'full_linked':('full',.18,0.,.30)}
class Exposure:
 """Calibration is frozen to one fit. It contains no query or assay labels."""
 def __init__(self,model,source):
  file=Path(source)
  receipt=json.loads(file.with_suffix('.json').read_bytes())
  with file.open('rb')as f:self.sha=hashlib.file_digest(f,'sha256').hexdigest()
  if self.sha not in {v['sha256']for v in receipt['outputs'].values()}:raise ValueError('Exposure checksum mismatch')
  with np.load(file,allow_pickle=False)as z:
   if str(z['axis_sha256'])!=model.axis or str(z['fit_sha256'])!=model.fingerprint:raise ValueError('Wrong exposure fit or catalogue')
   self.q={k:model.tensor(z[k])*(model.g!=2).float()for k in VIEWS}
  self.m=model
 def apply(self,ev,policy):
  key,order,allocation,linked=POLICIES[policy]
  v=self.q[key];y=dict(ev)
  if order:y['within']=ev['within']+order*self.m.scale*v
  if allocation:y['template']=ev['template']+allocation*v
  if linked:y['template']=y['template']+linked*(self.m.g==1)
  return y
class ExposureReceiver(Receiver):
 def __init__(self,bundle,molecule_bank,propensity,policy='full',device='cpu',**kw):
  super().__init__(bundle,molecule_bank,device=device,**kw)
  if policy not in POLICIES:raise ValueError('Unknown policy')
  self.policy=policy;self.propensity=Exposure(self,propensity)
 def evidence(self,*args):return self.propensity.apply(super().evidence(*args),self.policy)
 def predict(self,*args,**kw):
  v=super().predict(*args,**kw)
  channel=POLICIES[self.policy][0]
  v.update(policy=np.asarray(self.policy),propensity_sha256=np.asarray(self.propensity.sha),
       exposure_contrast=self.propensity.q[channel].cpu().numpy()[v['top']])
  return v

