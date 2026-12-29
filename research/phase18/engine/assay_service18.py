"""Pre-2024, query-local receptor and ligand preference inference."""
from pathlib import Path
import torch,numpy as np
from cross_network18 import PairModel
from metric_service18 import transform
from paths18 import sha,load,read
from assay_policy18 import MODES,routes
from dual_admission18 import run as one_slot
from biological_service18 import ranked
PIN='0117fc984df3b68b39f806b075dbfa2e363c394e444d8c9524973ac7634ac411'
CHOICES=('strict_all_base','strict_all_prior','strict_all_prior_sure','main_all_base','main_all_prior','main_all_prior_sure',
   'main_sign_prior_sure','anchored_all_prior_sure','consensus_all_prior_sure','main_all_prior_shield',
   'strict_preserve','strict_leading','strict_conserve_guarded','main_preserve','main_leading','main_conserve_guarded')
class Assay:
 @torch.inference_mode()
 def __init__(self,path,weights,source,specialist,axis,device):
  self.device=device
  f=Path(path)/'manifest.json'
  if sha(f)!=PIN:raise ValueError('Unrecognised assay reference')
  spec=load(f);a=f.with_name('register.npz')
  if sha(a)!=spec['registered']or spec['reference']!=specialist.meta['model']:raise ValueError('Mismatched historical bank')
  data=read(a);ix=data['supported']
  if not(np.array_equal(ix,np.flatnonzero(source.known))and str(data['axis'])==str(axis)):raise ValueError('Inconsistent receptor assignment')
  self.bg=data['background'];self.known=source.known
  self.rows=torch.as_tensor(ix,device=device).long()
  self.address=torch.full((len(source.known),),-1,dtype=torch.long,device=device)
  t=torch.arange(len(ix),device=device);self.address[self.rows]=t
  self.models=[];values=[torch.as_tensor(data[k],device=device)for k in ('tokens','present','kinds')]
  self.meta=dict(register=PIN,versions={k:sha(Path(__file__).with_name(k+'.py'))for k in ('cross_network18','assay_service18','assay_policy18','dual_admission18')})
  if self.meta['versions']['cross_network18']!=spec['method']['cross_network18']or self.meta['versions']['assay_policy18']!=spec['rules']:
   raise ValueError('Unrecognised training or ranking implementation')
  for k in MODES:
   info=spec['weights'][k];src=Path(weights)/info['name']/info['filename']
   if sha(src)!=info['sha256']:raise ValueError('Invalid receptor checkpoint')
   record=torch.load(src,map_location='cpu',weights_only=True);cfg=record['spec']
   if cfg['source']!=spec['method']or cfg['view']!=k or record['epoch']!=info['epoch']:raise ValueError('Wrong checkpoint characteristics')
   model=PairModel(len(t),d=cfg['hidden'],view='full'if k=='shuffle'else k)
   model.load_state_dict(record['model']);model.eval().to(device)
   self.models.append((k,model,model.receptor(*values,t)))
 def prior(self,src,smiles,packed):
  fp,physical,flags=src.spatial.featurize(smiles)
  if not np.array_equal(packed,fp):raise ValueError('Inconsistent molecule')
  # Match the structural reference ablation on the full approved axis.
  scores=src.projected.score(fp,physical)
  return ranked(self.bg+.28*(scores-self.bg),self.known)
 @torch.inference_mode()
 def heads(self,metric,ids,ok,graph,language,packed):
  v=torch.as_tensor(np.column_stack([graph,language]).astype('f'),device=self.device)
  query=transform(v,metric.mean,metric.matrix)
  bits=torch.as_tensor(np.unpackbits(packed,axis=2).astype('f'),device=self.device)
  targets=torch.as_tensor(ids[ok].astype('i4'),device=self.device).long()
  j=self.address[targets];i=torch.zeros_like(j)
  if j.min()<0 or len(query)!=1:raise ValueError('Unregistered direct candidate')
  signals={};leads={}
  for name,m,p in self.models:
   x=m.ligand(query,bits)
   z=m.retrieve(x,p,torch.arange(len(self.rows),device=self.device)if name=='identity'else None)
   h=m.pair(x,p,i,j)
   v=torch.stack((h[:,0],h[:,1],h[:,2]+.25*h[:,3],z[0,j]),dim=1)
   if not torch.isfinite(v).all():raise ArithmeticError('Invalid receptor scores')
   y=np.zeros((*ids.shape,4),'f')
   y[ok]=v.half().float().cpu().numpy()
   signals[name]=y
   leads[name]=self.rows[z.topk(12,1).indices].cpu().numpy().astype('i2')
  return signals,leads
def decide(alternatives,second,known,ids,ok,outputs,context,signals,ranks):
 arr=lambda v,k:np.asarray(v[k],dtype='i4')[None,:]
 prior=arr(alternatives,'chemical_combined')
 options={'all_base':arr(alternatives,'weighted_all'),'sign_base':arr(alternatives,'weighted_sign'),
     'all_projection_toward':arr(second,'weighted_all'),'sign_projection_toward':arr(second,'weighted_sign')}
 # The shuffled control is archived for auditing. It is never selectable.
 possible=dict(routes(options,known,ids,ok,outputs,context,prior,signals,ranks))
 bodies={k:possible[k+'_restricted']for k in ('strict','main')}
 more=dict(one_slot(options['all_base'],options['all_projection_toward'],known,ids,ok,outputs,context,bodies))
 if set(possible)&set(more):raise ValueError('Alternative name collision')
 possible.update(more)
 return {k:possible[k][0]for k in CHOICES}
