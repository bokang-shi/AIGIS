"""CPU query-only first-study source for an eligible BroadPredictor.

Load only a sealed 2023-05 graph export and 15 frozen historical heads.
The API has no benchmark dependencies. The blank native list is intentional.
"""
import copy,hashlib,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from horizon_net18 import Horizon
import horizon_mix18 as mix
from first_ballot18 import CHANNEL
AXIS='aa8a70f71fe1c5a18bdcff89775e0eff44031f172fc5b9d4b977781e1281a8ec'
PIN='a21d4d980e4211f53e61e49e92bc7edbece6869c1562088469bd5a742119f37b'
FEATURES=(0,1,2,5,6,7,8,9,10,11,12,15,16,17,18,22,23,24,27,28,31,32,34,37,38)
def check(test,reason):
 if not test:raise ValueError(reason)
def sha(f):
 with Path(f).open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def edges(ligand,target,sign):
 pos=ligand.astype('i8')*20429+target
 j=np.argsort(pos)
 check((np.diff(pos[j])>0).all(),'Ambiguous historical evidence')
 return [digest(pos[j]),digest(sign.astype('f')[j])]
def source(root):
 ref=Path(root)/'joint_horizon_sources.json';check(sha(ref)==PIN,'Unrecognised historical input')
 book=json.loads(ref.read_text('utf8'));check(book['axis']==AXIS,'Axis')
 return book
def nomination(x,k):
 # Same deterministic reviewed-axis tie break as the historical scorer.
 return x.argsort(dim=1,descending=True,stable=True)[:,:k]
def scale(x,ids,v,model):
 x=torch.as_tensor(x,dtype=torch.float32).clone()
 v=torch.as_tensor(v,dtype=torch.float32)
 check(x.shape==(len(ids),64,25)and tuple(v.shape)==(len(ids),384),'Wrong molecular tensors')
 check(torch.isfinite(v).all()and torch.isfinite(x).all(),'Nonfinite first-study input')
 ix=model.keyloc[torch.as_tensor(ids,dtype=torch.long)]
 check((ix>=0).all(),'Invalid historical nominee')
 x[:,:,:3]/=8.;x[:,:,15]/=5.;x[:,:,20]/=.15;x[:,:,21]/=6.;x[:,:,23]/=3.
 return x,ix,((v-model.molmean)/model.molsd).clip(-5.,5.)
class IndependentOffers:
 def __init__(self,path,*,expected):
  path=Path(path)
  check(sha(path)==expected,'Unexpected model file')
  data=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
  check(data['axis']==AXIS and data['source']==PIN,'Unrecognised chronology')
  self.g=SimpleNamespace(**data['graph'])
  g=self.g
  check(g.edges.shape==(8,1593,18836)and g.mean.shape==(8,18836),'Risk graph')
  check(g.target.numel()==18836 and g.donor.numel()==1593 and g.keyloc.shape==(20429,),'Protein roles')
  self.known=g.keyloc.numpy()>=0
  check(np.array_equal(g.target.numpy(),np.flatnonzero(~self.known)),'Unfamiliar axis')
  self.models={};self.evidence=data['evidence'];self.fingerprint=data['prints'];self.expected=expected
  self.contract=data['modules']
  import inspect
  for obj in (mix,Horizon):
   p=Path(inspect.getfile(obj))
   check(sha(p)==self.contract[p.name],'Unexpected inference code '+p.name)
  check(sha(__file__)==self.contract[Path(__file__).name],'Unexpected first-study engine')
  for mode,e in mix.SPEC.items():
   for seed in mix.SEEDS:
    key=mode+'_'+str(seed);z=data['models'][key]
    check(z['epoch']==e and z['mode']==mode and z['seed']==seed,'Unexpected model')
    net=Horizon(mode,width=48,drop=.29)
    net.load_state_dict(z['state']);net.eval()
    self.models[mode,seed]=(net,z['profile'])
  check(len(self.models)==15,'Need original ensemble')
 def reference(self,surface):
  check(str(surface.dev)=='cpu'and surface.n==238471,'Unexpected chemical bank')
  check(digest(surface.fp)==self.fingerprint,'Mismatched fingerprint bank')
  u=surface.order.cpu().numpy();i=surface.keys.cpu().numpy()
  check(np.array_equal(u,np.flatnonzero(self.known)),'Mismatched supported axis')
  actual=edges(i,u[surface.t.cpu().numpy()],surface.vote.cpu().numpy())
  check(actual==self.evidence,'Mismatched approved interactions')
  # The first-study surface uses fractional historical labels only.
  copy0=copy.copy(surface)
  copy0.numeric=copy0.exact=copy0.ep=torch.zeros_like(surface.vote)
  return copy0
 @torch.inference_mode()
 def chemistry(self,reference,fp,vectors):
  empty=torch.full((len(fp),1),-1,dtype=torch.long)
  order,x,_=reference.search(fp,vectors,empty)
  return order.cpu().numpy(),x.cpu().numpy()[:,:,FEATURES]
 @torch.inference_mode()
 def votes(self,ids,x,vectors,*,batch=16):
  check(1<=batch<=256 and len(ids)>0,'Batch size')
  check(ids.shape==(len(ids),64)and ids.dtype.kind in 'iu'and ids.min()>=0 and ids.max()<20429,'Donor IDs')
  check((np.diff(np.sort(ids,axis=1),axis=1)>0).all(),'Duplicate donor')
  result=[];g=self.g
  for start in range(0,len(ids),batch):
   sl=slice(start,start+batch)
   tensors=scale(x[sl],ids[sl],vectors[sl],g)
   def run(mode,seed):
    model,state=self.models[mode,seed]
    return model(g,*tensors,state=state)
   scores={k:y for k,y in mix.recipes(mix.build_views(run),g.closed)if k in CHANNEL}
   check(len(scores)==6 and all(torch.isfinite(x).all()for x in scores.values()),'Invalid horizon')
   a=np.stack([g.target[nomination(scores[k],184)].short().cpu().numpy()for k in CHANNEL],axis=1)
   result.append(a)
  return np.concatenate(result)

