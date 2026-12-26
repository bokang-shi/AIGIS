"""Live, panel-independent broad retrieval and ranking for supported receptors.
Uses only the active historical bank, physical vectors and the incoming molecule.
"""
import torch,numpy as np
from pathlib import Path
from paths18 import R,D,LOCAL,read,sha,load
from field_raw18 import LiveSurface
from field_network18 import Network
from field_design18 import assemble
from field_policy18 import fusion
from metric_service18 import transform,offers,PIN
from metric_network18 import match
from offer_critic18 import Critic
from offer_network18 import Offer
from offer_infer18 import score
from offer_policy18 import decision
from metric_policy18 import exchange
CARD='7a67e1449817d9d7c03083f3875882dd1c11e6ab51328150a0e5d8b91057a8c7'
DENSE='72fb177ccad65a552bb91996e8cccab99d73dd69483cf1698e3894507ec6dbad'
BANK='ec48cd4cbf1d932da19f19e0046569bcc735a2e2f6b2bede673c7e88f75475a9'
MODES=('full','specific','rescue')
def checked(path,expected):
 if sha(path)!=expected:raise ValueError('Asset digest mismatch: '+path.name)
 return path
def trusted_state(path,digest):
 return torch.load(checked(path,digest),map_location='cpu',weights_only=True)
def default_files():
 models=Path('publication/models')
 return (R if LOCAL else R/'workstation')/models,(R/'remote'if LOCAL else R)/models,D/'molecule.npy'
def sample(metric,chem,packed,graph,text,tanimoto):
 # Recreate the three chemical lists prior to target-level truncation.
 dev=metric.device
 x=torch.as_tensor(np.column_stack([graph,text]),dtype=torch.float32,device=dev)
 q=transform(x,metric.mean,metric.matrix)
 z,idx=(q@metric.library.T).topk(48)
 ids,v=offers(metric.model,metric.library,q,chem,packed,tanimoto,idx.cpu().numpy().astype('i4'),z.cpu().numpy().astype('f2'))
 return q,ids.astype('i2'),v.astype('f2')
class Ranking:
 @torch.inference_mode()
 def __init__(self,metric,chem,known,device='cpu',locations=None,threads=1):
  import lightgbm as lgb
  self.dev=device;self.threads=threads
  self.known=known
  shelf,tree,dense=map(Path,locations or default_files())
  card=load(checked(shelf/'offer_release/manifest.json',CARD))
  if card['guard']!=BANK or card['metric']!=PIN or metric.meta['model']!=PIN:raise ValueError('Unrecognised common assay bank')
  frozen=read(checked(shelf/'offer_release/reference.npz',card['card']))
  if not np.array_equal(frozen['axis'],np.flatnonzero(known)):raise ValueError('Mismatched receptor axis')
  self.info=dict(manifest=CARD,metric=PIN,scripts={k:sha(Path(__file__).with_name(k+'.py'))for k in (
   'offer_service18','offer_policy18','offer_network18','offer_critic18','offer_infer18','field_design18',
   'field_raw18','field_network18','field_policy18')})
  bank=np.load(checked(dense,DENSE),mmap_mode='r',allow_pickle=False)
  if bank.shape[1:]!=(384,)or len(chem.fp)!=len(frozen['index']):raise ValueError('Mismatched molecular transform')
  self.surface=LiveSurface(chem.fp,bank[frozen['index']],metric.model,device)
  def get(rel):return trusted_state(shelf/rel,card['models'][rel])
  self.forest={}
  for key,h in card['tree'].items():
   self.forest[Path(key).stem]=lgb.Booster(model_file=str(checked(tree/Path(key).relative_to('models'),h)))
  self.field=[];self.heads={}
  for name in ('integrated','rare'):
   z=get('field/'+name+'_55001/model_5.pt')
   if len(z['trace'])!=5 or z['spec']['gate']!=BANK:raise ValueError('Unexpected field model')
   m=Network(**z['spec']['config']['network']);m.load_state_dict(z['network'])
   self.field.append(m.eval().to(device))
  for name in MODES:
   z=get('offer_fit/'+name+'_33517/epoch2.pt')
   if z['epoch']!=2 or z['spec']['guard']!=BANK:raise ValueError('Unexpected critic model')
   m=Critic(name,d=z['spec']['width'],p=z['spec']['drop'])
   m.load_state_dict(z['net']);self.heads[name]=m.eval().to(device)
  models=[]
  axis=torch.as_tensor(frozen['axis'],device=device).long()
  counts=torch.as_tensor(frozen['counts'],device=device)
  inv=torch.full((20429,),-1,dtype=torch.long,device=device);inv[axis]=torch.arange(len(axis),device=device)
  for style in ('coupled','aligned','tail'):
   for e in (6,15):
    z=get('offer/'+style+'_91153_8/e'+str(e)+'.pt')
    if z['meta']['training']!=BANK or z['meta']['fold']!=8 or z['epoch']!=e:raise ValueError('Wrong nomination model')
    if not torch.equal(z['counts'],counts.cpu()):raise ValueError('Mismatched ligand counts')
    m=Offer(**z['meta']['setup']);m.load_state_dict(z['state'])
    t=torch.as_tensor(frozen['weights'][len(models)],device=device)
    models.append((m.eval().to(device),t))
  self.live=models,counts,axis,inv
 @torch.inference_mode()
 def rank(self,fp,latent,normal,ids,v,strict,registered):
  device=self.dev;n=len(ids)
  if not 1<=n<=256 or strict.shape!=(n,10)or registered.shape!=strict.shape:raise ValueError('Broad ranking dimension')
  if not self.known[strict].all()or not self.known[registered].all()or strict.min()<0 or registered.min()<0:raise ValueError('Invalid supported body')
  t=lambda x:torch.as_tensor(x,device=device)
  native=t(ids).int()
  base=match(native)[0]
  chosen,physical,all_fields=self.surface.search(fp,latent,base)
  main=torch.arange(64,device=device)[None]<(base>=0).sum(1)[:,None]
  present,ix=(native[:,None]==chosen[:,:,None,None]).to(torch.uint8).max(3)
  adr=torch.where(present.bool(),ix,ix.new_full((),20)).to(torch.uint8)
  u=t(v).half();g=physical.cpu().numpy();id64=chosen.cpu().numpy()
  fv,verify=assemble(dict(ids=ids,features=v),dict(ids=id64,features=g))
  assert np.array_equal(verify,main.cpu().numpy())
  f={k:m.predict(fv.reshape(n*64,-1),raw_score=True,num_threads=self.threads).reshape(n,64).astype('f2').astype('f')for k,m in self.forest.items()}
  channel=[model(physical,u,adr,main)for model in self.field]
  heads=sum(h.half().float()for h,r in channel)*.5
  gates=sum(r for h,r in channel)*.5
  orders=fusion(id64,verify,heads.cpu().numpy(),gates.cpu().numpy(),strict,f,registered)
  bridge=orders['handoff'];control=dict(strict_restricted=strict,registered=registered,bridge=bridge)
  # 64 old, then 48 nonoverlapping additions from the six voters.
  pool,cross=score(normal,t(fp),chosen,self.live)
  assert torch.equal(pool[:,:64],chosen)
  fg=torch.cat([physical,self.surface.supplement(all_fields,pool[:,64:])],1)
  logits={};ids112=pool.cpu().numpy()
  for name,model in self.heads.items():
   z,gates=model(fg,cross,u,adr,main)
   logits[name]=(z.half().float().cpu().numpy(),gates.cpu().numpy())
  cuts={}
  for key,selection in [('specific',('specific',)),('committee',MODES)]:
   h,r=(sum(logits[m][i]for m in selection)/len(selection)for i in (0,1))
   cuts[key],cuts[key+'_confidence']=decision(ids112,h,r,control)
  return dict(cuts,physical=fg.cpu().numpy(),ids=ids112,bridge=bridge,teacher=cross.cpu().numpy(),
              field=orders,registered=registered,field_native=verify,response=logits)

