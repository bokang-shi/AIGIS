"""Read-only 2024 Joint Prediction. Only caller-provided chemistry can vote."""
from pathlib import Path
from types import SimpleNamespace as NS
import copy,sys,json,hashlib
import numpy as np
import torch
import net18 as net
import decide18 as rules
import fusion18 as fuse
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'evaluation'))
import joint_broad_identity18 as identity
def need(b,desc):
 if not b:raise ValueError(desc)
def sha(f):
 with open(f,'rb')as src:return hashlib.file_digest(src,'sha256').hexdigest()
def checkvec(a):
 return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def tokens(*vals):
 return np.array([hashlib.sha256(b''.join(x.tobytes()for x in row)).digest()for row in zip(*vals)],dtype='V32')
@torch.inference_mode()
def graph(fp,first,second,token,device='cpu',batch=224):
 n=len(fp);s=np.argsort(token,kind='stable')
 second=np.asarray(second);first=np.asarray(first)
 blockmap,groups,_=identity.canonical(fp[s],first[s],second[s])
 reps=s[blockmap];own=np.zeros_like(groups);own[s]=groups
 k=min(net.DEPTH,len(reps)-1)
 match=np.full((n,net.DEPTH),-1,'i4');sim=np.zeros((n,net.DEPTH,2),'f')
 if k<=0:return match,sim
 kind=torch.float16 if device=='cuda'else torch.float32
 bank=torch.as_tensor(np.unpackbits(fp[reps],axis=2),device=device,dtype=kind)
 counts=bank.sum(2,dtype=torch.float32)
 for left in range(0,n,batch):
  j=slice(left,min(left+batch,n))
  q=torch.as_tensor(np.unpackbits(fp[j],axis=2),device=device,dtype=kind)
  size=q.sum(2,dtype=torch.float32)
  for i,w in enumerate((.36,.18,.18,.14,.14)):
   dot=(q[:,i]@bank[:,i].T).float()
   val=dot/(size[:,i,None]+counts[None,:,i]-dot).clamp_min(1.)
   if not i:radius=val;blend=w*val
   else:blend.add_(val,alpha=w)
  score=.42*radius+.58*blend
  score[torch.arange(len(q),device=device),torch.as_tensor(own[j],device=device,dtype=torch.long)]=-1.
  picked=torch.argsort(score,dim=1,descending=True,stable=True)[:,:k]
  match[j,:k]=reps[picked.cpu().numpy()]
  sim[j,:k]=torch.stack([radius.gather(1,picked),blend.gather(1,picked)],2).cpu().numpy()
 need((own[match[:,:k]]!=own[:,None]).all(),'Self alias entered graph')
 return match,sim
def capture(parent):
 class Tracked(parent):
  def surface(self,packed,t,bank):
   x=super().surface(packed,t,bank)
   if bank=='earlier':self.cache={}
   self.cache[bank]=x
   return x
 return Tracked
def specification():
 return {Path(m.__file__).name:sha(Path(m.__file__))for m in (identity,net,rules,fuse)}
class Consensus:
 def __init__(self,folder,expect,adapter,signed,device='cpu'):
  need(__debug__ and device in ('cpu','cuda'),'Invalid inference environment')
  self.device=device;root=Path(folder).resolve()
  p=root/'consensus_stable.json';need(sha(p)==expect,'Unknown graph manifest')
  meta=json.loads(p.read_text('utf8'))
  need(meta['support']==checkvec(adapter.known)and meta['refresh']==adapter.release and meta['signed']==signed,'Upstream release')
  need(specification()==meta['modules']and meta['code']==sha(Path(__file__)),'Unrecognized graph implementation')
  self.info=meta
  for name,digest in meta['sources'].items():
   f=(root/name).resolve()
   need(f.is_relative_to(root)and sha(f)==digest,'Changed graph asset')
  self.adapter=copy.copy(adapter)
  for k,h in meta['addresses'].items():need(checkvec(adapter.db[k])==h,'Recent evidence misaligned')
  with np.load(root/'recent_signs.npz',allow_pickle=False)as bank:
   lab=bank['sign']
   need(lab.shape==adapter.db['reference'].shape and np.isin(lab,[-1,0,1]).all(),'Invalid historical outcomes')
   self.adapter.db={**adapter.db,'labels':lab}
  self.models=[]
  for name in meta['weights']:
   need(name in meta['sources'],'Missing model')
   m=net.Joint(meta['features'],'gated')
   m.load_state_dict(torch.load(root/name,weights_only=True,map_location='cpu'))
   self.models.append(m.to(device).eval())
  need(len(self.models)==3,'Expected three fitted models')
 @torch.inference_mode()
 def apply(self,service,views,packed,first,neutral):
  n=len(packed);device=self.device
  need(n>0 and views.shape==(n,5,10),'Expected five historical nomination lists')
  need(self.adapter.backend==service.backend==device,'Use one numerical backend')
  need(hasattr(service,'surface')and np.array_equal(self.adapter.known,service.known),'Unexpected response engine')
  earlier,_,ids,x,s=self.adapter.apply(views,packed)
  variants,values,veto=service.rerank(earlier,views,ids,x,s,packed)
  base=variants['recovery'];known=self.adapter.known;posterior=values['early']
  z=np.stack([s['record'],posterior['active'],posterior['response'],posterior['weak']],2).astype('f')
  past=service.cache['earlier'];recent=service.cache['recent']
  need((past[veto]==0.).all(),'Unmasked historical matches')
  # Resolve chemical identity ties using discrete prior orders only. Floating point
  # predictions can vary with BLAS block sizes and must never decide a peer identity.
  token=tokens(views.astype('<i2'),ids.astype('<i2'))
  peer,edge=graph(packed,first,neutral,token,device)
  state=net.attach(ids,peer,edge,known,device)
  valid=(~veto)&state.active.any(1).cpu().numpy()
  features=net.inputs(ids,views,known,x,past,recent)
  need(features.shape[-1]==self.info['features'],'Feature shape mismatch')
  f=torch.as_tensor(features,device=device,dtype=torch.float32)
  post=[]
  for model in self.models:
   vec=[]
   for i in torch.arange(n,device=device).split(256):
    val,mask=model(f,state,i)
    vec.append(torch.sigmoid(val).masked_fill(~mask[:,:,None],0.))
   post.append(torch.cat(vec).cpu().numpy())
  joint=np.mean(post,axis=0)
  need(np.isfinite(joint).all(),'Invalid model scores')
  all_targets=state.t.cpu().numpy().astype('i2')
  picks=rules.proposals(base,known,all_targets,valid,joint,z)['free']
  count=fuse.corroboration(ids,peer,edge,known,picks)
  options=fuse.compose(base,base,known,picks,count,valid)
  orders={'independent':base,'consensus':options['consensus'],'tail':options['tail']}
  for k,y in orders.items():
   need(y.shape==(n,10)and y.min()>=0 and y.max()<len(known)and(np.diff(np.sort(y,axis=1),axis=1)>0).all(),'Malformed order')
   need(np.array_equal(y[~valid],base[~valid]),'Disconnected query changed')
  need(np.array_equal(orders['tail'][:,:5],base[:,:5]),'Protected prefix changed')
  return NS(orders=orders,ids=ids,picks=picks,votes=count,peers=peer,edge=edge,linked=valid,
    signed=variants,veto=veto,previous=earlier,selected=all_targets)
