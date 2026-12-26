"""Learn transferable receptor kernels from nested ligand evidence.

The treatment of observation and potency is deliberately asymmetric. The
retrieval objective compares a documented recipient with other candidates
in a masked cold fold. A separate response head sees measured signs only.
"""
from linkspace18 import *
from pathvotes18 import FEATURES,external,get_votes,donor_tables,aggregate,targets
from torch import nn
from torch.nn import functional as fn
from contextlib import nullcontext

def recipe(view='complete',seed=91507,**kw):
 cfg=dict(view=view,seed=seed,width=48,heads=12,drop=.14,base_step=.20,epochs=32,lr=.002,
          decay=.012,batch=1280,balance=.29,dual=.26,condition=.62,signs=True,
          episode='both',prior=.29,sparsity=.05)
 assert not set(kw)-set(cfg);cfg.update(kw)
 return cfg
def set_seed(n):
 torch.manual_seed(n);np.random.seed(n)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(n)
class Layer(nn.Module):
 def __init__(self,f,h,out,drop=.1):
  super().__init__()
  self.module=nn.Sequential(nn.Linear(f,h),nn.LayerNorm(h),nn.SiLU(),nn.Dropout(drop),
        nn.Linear(h,h),nn.SiLU(),nn.Linear(h,out))
 def forward(self,x):return self.module(x)
class ReceptorPaths(nn.Module):
 """One family of protein kernels per molecular attention head.

 The molecular representation is a measure on historical receptors, not a
 fixed vector of their labels. All maps share parameters across proteins.
 """
 def __init__(self,cfg,n,pairs=None,feature_names=None):
  super().__init__()
  self.cfg=cfg;h=cfg['heads'];w=cfg['width'];drop=cfg['drop']
  self.encoder=Layer(n,w,h,drop*.4)
  self.attn=Layer(len(FEATURES),w,h*2,drop)
  self.readout=nn.Sequential(nn.Linear(h,w),nn.SiLU(),nn.Dropout(drop),nn.Linear(w,3))
  self.residual=nn.Linear(h,3,bias=False)
  self.sharp=nn.Parameter(torch.linspace(-.4,1.3,h))
  self.temperature=nn.Parameter(torch.zeros(h))
  self.heads=h
  self.register_buffer('mu',torch.zeros(n))
  self.register_buffer('scale',torch.ones(n))
  self.register_buffer('visible',torch.ones(len(FEATURES)))
  if not cfg['signs']:
   # Keep ligand context, measurement coverage and analogue statistics.
   # No dose or signed supervision in the reference condition.
   self.visible[[4,5,6,7,9,10,16]]=0
  if pairs is not None:
   ok=~torch.eye(len(pairs),dtype=torch.bool,device=pairs.device)
   # Estimate moments of all off-diagonal training edges without outcomes.
   x=pairs[ok].float()
   self.mu.copy_(x.mean(0));self.scale.copy_(x.std(0).clip(.08,2.))
 def kernel(self,edge):
  # All features are biological similarities or explicit joint-coverage masks.
  a=((edge.float()-self.mu)/self.scale).clip(-4,9)
  s=self.encoder(a).float()
  # Donor-conditional scale makes candidate blocks exactly composable.
  # This subtracts mean similarity to fitted receptors for each recipient.
  z0=(a[:,:,1:4].mean(-1,keepdim=True)*.25)
  s=s+self.cfg['base_step']*z0
  centered=s-s.mean(0,keepdim=True)*self.cfg['prior']
  bound=3.+2.*self.temperature.tanh()
  z=bound*torch.tanh(centered/bound)
  return ((torch.exp(z)-1.)*.32).permute(2,0,1).contiguous()
 def donor(self,feat,ix,n):
  x=feat.float()*self.visible
  valid=x[:,:,0]>0
  raw=self.attn(x).float()
  weight,signal=raw.chunk(2,2)
  if self.training and self.cfg['sparsity']:
   keep=torch.rand_like(weight[:,:,0])>self.cfg['sparsity'];keep[:,0]=True;valid=valid&keep
  prior=x[:,:,:3].mean(2).clamp_min(1e-5).log()
  logits=weight+prior[:,:,None]*fn.softplus(self.sharp)
  coeff=logits.masked_fill(~valid[:,:,None],-1.e4).softmax(1)
  # A learned signed gate can suppress, preserve or reverse a path.
  z=coeff*(1.+1.75*signal.tanh())
  o=torch.zeros((len(x),n,self.heads),device=x.device)
  # Zero-valued padding always maps to column 0 with zero coefficient.
  o.scatter_add_(1,ix.long()[:,:,None].expand_as(z),z)
  return o.transpose(0,2).transpose(1,2).contiguous()
 def project(self,mass,kernel):
  u=torch.bmm(mass,kernel).permute(1,2,0)
  q=self.residual(u)+self.readout(u)
  return q.float().permute(2,0,1)
 def forward(self,edge,idx,features):
  u=self.donor(features,idx,len(edge));k=self.kernel(edge)
  return self.project(u,k)

def autocast(device):
 if str(device).startswith('cuda'):
  return torch.autocast('cuda',dtype=torch.bfloat16 if torch.cuda.is_bf16_supported()else torch.float16)
 return nullcontext()
def objectives(pred,labels,weight,cfg):
 # labels: -2 unobserved, -1 contradictory, 0 measured weak, 1 measured active
 recorded,positive,measured=(labels!=-2),(labels==1),(labels>=0)
 exposure,active,response=pred
 def loss(value,mask,dual):
  mass=mask.float()*weight[None,:]
  g=mass/mass.sum(1,keepdim=True).clamp_min(.2)
  # Every query contributes at most one unit. A documented inactive
  # never contributes to a positive label.
  a=-(value.log_softmax(1)*g).sum()/mask.any(1).sum().clamp_min(1)
  if not dual:return a
  b=-(value.log_softmax(0)*mass).sum()/mass.sum().clamp_min(1)
  return (1-dual)*a+dual*b
 e=loss(exposure,recorded,cfg['dual'])
 if not cfg['signs']:
  return e,torch.stack([e,e.new_zeros(()),e.new_zeros(())])
 z=loss(active,positive,cfg['dual'])
 margin=labels.clamp(min=0).float()
 w=measured.float()*torch.where(positive,1.,1.7)
 c=(fn.binary_cross_entropy_with_logits(response,margin,reduction='none')*w).sum()/w.sum().clamp_min(1)
 return .54*e+z+cfg['condition']*c,torch.stack([e,z,c])

def tensors(a,ep,z,edge,device):
 T=lambda x,dtype:torch.as_tensor(x,dtype=dtype,device=device)
 rows=len(ep['query']);cols=len(ep['rec'])
 bank=np.full((rows,cols),-2,'i1')
 bank[z['q'],z['t']]=z['y']
 assert np.all((bank!=-2).any(1))and z['index'].max()<len(ep['donors'])
 # Reserve complete pseudo-query publications for monitoring fit stability.
 # These are internal diagnostics, not a fresh generalization cohort.
 keep=np.mod((ep['qsrc'].astype('i8')+13)*1850021+725689,31)!=0
 seen=(bank[keep]!=-2).sum(0)
 return dict(votes=T(z['features'],torch.float16),index=T(z['index'],torch.int16),y=T(bank,torch.int8),
   sizes=T(seen,torch.float),edge=edge[T(ep['donors'],torch.long)[:,None],T(ep['rec'],torch.long)[None,:]].contiguous(),
   donors=ep['donors'],doc=ep['qsrc'],train=np.flatnonzero(keep),monitor=np.flatnonzero(~keep),family=ep['kind']=='family')
def all_episodes(fit,p,a,edge,cfg,device):
 states=[];meta=[]
 for kind in ('sequence','family'):
  if cfg['episode']not in('both',kind):continue
  for ep in episodes(p,kind,a):
   z=get_votes(p,fit,a,ep)
   b=tensors(a,ep,z,edge,device);states.append(b)
   meta.append(dict(kind=kind,fold=ep['fold'],train_queries=len(b['train']),diagnostic_queries=len(b['monitor']),recipients=len(ep['rec']),
                    allowed_donors=len(ep['donors']),observations=len(z['y']),hash=sha(cache_path(fit,kind,ep['fold']))))
 return states,meta
def schedule(states,epoch,cfg):
 rng=np.random.default_rng(epoch+cfg['seed']*31)
 jobs=[]
 for j,arm in enumerate(states):
  order=rng.permutation(arm['train'])
  # Keep both inner transfer regimes in every optimization epoch, while
  # avoiding overweighting repeated examples with multiple assay targets.
  if cfg['episode']=='both':
   start=(epoch%2)*(len(order)//2)
   # Alternate complementary halves using a fixed permutation per pair.
   order=np.random.default_rng(cfg['seed']+epoch//2+91*j).permutation(arm['train'])
   order=order[start:(len(order)//2 if not start else None)]
  batch=cfg['batch'];jobs.extend((j,order[i:i+batch])for i in range(0,len(order),batch))
 rng.shuffle(jobs)
 return jobs

def iteration(net,arm,idx,cfg,dev):
 z=torch.as_tensor(idx,device=dev,dtype=torch.long)
 with autocast(dev):
  raw=net(arm['edge'],arm['index'].index_select(0,z),arm['votes'].index_select(0,z))
 labels=arm['y'].index_select(0,z)
 weight=((arm['sizes']+4.)/100.).pow(-cfg['balance']).clip(.2,4.)
 loss,b=objectives(raw,labels,weight,cfg)
 return loss,b,raw,labels

@torch.no_grad()
def internal(net,states,cfg,dev):
 net.eval();values=[]
 for arm in states:
  ok=arm['monitor'];score=[]
  for start in range(0,len(ok),cfg['batch']):
   loss,b,s,y=iteration(net,arm,ok[start:start+cfg['batch']],cfg,dev)
   prior=s[0] if not cfg['signs'] else s[1]+s[0]*.45+.23*s[2]
   pos=(y==1);hit=pos.gather(1,prior.topk(10,dim=1).indices)
   ap=(hit*hit.cumsum(1)/torch.arange(1,11,device=dev)).sum(1)/pos.sum(1).clamp_min(1)
   score.append(torch.stack([loss,ap.sum(),pos.any(1).sum(),hit.sum(),pos.sum()]))
  v=torch.stack(score).sum(0).cpu().numpy()
  values.append([float(v[0]/len(score)),float(v[1]/max(v[2],1)),float(v[3]/max(v[4],1))])
 return np.array(values).mean(0).tolist()

def dump_pt(path,b):
 q=tmp(path);torch.save(b,q);q.replace(path)
def fit_operator(root,cfg,model,states,metadata,device,smoke=False):
 # A checkpoint is committed at each epoch with optimizer state and explicit RNG.
 epochs=cfg['epochs'];full=sum(len(schedule(states,e,cfg))for e in range(epochs))
 opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['decay'])
 lr=torch.optim.lr_scheduler.OneCycleLR(opt,cfg['lr'],total_steps=full,pct_start=.08,div_factor=8,final_div_factor=7.)
 half=(device=='cuda'and not torch.cuda.is_bf16_supported())
 scaler=torch.amp.GradScaler('cuda',enabled=half,init_scale=1024.)
 ck=root/'resume.pt';start=0;history=[];fmt=json.dumps(metadata,sort_keys=True)
 if not smoke and ck.is_file():
  o=torch.load(ck,map_location='cpu',weights_only=True)
  assert o['identity']==fmt and o['cfg']==cfg
  model.load_state_dict(o['state']);opt.load_state_dict(o['optimizer']);lr.load_state_dict(o['rate']);scaler.load_state_dict(o['scale'])
  start=o['epoch'];history=o['history'];torch.set_rng_state(o['rng'])
  if device=='cuda':torch.cuda.set_rng_state(o['gpu_rng'])
 for e in range(start,epochs):
  model.train();t=time.time();total=torch.zeros(4,device=device)
  tasks=schedule(states,e,cfg)
  for step,(k,idx)in enumerate(tasks):
   opt.zero_grad(set_to_none=True)
   loss,parts,_,_=iteration(model,states[k],idx,cfg,device)
   scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),2.5)
   prev=scaler.get_scale()if half else None
   scaler.step(opt);scaler.update()
   if not half or scaler.get_scale()>=prev:lr.step()
   total+=torch.cat([loss.detach()[None],parts.detach()])
   if smoke and step==3:
    stamp('smoke',total.cpu().numpy()/4);assert torch.isfinite(total).all();return
  assert torch.isfinite(total).all()
  out=dict(epoch=e+1,seconds=round(time.time()-t,2),**dict(zip(['loss','observation','active','sign'],(total/len(tasks)).cpu().tolist())))
  if e==0 or (e+1)%4==0 or e+1==epochs:
   out.update(dict(zip(['diagnostic_loss','diagnostic_map','diagnostic_recall'],internal(model,states,cfg,device))))
  history.append(out);stamp('epoch',out)
  if smoke:return
  rec=dict(identity=fmt,cfg=cfg,state=model.state_dict(),epoch=e+1,history=history)
  if e+1 in (8,16,24,epochs):dump_pt(root/f'epoch{e+1}.pt',rec)
  dump_pt(ck,dict(**rec,optimizer=opt.state_dict(),rate=lr.state_dict(),scale=scaler.state_dict(),rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state()if device=='cuda'else None))
  table(root/'history.tsv',history)
 assert history[-1]['epoch']==epochs
 model.eval()
 return history
