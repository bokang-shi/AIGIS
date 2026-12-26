"""Nested candidate competition models. Target labels are for training losses only.

The cold and ordinary query heads are trained against sampled retrieval alternatives.
Only observed rows enter the active versus weak conditional objective. A second head
is fitted within the naturally retrieved top slate, without promoted training rows.
"""
from slate18 import *
import lightgbm as lgb
from torch import nn
import copy
from dataclasses import asdict
VARS=('full','coverage_free','sequence_domain','metadata','omit_response','early','fusion')
@dataclass(frozen=True)
class Plan:
 tag:str
 seed:int=573419
 hidden:int=96
 steps:int=32
 batch:int=224
 drop:float=.16
 lr:float=.0021
 def __post_init__(self):
  assert self.tag in VARS
def scenarios(tiny=False):
 return [Plan(tag=x,seed=(160639 if x=='fusion'else 573419),
  hidden=(32 if tiny else 144 if x=='fusion'else 96),steps=(2 if tiny else 42 if x=='fusion'else 32),
  batch=(8 if tiny else 192 if x=='fusion'else 224),drop=.21 if x=='fusion'else .16)for x in VARS]
def include(tag,k):
 if tag in ('full','fusion'):return True
 if tag=='metadata':return not k.startswith('p_')
 if tag=='coverage_free':return not k.startswith(('a_','b_'))
 if tag=='omit_response':
  return not any(t in k for t in ('dose','quantitative','weak','neg','_ec','coverage','_original','assayed'))
 if tag in ('sequence_domain','early'):
  if k.startswith(('x_','q_')):return True
  if k.startswith(('a_length','a_pfam','a_interpro','b_seq','p_seq','b_domain','p_domain')):return True
  if tag=='early':return k.startswith(('a_struct','a_before24','b_early','p_early','b_pre24','p_pre24','b_structure','p_structure'))
  return False
 raise ValueError(tag)
class Samples:
 def __init__(self,jobs,device):
  self.codes={};self.device=device;self.queries=[];self.rows=[];m=0;shape=None
  for path,proof in jobs:
   stamp0=load(proof);assert sha(path)==stamp0['sha']
   self.codes[path.name]=stamp0['sha']
   z=read(path,'names','query');self.queries.append(z['query'])
   n=len(z['query']);self.rows.append(slice(m,m+n));m+=n
   if shape is None:shape=z['names'].tolist()
   assert shape==z['names'].tolist()
  self.names=shape;self.count=m
  assert len(np.unique(np.concatenate(self.queries)))==m
  self.x=torch.empty((m,WIDTH,len(shape)),device=device,dtype=torch.float16)
  self.y=torch.empty((m,WIDTH),device=device,dtype=torch.int8)
  self.logpi=torch.empty((m,WIDTH),device=device)
  total=np.zeros(len(shape),float);sq=np.zeros(len(shape),float)
  for (path,_),s in zip(jobs,self.rows):
   bank=read(path,'features','labels','inclusion','cold')
   z=bank['features']
   assert z.shape==(s.stop-s.start,WIDTH,len(shape))
   assert not np.any((z[:,:,shape.index('x_known')]>0)&bank['cold'])
   assert np.all(bank['inclusion'][:,:HARD]==1)
   assert ((bank['inclusion']>0)&(bank['inclusion']<=1)).all()
   self.x[s]=torch.as_tensor(z,device=device);self.y[s]=torch.as_tensor(bank['labels'],device=device)
   self.logpi[s]=torch.as_tensor(np.log(bank['inclusion']),device=device)
   for part in range(0,len(z),128):
    block=z[part:part+128].astype('f')
    total+=block.sum((0,1),dtype='d');sq+=(block*block).sum((0,1),dtype='d')
  mean=total/(m*WIDTH);sd=np.sqrt((sq/(m*WIDTH)-mean**2).clip(.0016))
  assert np.isfinite(mean).all()and np.isfinite(sd).all()
  self.mu=tensor(mean.astype('f'),device);self.std=tensor(sd.astype('f'),device)
  self.known=self.x[:,:,shape.index('x_known')]>0
  assert self.known.any()and (~self.known).any()and (self.y>0).any()and (self.y<0).any()
  stamp('nested data',m,'queries',len(shape),'features','active',int((self.y>0).sum()),'weak',int((self.y<0).sum()))
class Gate(nn.Module):
 def __init__(self,h,drop):
  super().__init__()
  self.norm=nn.LayerNorm(h)
  self.pre=nn.Linear(h,2*h)
  self.drop=nn.Dropout(drop)
  self.post=nn.Linear(h,h)
 def forward(self,x):
  a,b=self.pre(self.norm(x)).chunk(2,-1)
  return x+self.post(self.drop(a*nnf.silu(b)))
class Mixer(nn.Module):
 def __init__(self,plan):
  super().__init__();h=plan.hidden
  self.g=nn.Sequential(Gate(h,plan.drop),Gate(h,plan.drop))
  self.out=nn.Sequential(nn.LayerNorm(h),nn.SiLU(),nn.Linear(h,7))
 def forward(self,x):return self.out(self.g(x))
class Evidence(nn.Module):
 def __init__(self,plan,names):
  super().__init__()
  keep=[j for j,k in enumerate(names)if include(plan.tag,k)]
  assert keep and len(set(names))==len(names)
  self.register_buffer('columns',torch.tensor(keep,dtype=torch.long))
  self.register_buffer('mu',torch.zeros(len(keep)))
  self.register_buffer('inv',torch.ones(len(keep)))
  self.all_=len(keep)==len(names);self.size=len(keep);self.plan=plan
  self.first=nn.Sequential(nn.Linear(len(keep),plan.hidden),nn.SiLU())
  self.head=Mixer(plan)
 def scale(self,mu,sd):
  self.mu.copy_(mu[self.columns]);self.inv.copy_(1./sd[self.columns])
 def forward(self,x):
  x=x if self.all_ else torch.index_select(x,-1,self.columns)
  t=((x.float()-self.mu)*self.inv).clamp(-8.,8.)
  return self.head(self.first(t)).float()
def meanloss(v,w):
 w=w.float()
 return (v*w).sum()/w.sum().clamp_min(1.)
def loss(z,y,logpi,known,plan):
 positive=y>0;weak=y<0;seen=y!=0
 # Positions identify training sample strata only and never enter a model input.
 natural=torch.arange(y.shape[1],device=y.device)[None,:]<HARD
 def soft(x,where,mix=1.):
  goal=positive&where
  corr=(x-mix*logpi).masked_fill(~where,-1.e4)
  weight=goal/goal.sum(1,keepdim=True).clamp_min(1)
  value=torch.logsumexp(corr,dim=1)-(corr*weight).sum(1)
  return meanloss(value,goal.any(1))
 def binary(x,goal,where):
  return .50*meanloss(nnf.softplus(-x),where&goal)+.50*meanloss(nnf.softplus(x),where&~goal)
 a,b,c,v,w,q,h=z.unbind(-1)
 global_rank=soft(a,torch.ones_like(seen))
 conditional=binary(b,positive,seen)
 conditional_seen=binary(c,seen,torch.ones_like(seen))
 measured_weak=binary(v,weak,torch.ones_like(seen))
 natural_rank=soft(w,natural,0.)
 supportless=soft(q,~known)
 score=binary(h,positive,natural)
 # Distinguish calibration (full sample weights) from ranking on the hard slate.
 if plan.tag=='fusion':
  obj=.80*global_rank+.55*conditional+.15*conditional_seen+.25*measured_weak+.66*natural_rank+.56*supportless+.24*score
 else:
  obj=1.*global_rank+.34*conditional+.27*conditional_seen+.19*measured_weak+.33*natural_rank+.45*supportless+.14*score
 return obj,torch.stack([global_rank,conditional,conditional_seen,measured_weak,natural_rank,supportless,score]).detach()
def path_atomic(path,payload):
 dest=tmp(path);torch.save(payload,dest);dest.replace(path)
def restore(path,device='cpu'):
 return torch.load(path,map_location=device,weights_only=True)
def load_net(path,device):
 saved=restore(path,device)
 model=Evidence(Plan(**saved['plan']),saved['names']).to(device)
 model.load_state_dict(saved['params']);model.eval()
 return model,saved['names']
def train_learner(data,dest,plan):
 device=data.device;seed=plan.seed
 torch.manual_seed(seed);np.random.seed(seed)
 path=dest/(plan.tag+'.pt');trace=dest/(plan.tag+'_trace.tsv');state=dest/(plan.tag+'_state.pt')
 tags={'training':data.codes,'plan':asdict(plan),'script':sha(HERE/'competition18.py'),'torch':str(torch.__version__)}
 if check(path,tags)and trace.exists()and load(path.with_suffix('.json'))['trace']==sha(trace):
  stamp('reused',plan.tag,'predictor');return path
 gpu=device=='cuda';dtype=torch.bfloat16 if gpu and torch.cuda.is_bf16_supported()else torch.float32
 net=Evidence(plan,data.names).to(device);net.scale(data.mu,data.std)
 ema=copy.deepcopy(net).eval().requires_grad_(False)
 opt=torch.optim.AdamW(net.parameters(),lr=plan.lr,weight_decay=.012,betas=(.90,.985))
 start=0;hist=[]
 if check(state,tags):
  s=restore(state,'cpu');start=s['epoch']
  net.load_state_dict(s['model']);ema.load_state_dict(s['ema']);opt.load_state_dict(s['optimizer'])
  hist=s['history'];torch.set_rng_state(s['cpu_state'])
  if gpu:torch.cuda.set_rng_state(s['gpu_state'])
  stamp('resumed',plan.tag,start)
 t0=time.time();params=sum(p.numel()for p in net.parameters())
 stamp('fit',plan.tag,plan.seed,len(data.names),net.size,params,'BF16',dtype==torch.bfloat16)
 for epoch in range(start,plan.steps):
  net.train();idx=torch.randperm(data.count,device=device)
  decay=.075+.925*.5*(1.+math.cos(math.pi*min(1.,epoch/max(1,plan.steps-1))))
  lr=plan.lr*min(1.,(epoch+1)/2.)*decay
  for pg in opt.param_groups:pg['lr']=lr
  total=torch.zeros(8,device=device);runs=0
  for ind in torch.split(idx,plan.batch):
   opt.zero_grad(set_to_none=True)
   with torch.autocast(device_type=device,enabled=dtype==torch.bfloat16,dtype=dtype):
    raw=net(data.x[ind])
   objective,summary0=loss(raw,data.y[ind],data.logpi[ind],data.known[ind],plan)
   objective.backward()
   torch.nn.utils.clip_grad_norm_(net.parameters(),3.5,error_if_nonfinite=True)
   opt.step()
   with torch.no_grad():
    torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),.04 if epoch>0 else .18)
    total+=torch.cat([objective.detach()[None],summary0]);runs+=1
  stats=(total/runs).cpu().numpy()
  assert np.isfinite(stats).all()
  names=('loss','retrieval','active_weak','observed','weak','natural','zero_support','active')
  hist.append(dict(epoch=epoch+1,lr=lr,**{k:float(v)for k,v in zip(names,stats)}))
  if (epoch+1)%4==0 or epoch==plan.steps-1:
   path_atomic(state,dict(epoch=epoch+1,model=net.state_dict(),ema=ema.state_dict(),optimizer=opt.state_dict(),history=hist,cpu_state=torch.get_rng_state(),gpu_state=torch.cuda.get_rng_state()if gpu else None))
   receipt(state,tags);table(trace,hist)
   stamp(plan.tag,epoch+1,'loss',round(float(stats[0]),4),round(time.time()-t0,1),'s')
 path_atomic(path,dict(plan=asdict(plan),names=data.names,params=ema.state_dict()))
 check_net,check_cols=load_net(path,device)
 with torch.no_grad():
  v=ema(data.x[:3]);u=check_net(data.x[:3]);assert torch.isfinite(v).all()and data.names==check_cols
  torch.testing.assert_close(v,u)
 receipt(path,tags,trace=sha(trace),features=net.size,parameters=params,seconds=round(time.time()-t0,2))
 return path
def tree_train(data,dest,tiny):
 """A separate gating signal fitted on natural nominees. No label-injected candidates."""
 tags={'training':data.codes,'script':sha(HERE/'competition18.py'),'version':lgb.__version__,'tiny':tiny}
 folder=dest/'trees'
 out={}
 for tag in ('recover','choice'):
  path=folder/(tag+'.lgb');out[tag]=path
  if check(path,tags):
   stamp('reused',tag,'tree');continue
  labels=data.y.cpu().numpy();rng=np.random.default_rng(553769)
  if tag=='recover':
   # Every naturally nominated positive and weak plus a random background sample per query.
   z=labels[:,:HARD];pick=np.zeros_like(z,bool)
   pick[np.arange(len(z))[:,None],np.argpartition(rng.random(z.shape),36,axis=1)[:,:36]]=1
   sample=pick|(z!=0);q,j=np.nonzero(sample)
   weight=np.where(z[q,j]==0,HARD/36,1.)
  else:
   q,j=np.nonzero(labels);weight=np.ones(len(q))
  x=np.empty((len(q),len(data.names)),dtype='f')
  for i in range(0,len(q),40000):
   a=slice(i,i+40000)
   x[a]=data.x[tensor(q[a],data.device),tensor(j[a],data.device)].float().cpu().numpy()
  goal=(labels[q,j]>0).astype('f');assert goal.min()==0 and goal.max()==1
  args=dict(objective='binary',learning_rate=.055 if tag=='recover'else .045,num_leaves=48 if tag=='recover'else 27,min_data_in_leaf=65 if not tiny else 2,lambda_l2=5.,feature_fraction=.79,bagging_fraction=.86,bagging_freq=1,verbosity=-1,num_threads=TH,seed=486004,force_col_wise=True,max_bin=96)
  sample=lgb.Dataset(x,label=goal,weight=weight,feature_name=data.names)
  stamp('lightgbm',tag,x.shape,int(goal.sum()))
  model=lgb.train(args,sample,num_boost_round=7 if tiny else (194 if tag=='recover'else 126))
  # LightGBM stores byte offsets. Platform-newline conversion would corrupt them.
  temp=tmp(path);temp.write_bytes(model.model_to_string().encode('utf8'));temp.replace(path)
  reload=lgb.Booster(model_file=str(path))
  ref=x[:128];np.testing.assert_allclose(reload.predict(ref,raw_score=True,num_threads=TH),model.predict(ref,raw_score=True,num_threads=TH),atol=1e-8)
  receipt(path,tags,features=len(data.names),rows=len(x),positive=int(goal.sum()),params=args)
  del model,x,sample,reload;gc.collect()
 return out
def build_models(name,jobs,device,tiny=False):
 data=Samples(jobs,device)
 dest=WEIGHTS/name/('smoke'if tiny else 'committee')
 models={plan.tag:train_learner(data,dest,plan)for plan in scenarios(tiny)}
 trees=tree_train(data,dest,tiny)
 return models,trees

