"""Dense competition with pharmacological and protein-channel interventions."""
from dense_source20 import *
import torch,math
from torch import nn
from torch.nn import functional as F

SEEDS=(28001,89083,285113)
# Pharmacology, receptor graph, historical update, sign null.
PLAN={
 'positive':(False,'none',True,False),'positive_graph':(False,'all',True,False),
 'chemical':(True,'none',True,False),'full':(True,'all',True,False),
 'permuted':(True,'permuted',True,False),'sham':(True,'isometry',True,False),
 'global':(True,'sequence',True,False),'annotation':(True,'function',True,False),
 'segments':(True,'regions',True,False),'alternative':(True,'random',True,False),
 'past':(True,'all',False,False),'scrambled':(True,'all',True,True)}
PACKS=(('full','chemical','permuted'),('positive','positive_graph','scrambled'),
       ('global','annotation','sham'),('segments','alternative','past'))
assert set(PLAN)==set(sum(PACKS,()))
EPOCHS=18
BATCH=192
STEP=0.003
def stamp():
 return dict(plan={k:list(v)for k,v in PLAN.items()},seeds=list(SEEDS),steps=EPOCHS,batch=BATCH,
             rate=STEP,source=io.sha(SHELF/'source.json'),model=io.sha(HERE/'dense_fit20.py'),
             preregistration=io.sha(HERE/'DENSE.md'))
def use(tag):
 signed,edge,recent,swap=PLAN[tag]
 src=np.tile(np.arange(15),(3,1))
 if swap:src[:,[1,2,6,7]]=[11,12,13,14]
 scale=np.tile(np.r_[5.,5.,5.,4.,3.,.43,.43,.43,.36,.36,.36,0,0,0,0],(3,1))
 if not signed:scale[:,[0,2,3,4,5,7,8,10]]=0.
 if not recent:scale[2]=0.
 return src[:,:11].copy(),scale[:,:11].copy()
def transform(raw,tag,device,mode):
 n=len(raw)
 ix,sc=use(tag)
 take=torch.as_tensor(ix.ravel()+np.repeat([0,15,30],11),device=device,dtype=torch.long)
 weight=torch.as_tensor(sc/2048.,device=device,dtype=torch.float32)
 # All reductions operate on a single molecule and permitted columns only.
 a=raw.flatten(2).index_select(2,take).view(n,N,3,11).mul(weight)
 p=a[...,1]
 w=a[...,2]
 rel=p-p.amax(1,keepdim=True)
 charge=torch.stack((rel,torch.exp(3.*rel),torch.relu(p-w),p*w*.17,
                     (p>0).float()),-1)
 return torch.cat((a,charge),-1).flatten(2).to(mode)
def graph_inputs(k,bank,device,dtype):
 if k=='none':return None,None
 mat=torch.as_tensor(bank['edge_'+k],device=device,dtype=dtype)
 peak=torch.as_tensor(bank['peak_'+k],device=device,dtype=dtype)
 return mat,peak[None,:,None]
def messages(x,mat):
 # This matrix multiplication never contracts the batch dimension.
 b,n,c=x.shape
 return (mat@x.permute(1,0,2).reshape(n,b*c)).view(n,b,c).transpose(0,1)
class Council(nn.Module):
 def __init__(self):
  super().__init__()
  self.profile=nn.Sequential(nn.Linear(48,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU())
  self.shout=nn.Linear(48,16)
  self.context=nn.Linear(48,8)
  self.readout=nn.Sequential(nn.Linear(96,64),nn.SiLU(),nn.Dropout(.095),
                            nn.Linear(64,32),nn.SiLU(),nn.Linear(32,4))
 def forward(self,x,graph):
  h=self.profile(x)
  code=self.context(h)
  support=torch.cat((code.amax(1,keepdim=True),code.mean(1,keepdim=True)),2).expand(-1,N,-1)
  vote=self.shout(h)
  mat,peak=graph
  if mat is None:
   neigh=adj=torch.zeros_like(vote)
  else:
   neigh=messages(vote,mat)
   # Let a recipient choose between direct ligand support and neighbours.
   adj=(vote-neigh)*peak
  return self.readout(torch.cat((h,neigh,adj,support),2)).float()
def objective(logit,y,signed):
 win=(y>0).float()
 direct,cover,assay,sign=logit.unbind(-1)
 a=win.sum(1).clamp_min(1.)
 loss=.69*(-(direct.log_softmax(1)*win).sum(1)/a).mean()
 def total(v,l,t):
  return (F.binary_cross_entropy_with_logits(v,l,reduction='none').sum(1)/t).mean()
 loss=loss+.31*total(cover,win,a)
 if signed:
  measured=(y!=0).float()
  response=(F.binary_cross_entropy_with_logits(sign,win,reduction='none')*measured).sum()
  loss=loss+.30*total(assay,measured,measured.sum(1).clamp_min(1.))+.86*response/measured.sum().clamp_min(1.)
 return loss
def decode(z,signed):
 a,b,c,d=z.unbind(-1)
 v=.65*a.log_softmax(1)+.35*F.logsigmoid(b)
 if not signed:return v,v
 r=F.logsigmoid(c)+F.logsigmoid(d)
 return .70*v+.30*r,v
def source(device,dtype,card,tag):
 out=torch.empty((ALL,N,48),device=device,dtype=dtype)
 with np.load(io.verified(SHELF/'roster.npz',card['roster']))as roster:
  for k,digest in enumerate(card['blocks']):
   loc=roster[f'slot{k}']
   array=np.load(io.verified(SCRATCH/f'slot{k}.npy',digest),mmap_mode='r')
   assert array.shape==(len(loc),N,3,15)and array.dtype==np.uint16
   for i in range(0,len(loc),448):
    b=slice(i,i+448)
    raw=torch.from_numpy(array[b].astype('f')).to(device)
    out[torch.as_tensor(loc[b],device=device)]=transform(raw,tag,device,dtype)
   del array
 return out
def path(tag,seed):
 name=f'{tag}_{seed}'
 return WEIGHT/(name+'.pt'),SHELF/(name+'.npz'),SHELF/(name+'.json')
def save_pt(path,model):
 return io.write(path,lambda p:torch.save(model,p))
def train(meta,x,graph,tag,seed):
 start=time.monotonic()
 signed,_,_,swap=PLAN[tag]
 w,r,h=path(tag,seed)
 config=dict(spec=stamp(),tag=tag,seed=seed)
 if h.exists():
  d=read(h);assert d['config']==config
  io.verified(w,d['model']);io.verified(r,d['values']);return io.sha(h)
 y=meta.earlier.copy()
 if swap:
  # Reconstruct the exact earlier grouped exchange; no further information.
  f=read(SHELF/'source.json')
  ctl=io.npfile(io.verified(SHELF/'meta.npz',f['metadata']),'earlier_q earlier_i swapped')
  y[ctl.earlier_q,ctl.earlier_i]=2*ctl.swapped.astype('i1')-1
  assert (y>0).sum()==(meta.earlier>0).sum() and not np.array_equal(y,meta.earlier)
 if not signed:y=np.maximum(y,0)
 targets=torch.as_tensor(y,device=x.device)
 keep=torch.as_tensor(np.flatnonzero(~meta.exclude[:FIRST]),device=x.device)
 assert len(keep)==20876
 torch.manual_seed(seed)
 net=Council().to(x.device)
 opt=torch.optim.AdamW(net.parameters(),lr=STEP,weight_decay=.04,fused=True)
 count=math.ceil(len(keep)/BATCH)
 sched=torch.optim.lr_scheduler.OneCycleLR(opt,STEP,epochs=EPOCHS,steps_per_epoch=count,pct_start=.14)
 losses=[];gen=torch.Generator().manual_seed(seed+811)
 for epoch in range(EPOCHS):
  order=keep[torch.randperm(len(keep),generator=gen).to(x.device)]
  total=torch.zeros((),device=x.device)
  net.train()
  for ii in order.split(BATCH):
   opt.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.bfloat16):
    z=net(x.index_select(0,ii),graph)
   loss=objective(z,targets.index_select(0,ii),signed)
   loss.backward()
   torch.nn.utils.clip_grad_norm_(net.parameters(),1.7)
   opt.step();sched.step();total+=loss.detach()*len(ii)
  score=total.item()/len(keep);assert math.isfinite(score)
  losses.append(score)
  if epoch in (0,5,11,EPOCHS-1):
   io.say('DENSE',tag,seed,epoch+1,round(score,5),round(time.monotonic()-start,2),
          round(torch.cuda.max_memory_allocated()/2**30,2))
 net.eval()
 state={k:v.cpu()for k,v in net.state_dict().items()}
 with torch.inference_mode():
  # Use float32 for final evaluation and measure request invariance directly.
  gr=tuple(None if u is None else u.float()for u in graph)
  check=x[FIRST:FIRST+24].float()
  gap=float((net(check,gr)[::3]-net(check[::3],gr)).abs().max())
  assert gap<.002,gap
  chunks=[];base=[]
  for xx in x[FIRST:].split(192):
   primary,ordinary=decode(net(xx.float(),gr),signed)
   chunks.append(primary)
   base.append(ordinary)
  final=torch.cat(chunks).cpu().numpy()
  ref=torch.cat(base).cpu().numpy()
 assert final.shape==ref.shape==(AFTER,N)and np.isfinite(final).all()and np.isfinite(ref).all()
 positions=np.argsort(-final,axis=1,kind='stable')[:,:48].astype('i2')
 hmodel=save_pt(w,dict(weights=state,config=config))
 # Persist the complete main score for every eligible target. The two lists
 # suffice to audit the direct-head diagnostic and equality at ten.
 hr=io.store(r,forecast=final,order=positions,direct=np.argsort(-ref,axis=1,kind='stable')[:,:10].astype('i2'))
 return io.note(h,dict(config=config,values=hr,model=hmodel,losses=losses,gap=gap,time=time.monotonic()-start,
    release=str(torch.__version__),device=torch.cuda.get_device_name(),late_outcomes=False,
    excluded=int(meta.exclude[:FIRST].sum()),training_rows=len(keep)))
def run(pack):
 assert torch.cuda.is_available()and torch.cuda.is_bf16_supported()
 torch.cuda.set_device(0)
 torch.backends.cuda.matmul.allow_tf32=False
 device=torch.device('cuda:0')
 a,c=read_meta();results={}
 prev=None;x=None
 with np.load(io.verified(SHELF/'edges.npz',c['edges']))as e:
  for tag in PACKS[pack-1]:
   config=(PLAN[tag][0],*PLAN[tag][2:])
   if prev!=config:
    del x
    x=source(device,torch.bfloat16,c,tag);prev=config
    io.say('INPUTS',tag,list(x.shape),torch.cuda.get_device_name())
   graph=graph_inputs(PLAN[tag][1],e,device,x.dtype)
   for seed in SEEDS:
    out=train(a,x,graph,tag,seed)
    io.say('READY',tag,seed,out)
    results[f'{tag}_{seed}']=out
 io.say('FINISH',io.note(SHELF/f'pack_{pack}.json',dict(spec=stamp(),cards=results,late_outcomes=False)))
if __name__=='__main__':
 torch.set_num_threads(1)
 with threadpool_limits(1):run(int(sys.argv[1]))
