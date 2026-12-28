"""Frozen chemistry plus a bounded, locally competitive receptor message."""
from dense_fit20 import *
import dense_fit20 as core

SHELF=core.SHELF.parent/'anchored_a'
WEIGHT=core.WEIGHT.parent/'anchored_a'
SEEDS=(27103,77141,90473)
PLAN=dict(core.PLAN)
PLAN['sham']=(True,'region_exchange',True,False)
EPOCHS=15
BASE_EPOCHS=8
BATCH=224
BASES={'positive':'positive','chemical':'chemical','past':'past','scrambled':'scrambled'}
def key(arm):
 return arm if arm in ('past','scrambled') else 'chemical' if PLAN[arm][0] else 'positive'
def stamp():
 return dict(seeds=list(SEEDS),plan={k:list(v)for k,v in PLAN.items()},episodes=EPOCHS,
    pretrain=BASE_EPOCHS,batch=BATCH,reader=core.stamp(),tag='anchored_a',
    model=io.sha(Path(__file__)),protocol=io.sha(HERE/'ANCHORED.md'))
def path(tag,seed):
 name=f'{tag}_{seed}'
 return WEIGHT/(name+'.pt'),SHELF/(name+'.npz'),SHELF/(name+'.json')
def read_graph(tag,e,dev,dtype):
 name=PLAN[tag][1]
 if name=='none':return None
 # Cut all channels at the same precomputed stable identity.
 if name=='region_exchange':
  ix=e['permutation'];g=e['edge_regions'][ix][:,ix];peak=e['peak_regions'][ix]
 else:g=e['edge_'+name];peak=e['peak_'+name]
 assert g.shape==(N,N)and np.max(g.diagonal())==0
 power=(g**2).sum(1)
 return (torch.as_tensor(g,device=dev,dtype=dtype),
   torch.as_tensor(np.stack((peak,power,g.sum(1)),1),device=dev,dtype=dtype))
class Encoder(nn.Module):
 def __init__(self):
  super().__init__()
  self.embed=nn.Sequential(nn.Linear(48,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU())
  self.maps=nn.Sequential(nn.Linear(40,32),nn.SiLU(),nn.Dropout(.085),nn.Linear(32,3))
  self.best=nn.Linear(32,8)
 def forward(self,x,signed):
  h=self.embed(x)
  context=self.best(h).amax(1,keepdim=True).expand(-1,x.shape[1],-1)
  z=self.maps(torch.cat((h,context),2)).float()
  # Prior favouring an exact ligand analogue. Every prior term is chemical.
  a=x.float().reshape(len(x),N,3,16)
  act=3.8*a[:,:,:,1]+.29*a[:,:,:,6]-.43*a[:,:,:,9]
  opp=3.8*a[:,:,:,0]+.29*a[:,:,:,5]-.43*a[:,:,:,8] if signed else act
  def combine(v):
   earlier=.38*v[:,:,0]+.62*v[:,:,1]
   return torch.maximum(earlier,v[:,:,2])+.11*torch.minimum(earlier,v[:,:,2])
  active=combine(act);observed=combine(opp)
  init=.63*active+.37*observed
  delay=(active-observed).clamp(-3.,0.)+.95
  return h,z+torch.stack((init,observed,delay),2)
class Adjustment(nn.Module):
 def __init__(self):
  super().__init__()
  self.send=nn.Sequential(nn.Linear(35,24),nn.SiLU(),nn.Linear(24,12))
  self.map=nn.Sequential(nn.Linear(35+12*3+3,32),nn.SiLU(),nn.Dropout(.12),nn.Linear(32,3))
 def forward(self,h,z,graph):
  n,m=h.shape[:2]
  rival=(z[:,:,:2]-z[:,:,:2].amax(1,keepdim=True)).clamp(-18.,0.)*.20
  data=torch.cat([h,torch.cat((rival,z[:,:,2:].tanh()),-1).to(h.dtype)],-1)
  indication=self.send(data)
  if graph is None:
   vote=res=local=torch.zeros_like(indication)
   history=data.new_zeros((n,m,3))
  else:
   mat,stats=graph
   vote=messages(indication,mat)
   res=(indication-vote)*stats[None,:,0:1]
   # Smooth maximum accentuates a rare high-confidence neighbouring profile.
   local=torch.log1p(messages(torch.exp(indication.float().clamp(-5,5)).to(h.dtype),mat).float()).to(h.dtype)
   history=stats[None].expand(n,-1,-1)
  delta=self.map(torch.cat((data,vote,res,local,history),2)).float()
  return z+2.8*torch.tanh(delta*.45)
def loss(z,y,signed):
 p=(y>0).float();count=p.sum(1).clamp_min(1.)
 score,exposure,sign=z.unbind(-1)
 a=(-(score.log_softmax(1)*p).sum(1)/count).mean()
 if signed:
  valid=(y!=0).float()
  report=(-(exposure.log_softmax(1)*valid).sum(1)/valid.sum(1).clamp_min(1.)).mean()
  binary=F.binary_cross_entropy_with_logits(sign,p,reduction='none')*valid
  a=a+.26*report+.83*binary.sum()/valid.sum().clamp_min(1.)
 return a
def decode2(z,signed):
 rank,report,sign=z.unbind(-1)
 raw=rank.log_softmax(1)
 if not signed:return raw,raw
 return .77*raw+.23*(report.log_softmax(1)+F.logsigmoid(sign)),raw
def fit(net,x,y,include,seed,epochs,signed,base=None,graph=None):
 gen=torch.Generator().manual_seed(seed+124+(100 if base is None else 0));torch.manual_seed(seed+517)
 rate=.004 if base is None else .0036
 opt=torch.optim.AdamW(net.parameters(),lr=rate,weight_decay=.075,fused=True)
 sched=torch.optim.lr_scheduler.OneCycleLR(opt,rate,epochs=epochs,steps_per_epoch=math.ceil(len(include)/BATCH),pct_start=.22)
 losses=[]
 for epoch in range(epochs):
  rows=include[torch.randperm(len(include),generator=gen).to(x.device)]
  net.train();total=torch.zeros((),device=x.device)
  for selected in rows.split(BATCH):
   opt.zero_grad(set_to_none=True);a=x.index_select(0,selected)
   with torch.autocast('cuda',dtype=torch.bfloat16):
    if base is None:_,value=net(a,signed)
    else:
     with torch.no_grad():h,u=base(a,signed)
     value=net(h,u,graph)
   cost=loss(value,y.index_select(0,selected),signed)
   cost.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.6)
   opt.step();sched.step();total+=cost.detach()*len(selected)
  v=total.item()/len(include);assert math.isfinite(v)
  losses.append(v)
 return net.eval(),losses
def apply(x,base,signed,graph=None,special=None):
 if graph is not None:graph=tuple(t.float()for t in graph)
 def fn(inp):
  h,z=base(inp.float(),signed)
  if special is not None:z=special(h,z,graph)
  return torch.stack(decode2(z,signed),2)
 with torch.inference_mode():
  probe=x[FIRST:FIRST+28]
  error=float((fn(probe)[::3]-fn(probe[::3])).abs().max())
  assert error<.002,error
  v=torch.cat([fn(a)for a in x[FIRST:].split(192)]).cpu().numpy()
 assert np.isfinite(v).all()
 return v,error
def deliver(p,v):
 return io.store(p,forecast=v[:,:,0],order=np.argsort(-v[:,:,0],axis=1,kind='stable')[:,:48].astype('i2'),
                           direct=np.argsort(-v[:,:,1],axis=1,kind='stable')[:,:10].astype('i2'))
def work(index):
 assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()and index in (1,2,3)
 device=torch.device('cuda');dtype=torch.bfloat16
 torch.backends.cuda.matmul.allow_tf32=False
 for p in (SHELF,WEIGHT):p.mkdir(exist_ok=True,parents=True)
 meta,origin=read_meta();seed=SEEDS[index-1]
 rows=torch.as_tensor(np.flatnonzero(~meta.exclude[:FIRST]),device=device)
 assert len(rows)==20876
 archive={}
 with np.load(io.verified(core.SHELF/'edges.npz',origin['edges']))as e:
  for family in BASES:
   selected=[s for s in PLAN if key(s)==family]
   if all(path(tag,seed)[2].exists()for tag in selected):
    for tag in selected:
     w,r,h=path(tag,seed);m=read(h);assert m['config']==dict(spec=stamp(),tag=tag,seed=seed)
     io.verified(w,m['model']);io.verified(r,m['values']);archive[f'{tag}_{seed}']=io.sha(h)
    continue
   signed=PLAN[family][0]
   labels=meta.earlier.copy()
   if not signed:labels=np.maximum(labels,0)
   if family=='scrambled':
    change=io.npfile(io.verified(core.SHELF/'meta.npz',origin['metadata']),'earlier_q earlier_i swapped')
    labels[change.earlier_q,change.earlier_i]=2*change.swapped.astype('i1')-1
    assert (labels>0).sum()==21487 and not np.array_equal(labels,meta.earlier)
   y=torch.as_tensor(labels,device=device)
   x=core.source(device,dtype,origin,family)
   folder=WEIGHT/f'base_{family}_{seed}.pt'
   tag0=SHELF/f'base_{family}_{seed}.json'
   torch.manual_seed(seed);teacher=Encoder().to(device)
   if tag0.exists():
    header=read(tag0);assert header['spec']==stamp()
    state=torch.load(io.verified(folder,header['model']),weights_only=True,map_location=device)
    teacher.load_state_dict(state);teacher.eval();past=header['losses']
   else:
    teacher,past=fit(teacher,x,y,rows,seed,BASE_EPOCHS,signed)
    io.note(tag0,dict(model=save_pt(folder,teacher.state_dict()),spec=stamp(),losses=past))
   io.say('ANCHOR',family,seed,past[0],past[-1],io.sha(folder))
   for tag in selected:
    w,r,h=path(tag,seed);conf=dict(spec=stamp(),tag=tag,seed=seed)
    if h.exists():
     m=read(h);assert m['config']==conf
     io.verified(w,m['model']);io.verified(r,m['values']);archive[f'{tag}_{seed}']=io.sha(h)
     continue
    start=time.monotonic();torch.manual_seed(seed+32)
    net=Adjustment().to(device);graph=read_graph(tag,e,device,dtype)
    net,steps=fit(net,x,y,rows,seed,EPOCHS-BASE_EPOCHS,signed,teacher,graph)
    model=save_pt(w,dict(params=net.state_dict(),config=conf,anchor=io.sha(folder),family=family))
    forecasts,check=apply(x,teacher,signed,graph,net)
    values=deliver(r,forecasts)
    card=io.note(h,dict(model=model,config=conf,anchor=io.sha(folder),values=values,losses=past+steps,gap=check,
             training_rows=len(rows),late_outcomes=False,time=time.monotonic()-start,
             release=str(torch.__version__),device=torch.cuda.get_device_name()))
    archive[f'{tag}_{seed}']=card
    io.say('CORRECTION',tag,seed,round(steps[0],4),round(steps[-1],4),round(check,7),card)
    del forecasts,net
   del x,teacher
 assert len(archive)==len(PLAN)
 io.say('ANCHORED',io.note(SHELF/f'pack_{index}.json',dict(cards=archive,spec=stamp(),late_outcomes=False)))
if __name__=='__main__':
 torch.set_num_threads(1)
 with threadpool_limits(1):work(int(sys.argv[1]))
