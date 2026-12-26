"""Train the two-domain chemical retrieval network. No late measured labels."""
from role_data18 import history,targets
from role_learn18 import write_checkpoint
from metric_network18 import *
from paths18 import *
import argparse,gc,collections
DATA='metric_overlap'
SPEC=('consensus','attention','selectivity','fingerprint','isotropic','hybrid')
PIN='a5817c4dc416630129d9ef1f88e683b24133dc349bb2142f4c0461309acb7be3'
def recipe(name,seed):
 assert name in SPEC
 return dict(mode=name,seed=seed,weak=.00 if name=='selectivity'else .18,sign=2.6 if name=='selectivity'else 1.1,
    epochs=9,lr=.002,wd=.027,batch=512,
    architecture=dict(width=96,attention=name=='attention',views=dict(fingerprint=[0],isotropic=[1],hybrid=[2]).get(name,[0,1,2])),
    source={x:sha(Path(__file__).with_name(x+'.py'))for x in ('metric_learn18','metric_network18','role_data18')},
    manifest=sha(J/(DATA+'.json')))
def data(name,report,device,views,quick=False):
 bag=collections.defaultdict(list)
 train=name=='training';root=O/'metric'/DATA/name
 files={k.replace(chr(92),'/'):v for k,v in report['files'].items()}
 for f in sorted(root.glob('m*.npz')):
  if not f.name[1:-4].isdigit():continue
  assert sha(f)==files[f.relative_to(R).as_posix()]
  z=read(f);assert str(z['metric'])==PIN and str(z['code'])==report['code']
  ids=torch.as_tensor(z['ids'],device=device).int()
  feats=torch.as_tensor(z['features'],device=device)
  views_ok=torch.as_tensor([j in views for j in range(3)],device=device)
  ids=ids.masked_fill(~views_ok[None,:,None],-1);feats[:,~views_ok]=0.
  assert torch.isfinite(feats).all() and ids.shape[1:]==(3,20)
  u,idx,n=match(ids)
  for k,t in dict(ids=u.int(),address=idx,origin=torch.as_tensor(z['origin'],device=device).int(),features=feats,pre=n).items():
   bag[k].append(t)
  if quick:break
 assert bag
 z={k:torch.cat(v)for k,v in bag.items()};del bag
 n=len(z['ids']);valid=z['ids']>=0
 z['valid']=valid;assert valid.any(1).all()
 if not quick:assert n==dict(training=213310,offaxis=2951,supported_late=45119)[name]
 origin=z['origin'].cpu().numpy()
 assert (np.diff(origin)>0).all()
 if train:
  h=history();q,t,y,sort,grade=targets(h,origin)
  ids=z['ids'].cpu().numpy()
  target=np.full_like(ids,-1,dtype='i1')
  for i in range(0,n,8192):
   x=ids[i:i+8192];keys=(i+np.arange(len(x),dtype='i8'))[:,None]*20429+x
   j=np.searchsorted(sort,keys).clip(0,len(sort)-1)
   target[i:i+len(x)]=np.where((sort[j]==keys)&(x>=0),grade[j],-1)
  assert not ((target>=0)&(ids<0)).any()
  z['truth']=torch.as_tensor(target,device=device)
  # Query-level task for determining if any candidate is recoverable.
  outcome=np.column_stack(((target==1).any(1),(target>=0).any(1),(target==0).any(1))).astype('f')
  z['outcome']=torch.as_tensor(outcome,device=device)
  stamp('truth',int((target==1).sum()),int((target==0).sum()),'accepted active fraction',round(float(outcome[:,0].mean()),4))
 else:assert np.array_equal(origin,np.arange(n))
 stamp(name,n,'mean proposals',round(z['pre'].float().mean().item(),2),'trimmed',int((z['pre']>WIDTH).sum()))
 return z
def features(z,ix):return z['features'][ix],z['address'][ix],z['valid'][ix]
@torch.no_grad()
def predict(model,z):
 model.eval()
 ix=torch.arange(len(z['valid']),device=z['ids'].device)
 p=[model(*features(z,j))for j in ix.split(512)]
 h,q=map(torch.cat,zip(*p))
 assert h.isfinite().all()and q.isfinite().all()
 for i in [0,19,8,len(ix)-1]:
  a,b=model(*features(z,ix[i:i+1]))
  torch.testing.assert_close(a,h[i:i+1],rtol=.00008,atol=.00009)
  torch.testing.assert_close(b,q[i:i+1],rtol=.00008,atol=.00009)
 return h.half().cpu().numpy(),q.half().cpu().numpy()
def run(mode,seed,device,probe=False):
 assert SCOPE=='publication'and mode in SPEC
 label=mode+'_'+str(seed);tag='dual_metric_'+label;clock=time.time()
 if not probe and (J/(tag+'.json')).is_file():verified(tag);return
 torch.set_num_threads(2);torch.manual_seed(seed)
 if device=='cuda':torch.cuda.set_per_process_memory_fraction(.298);torch.backends.cuda.matmul.allow_tf32=False
 cfg=recipe(mode,seed);r=verified(DATA,False)
 assert r['training']==PIN and cfg['manifest']==sha(J/(DATA+'.json'))
 d=data('training',r,device,cfg['architecture']['views'],quick=probe)
 model=Blend(**cfg['architecture']).to(device);n=len(d['ids']);batch=cfg['batch']
 opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['wd'],fused=device=='cuda')
 sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=cfg['lr'],epochs=cfg['epochs'],steps_per_epoch=math.ceil(n/batch),pct_start=.2)
 folder=M/'metric'/label
 resume=folder/'resume.pt';history0=[];checkpoints=[2,5,9]
 if resume.exists()and not probe:
  v=torch.load(resume,map_location=device,weights_only=True);assert v['spec']==cfg
  model.load_state_dict(v['model']);sch.load_state_dict(v['schedule']);opt.load_state_dict(v['optimizer']);history0=v['trace'];del v
 for i in range(len(history0),1 if probe else cfg['epochs']):
  first=time.time();model.train();torch.manual_seed(seed+37*i)
  metrics=[]
  for j in torch.randperm(n,device=device).split(batch):
   opt.zero_grad(set_to_none=True)
   with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=device=='cuda'):
    prediction=model(*features(d,j))
   obj,metrics0=loss(prediction,d['truth'][j],d['valid'][j],d['outcome'][j],cfg)
   obj.backward();norm=nn.utils.clip_grad_norm_(model.parameters(),1.8)
   opt.step();sch.step();metrics.append(torch.cat((metrics0,norm[None])))
  stats=torch.stack(metrics);assert stats.isfinite().all()
  trace=stats.mean(0).tolist();duration=round(time.time()-first,2)
  stamp(label,i+1,np.round(trace,4),duration);history0.append(dict(epoch=i+1,metrics=trace,seconds=duration))
  if probe:predict(model,d);return
  if i+1 in checkpoints:write_checkpoint(folder/f'epoch{i+1}.pt',model=model.state_dict(),spec=cfg,trace=history0)
  write_checkpoint(resume,model=model.state_dict(),spec=cfg,trace=history0,optimizer=opt.state_dict(),schedule=sch.state_dict())
 del opt,d,sch;gc.collect()
 desc=folder/'description.json'
 write(desc,dict(spec=cfg,history=history0,fields=['total','order','reported','active_credit','weak_credit','sign','selectivity','capture','ranking_contrast','gradient'],
     labels='Only historical observed pairs supervise sign',direct=True))
 files=[desc,resume]+[folder/f'epoch{e}.pt'for e in checkpoints]
 for k in ['offaxis','supported_late']:
  z=data(k,r,device,cfg['architecture']['views'])
  out=dict(ids=z['ids'].short().cpu().numpy(),valid=z['valid'].cpu().numpy(),origin=z['origin'].cpu().numpy())
  for e in checkpoints:
   m=torch.load(folder/f'epoch{e}.pt',map_location=device,weights_only=True)
   assert m['spec']==cfg and len(m['trace'])==e
   model.load_state_dict(m['model'])
   out['pred'+str(e)],out['row'+str(e)]=predict(model,z)
  f=O/'metric'/label/(k+'.npz');save(f,**out)
  files.append(f);del z,out
 done(tag,files,seconds=time.time()-clock,spec=cfg)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=SPEC);p.add_argument('--seed',type=int,default=77169)
 p.add_argument('--device',choices=('cuda','cpu'),default='cuda');p.add_argument('--probe',action='store_true')
 a=p.parse_args();run(a.mode,a.seed,a.device,probe=a.probe)
