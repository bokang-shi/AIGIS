"""Self-contained grouped development fits for expected gain under each prefix."""
from prefix_model18 import *
from datetime import datetime,timezone
import argparse,io
BATCH=256
STEPS=24
RATE=.00165
SEEDS=(11471,201181,90413)
SCRIPTS=('bench','series_paths18','features','prefix_wire18','prefix_data18','prefix_model18','prefix_fit18')
def file(variant,k,seed):return PREF/(str(k)+'_'+variant+'_'+str(seed)+'.pt')
def packet(k):return PREF/('estimates_'+str(k)+'.npz')
def receipt(k):return REPORT/('prefix_fit_'+str(k)+'.json')
def check(device,label):
 ram=host(label,2.84)
 size=torch.cuda.memory_reserved()/2**30 if device.type=='cuda'else 0.
 assert size<7.50
 log(label,'host',ram,'available',round(psutil.virtual_memory().available/2**30,2),'CUDA',round(size,2))
class Study:
 def __init__(self,source,header,relations,device):
  def values(x):return torch.as_tensor(x,device=device)
  self.device=device
  self.start=header['historical_start']
  self.width=source['x'].shape[2]
  self.train=values(np.flatnonzero(source['train']))
  self.test=values(np.flatnonzero(~source['train']))
  self.x=values(source['x'])
  self.y=values(source['y'])
  self.count=values(source['total'])
  self.target=values(source['target'])
  self.links=relations
  self.shuffle=values(source['shuffle']).long()
  assert not self.count[self.test].any() and not self.y[self.test].any()
 def material(self,variant,key):
  target=self.target[key]
  links=self.links[target[:,:,None],target[:,None,:]]
  x=self.x[key]
  if variant=='native':
   x=x.clone();x[:,:,self.start:]=0.
  elif variant=='scrambled':
   x=x.clone()
   reference=x[:,:,self.start:].clone()
   x[:,:,self.start:]=reference.gather(1,self.shuffle[key][:,:,None].expand(-1,-1,reference.shape[2]))
  return x,links
def configuration(outer,context,pins,link,names):
 return dict(role=MARK,version=VERSION,k=int(outer),models=list(VARIANTS),seeds=list(SEEDS),
  code={n:sha(HERE/(n+'.py'))for n in SCRIPTS},roles=DECLARATION,episodes=EPDECL,history=pins,
  components=context,relation=link,names=names,bank=BENCH_HASH,benchmark_conditional=PAIR_PIN,
  epochs=STEPS,step=RATE,batch=BATCH,architecture=[DIM,HEADS,PAIR,N_REL],pytorch=str(torch.__version__),
  objective='reported-active normalized singleton and pair rewards using all observed actives as the denominator',
  has_current_order=False)
def version(cfg,variant,seed):
 return stamp(dict(configuration=cfg,variant=variant,seed=int(seed)))
def checkpoint(p,net,opt,uid,history):
 bundle=dict(uid=uid,model=net.state_dict(),records=history,epoch=len(history))
 if len(history)<STEPS:bundle.update(optimizer=opt.state_dict())
 atomic(p,lambda h:torch.save(bundle,h))
def reload(p,uid,study,variant):
 d=torch.load(p,map_location=study.device,weights_only=True)
 assert d['uid']==uid and len(d['records'])==d['epoch']<=STEPS
 net=Learner(variant,study.width).to(study.device)
 net.load_state_dict(d['model'],strict=True);net.eval()
 return net,d
def optimize(study,net,variant,opt,seed,epoch,short=False):
 start=time.monotonic();net.train()
 torch.manual_seed(seed+epoch*31)
 device=study.device
 train=study.train[torch.randperm(len(study.train),device=device)]
 if short:train=train[:BATCH*2]
 batches=train.split(BATCH)
 acc=torch.zeros(8,dtype=torch.float64,device=device)
 for j,idx in enumerate(batches):
  depth=epoch-1+(j+1.)/len(batches)
  value=RATE*min(.25+depth*.5,1.)*(.11+.89*.5*(1.+math.cos(math.pi*depth/STEPS)))
  for w in opt.param_groups:w['lr']=value
  x,connections=study.material(variant,idx)
  opt.zero_grad(set_to_none=True)
  output=net(x,connections)
  loss,parts=criterion(output,study.y[idx],study.count[idx],variant)
  loss.backward()
  grad=torch.nn.utils.clip_grad_norm_(net.parameters(),2.0)
  opt.step()
  acc+=torch.cat([parts,grad[None]]).double()*len(idx)
 assert torch.isfinite(acc).all()
 vals=(acc/len(train)).cpu().tolist()
 return dict(epoch=epoch,rows=len(train),batches=len(batches),seconds=round(time.monotonic()-start,3),
    rate=float(value),loss=vals[0],singleton=vals[1],conditional=vals[2],reports=vals[3],
    active=vals[4],prefix=vals[5],pair=vals[6],gradient=vals[7])
def fit(study,cfg,variant,seed,deadline):
 k=cfg['k'];uid=version(cfg,variant,seed);path=file(variant,k,seed);device=study.device
 torch.manual_seed(seed)
 if path.exists():
  net,d=reload(path,uid,study,variant)
  if len(d['records'])==STEPS:return net,d['records']
  history=d['records']
 else:net=Learner(variant,study.width).to(device);d=None;history=[]
 opt=torch.optim.AdamW(net.parameters(),lr=RATE,weight_decay=.014,fused=device.type=='cuda')
 if d:opt.load_state_dict(d['optimizer'])
 for epoch in range(len(history)+1,STEPS+1):
  stats=optimize(study,net,variant,opt,seed,epoch)
  history.append(stats)
  if epoch==1 or epoch%6==0 or time.time()>=deadline:
   checkpoint(path,net,opt,uid,history)
   log('prefix',k,variant,seed,epoch,STEPS,round(stats['loss'],5),round(stats['conditional'],4),stats['seconds'],'s')
  if epoch==1 and seed==SEEDS[0]:check(device,'fit')
  if time.time()>=deadline:raise TimeoutError('checkpoint saved')
 net0,packed=reload(path,uid,study,variant)
 for name,v in net.state_dict().items():torch.testing.assert_close(v,packed['model'][name],rtol=0.,atol=0.)
 return net0,history
@torch.no_grad()
def estimate(study,model,variant,idx):
 model.eval();n=len(idx);assert 1<=n<=BATCH
 batch=idx if n==BATCH else torch.cat([idx,idx[:1].expand(BATCH-n)])
 x,link=study.material(variant,batch)
 out=model(x,link)
 return {k:v[:n]for k,v in out.items()if k!='logits'}
@torch.no_grad()
def predict(study,net,variant,short=False):
 idx=study.test[:BATCH+8]if short else study.test
 samples=[estimate(study,net,variant,b)for b in idx.split(BATCH)]
 out={k:torch.cat([d[k]for d in samples])for k in samples[0]}
 single=out['single'];pair=out['joint']
 assert torch.isfinite(single).all()and torch.isfinite(pair).all()
 assert (single>=0).all()and (single.sum(1)<=1.000001).all()
 assert (pair>=0).all()and (pair<=single[:,None,:]+1.e-6).all()
 assert not pair.diagonal(dim1=1,dim2=2).any()
 torch.testing.assert_close(pair,pair.transpose(1,2),atol=2.e-7,rtol=1.e-6)
 parity={}
 for label,pick in [('single',[11]),('repeat',[2,71,0,102,3,71])]:
  test=estimate(study,net,variant,idx[pick])
  errors=[]
  for k,v in out.items():
   errors.append(float((test[k]-v[pick]).abs().max()))
   torch.testing.assert_close(test[k],v[pick],rtol=2.e-5,atol=5.e-6)
  parity[label]=max(errors)
 i,j=torch.triu_indices(CUT,CUT,offset=1,device=study.device)
 out['joint']=pair[:,i,j]
 return {k:v.cpu().numpy()for k,v in out.items()},parity
def assert_complete(k,config):
 card=receipt(k)
 if not card.exists():return False
 record=json.loads(card.read_text())
 assert record['configuration']==config and record['uid']==stamp(config)
 for path in (packet(k),*(file(a,k,seed)for a in VARIANTS for seed in SEEDS)):
  assert sha(path)==record['files'][path.name]
 return True
def run(device,deadline):
 u,x,records,pins=inputs()
 matrix,names=connections(u);link=digest(matrix)
 relations=torch.as_tensor(matrix,device=device)
 del matrix,u;check(device,'historical roles')
 for k in range(4):
  if time.time()>deadline:raise TimeoutError('handoff')
  start=time.monotonic()
  features,header=prepare(k,x,records);cfg=configuration(k,header,pins,link,names)
  if assert_complete(k,cfg):del features;continue
  study=Study(features,header,relations,device)
  held=~features['train'];result={j:features[j][held]for j in ('q','ids')}
  result.update(mean=features['mean'],sd=features['sd'])
  del features;check(device,'prepared fold '+str(k))
  paths=[];details={}
  for variant in VARIANTS:
   seeds={};worlds={}
   for seed in SEEDS:
    net,history=fit(study,cfg,variant,seed,deadline)
    values,repeat=predict(study,net,variant)
    p=file(variant,k,seed);paths.append(p)
    seeds[str(seed)]=dict(uid=version(cfg,variant,seed),records=history,checks=repeat,model=p.name)
    for key,v in values.items():worlds.setdefault(key,[]).append(v)
    del net;gc.collect()
   for name,pred in worlds.items():
    value=np.mean(np.stack(pred),axis=0,dtype='f8').astype('f')
    assert np.isfinite(value).all()
    result[variant+'_'+name]=value if name in ('single','joint')else value.astype('f2')
   details[variant]=seeds;del worlds
  compressed(packet(k),**result)
  done(receipt(k).stem,[packet(k),*paths],configuration=cfg,uid=stamp(cfg),models=details,
    fields={j:digest(v)for j,v in result.items()},elapsed=round(time.monotonic()-start,2),
    peak_cuda=float(torch.cuda.max_memory_reserved()/2**30))
  assert assert_complete(k,cfg)
  log('sealed AP role',k,len(result['q']),len(paths))
  del study,result;gc.collect();torch.cuda.empty_cache()
def smoke():
 d=torch.device('cpu')
 u,x,records,pins=inputs();m,names=connections(u)
 data,header=prepare(0,x,records)
 study=Study(data,header,torch.as_tensor(m),d)
 check(d,'fixture inputs')
 for v in VARIANTS:
  seed=SEEDS[0]
  net=Learner(v,study.width)
  opt=torch.optim.AdamW(net.parameters(),lr=RATE)
  stats=optimize(study,net,v,opt,seed,1,True)
  test=io.BytesIO();torch.save(dict(weights=net.state_dict(),state=opt.state_dict(),stats=stats),test)
  test.seek(0);ret=torch.load(test,map_location='cpu',weights_only=True)
  duplicate=Learner(v,study.width);duplicate.load_state_dict(ret['weights'],strict=True)
  estimates,p=predict(study,duplicate,v,True)
  assert all(np.isfinite(a).all()for a in estimates.values())
  log(v,stats['loss'],p)
 check(d,'training and fixed query replay')
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true')
 parser.add_argument('--end',help='UTC cutoff, yyyy-mm-ddTHH:MM:SS')
 args=parser.parse_args();torch.set_num_threads(MAXTH);torch.set_num_interop_threads(1)
 if args.smoke:smoke();return
 if not args.end:raise ValueError('authorized GPU interval required')
 deadline=datetime.fromisoformat(args.end).replace(tzinfo=timezone.utc).timestamp()-90.
 if deadline-time.time()<180:raise TimeoutError('handoff before fit')
 device=torch.device('cuda:0')
 torch.cuda.set_per_process_memory_fraction(min(.93,7.25*2**30/torch.cuda.get_device_properties(device).total_memory),device)
 torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False
 run(device,deadline)
if __name__=='__main__':main()
