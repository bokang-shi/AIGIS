"""Resumable calibration for direct, field and neural offers under one ranking.
All hyperparameters, learning settings, rows, groups and input hashes recorded.
"""
from offer_bank18 import *
from offer_critic18 import Critic,criterion
import argparse,shutil
MODES=('full','specific','rescue','restricted','no_teacher','only_teacher','tail')
def store(f,**kw):
 p=tmp(f);torch.save(kw,p);p.replace(f)
def restore(f):
 return torch.load(f,map_location='cpu',weights_only=True)
def describe(mode,seed):
 assert mode in MODES
 return dict(mode=mode,seed=seed,epochs=9,lr=.00155,weight_decay=.035,drop=.18,width=80,batch=320,save=[2,4,9],
  source={k:sha(Path(__file__).with_name(k))for k in ('offer_fit18.py','offer_critic18.py','offer_bank18.py',
  'offer_sources18.json','field_data18.py','field_sources18.json','metric_network18.py')},torch=str(torch.__version__),
  reference=REFERENCE,partition=PARTITION,bank=BASIS23,measure=ASSAY,guard=GUARD,scores=list(CHANNELS))
def epoch(cfg,e,m,opt,sched,train,probe):
 tic=time.time();torch.manual_seed(cfg['seed']+e*84)
 m.train();order=torch.randperm(len(train['ids']),device='cuda');report=[]
 for i,ix in enumerate(order.split(cfg['batch'])):
  if probe and i>12:break
  opt.zero_grad(set_to_none=True)
  args=pack(train,ix)
  with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
   z=m(*args)
  loss,record=criterion(z,train['truth'][ix],train['amount'][ix],args[0],args[-1],cfg['mode'])
  loss.backward()
  grad=torch.nn.utils.clip_grad_norm_(m.parameters(),1.8)
  opt.step();sched.step()
  report.append(torch.cat((record,grad.reshape(1))))
 stats=torch.stack(report)
 if not torch.isfinite(stats).all():raise ValueError('nonfinite training step')
 values=stats.mean(0).tolist()
 info=dict(epoch=e,lr=sched.get_last_lr()[0],losses=values,seconds=time.time()-tic,peak=int(torch.cuda.max_memory_allocated()/2**20))
 stamp(cfg['mode'],e,'loss',np.round(values[:8],4),'seconds',round(info['seconds'],2),'peak',info['peak'])
 return info
@torch.inference_mode()
def infer(model,d,probe=False):
 model.eval();ids=torch.arange(len(d['ids']),device='cuda')
 n=min(len(ids),1121)if probe else len(ids)
 values=[];query=[]
 def apply(idx):
  w=torch.arange(320,device='cuda').clamp_max(len(idx)-1)
  return [a[:len(idx)]for a in model(*pack(d,idx[w]))]
 for ix in ids[:n].split(320):
  logits,control=apply(ix)
  values.append(logits);query.append(control)
 h=torch.cat(values);g=torch.cat(query)
 assert torch.isfinite(h).all()and torch.isfinite(g).all()
 for subset in ([2,7,0,1,7,0,n-1],[7],[n-1]):
  ix=ids[subset];a,b=apply(ix)
  torch.testing.assert_close(h[ix],a,atol=.00005,rtol=.00005);torch.testing.assert_close(g[ix],b,atol=.00005,rtol=.00005)
 return h.half().cpu().numpy(),g.cpu().numpy()
def run(train,mode,seed,probe):
 label=mode+'_'+str(seed);key='offer_fit_'+label
 cfg=describe(mode,seed)
 if not probe and (J/(key+'.json')).exists():
  assert verified(key)['spec']==cfg;return
 if shutil.disk_usage(R).free<6.8*2**30:raise OSError('preserve storage')
 torch.manual_seed(seed)
 model=Critic(mode,cfg['width'],cfg['drop']).to('cuda')
 model.normalize(train['x'],train['u'])
 opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'],fused=True)
 sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=cfg['lr'],epochs=cfg['epochs'],
   steps_per_epoch=math.ceil(len(train['ids'])/cfg['batch']),pct_start=.14,div_factor=11.,final_div_factor=23.)
 dest=M/'offer_fit'/label;resume=dest/'resume.pt';trace=[]
 if not probe and resume.is_file():
  ck=restore(resume);assert ck['spec']==cfg
  model.load_state_dict(ck['net']);opt.load_state_dict(ck['opt']);sched.load_state_dict(ck['sched']);trace=ck['trace']
  del ck
 for e in range(len(trace)+1,cfg['epochs']+1):
  trace.append(epoch(cfg,e,model,opt,sched,train,probe))
  if probe:break
  if e in cfg['save']:store(dest/f'epoch{e}.pt',net=model.state_dict(),spec=cfg,epoch=e)
  store(resume,net=model.state_dict(),spec=cfg,trace=trace,opt=opt.state_dict(),sched=sched.state_dict())
 del opt,sched
 if not probe:
  f=F/'offer_fit'/(label+'.json')
  write(f,dict(trace=trace,spec=cfg,terms=['total','list','local','active','exposure','weak','sign','quantity',
    'opposition','context','order','gradient']))
  files=[f,resume,*[dest/f'epoch{e}.pt'for e in cfg['save']]]
 for panel in ('offaxis','supported_late'):
  d=data(panel,'cuda');output={}
  for e in cfg['save']:
   if not probe:
    ck=restore(dest/f'epoch{e}.pt');assert ck['spec']==cfg and ck['epoch']==e
    model.load_state_dict(ck['net'])
   output['logits'+str(e)],output['query'+str(e)]=infer(model,d,probe)
   if probe:break
  if not probe:
   # Candidate identities are addressed by signed manifests.
   q=O/'offer_scores'/label/(panel+'.npz')
   dst=tmp(q)
   with dst.open('wb')as stream:np.savez_compressed(stream,**output,origin=d['origin'].cpu().numpy(),ids=d['ids'].cpu().numpy())
   dst.replace(q);files.append(q)
  del d,output;gc.collect()
 if not probe:done(key,files,spec=cfg)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('modes',nargs='+',choices=MODES);p.add_argument('--seed',type=int,default=33517)
 p.add_argument('--probe',action='store_true')
 args=p.parse_args();assert LOCAL and SCOPE=='publication'
 torch.set_num_interop_threads(1);torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.69)
 torch.backends.cuda.matmul.allow_tf32=False
 train=data('training','cuda',args.probe)
 for mode in args.modes:
  run(train,mode,args.seed,args.probe);gc.collect();torch.cuda.empty_cache()
