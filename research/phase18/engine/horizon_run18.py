"""Fit and checkpoint against historical first-study episodes. No later labels."""
from horizon_graph18 import *
from horizon_net18 import Horizon,objective,KINDS
import argparse
DEFAULT=83581
BASELINE=DATES[-2];FINAL=DATES[-1]
def label(cut,mode,seed):return f'{cut}_{mode}_{seed}'
def where(cut,mode,seed):
 k=label(cut,mode,seed)
 return 'horizon_fit_'+k,M/'horizon'/k
def options(cut,mode,seed):
 return dict(cut=cut,mode=mode,seed=seed,epochs=10,save=[2,5,10],batch=128,
  width=48,drop=.29,lr=.00205,decay=.056,train=[d for d in DATES if d<cut],
  code={k:sha(Path(__file__).with_name(k))for k in ('horizon_graph18.py','horizon_net18.py','horizon_run18.py','time_inputs18.json','horizon_sources18.json')},
  axis=REV,molecules=OLDVEC,bank=POOL,language=LANGUAGE,scope=SCOPE)
def record(path,**data):
 p=tmp(path);torch.save(data,p);p.replace(path)
def restored(f,dev):
 return torch.load(f,map_location=dev,weights_only=True)
def model(cfg,dev):
 return Horizon(cfg['mode'],cfg['width'],cfg['drop']).to(dev)
def unpack(d,idx):return [d[k][idx]for k in ('x','ids','molecule')]
def prepare(folds):
 records={}
 for d in folds:
  g=build(d);a,rows,index=queries(g)
  assert (a['rec']>=0).any(1).all()
  records[d]=g,a
 print('RISK',sum(len(x['ids'])for g,x in records.values()),'peak',round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)
 return records
def epoch(net,data,cfg,e,opt,sched,probe):
 tic=time.time();seed=cfg['seed']+347*e
 torch.manual_seed(seed)
 rng=np.random.default_rng(seed)
 steps=[]
 for key,(g,a)in data.items():
  for ix in torch.randperm(len(a['ids']),device=g.dev).split(cfg['batch']):
   steps.append((key,ix))
 rng.shuffle(steps)
 net.train();trace=[]
 for i,(key,ix)in enumerate(steps):
  if probe and i>=9:break
  g,a=data[key];opt.zero_grad(set_to_none=True)
  loss,s=objective(net,g,{k:x[ix]for k,x in a.items()})
  loss.backward();grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.6)
  opt.step();sched.step();trace.append(torch.cat([s,grad.view(1)]))
 q=torch.stack(trace)
 if not torch.isfinite(q).all():raise ValueError('nonfinite epoch')
 avg=q.mean(0).cpu().tolist()
 part=dict(epoch=e,metrics=avg,secs=round(time.time()-tic,3),peak=int(torch.cuda.max_memory_allocated()/2**20))
 stamp(cfg['mode'],cfg['seed'],e,np.round(avg,3),part['secs'],part['peak'])
 return part
def fit(data,cfg,probe):
 seed=cfg['seed'];mode=cfg['mode'];tag,root=where(cfg['cut'],mode,seed)
 trace=[];dev=next(iter(data.values()))[0].dev
 assert sorted(data)==cfg['train']
 assert cfg['cut'] not in data
 if not probe and (J/(tag+'.json')).exists():
  assert verified(tag)['config']==cfg;return
 steps=sum(math.ceil(len(a['ids'])/cfg['batch'])for g,a in data.values())
 torch.manual_seed(seed);net=model(cfg,dev)
 opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=cfg['decay'])
 sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=cfg['lr'],epochs=cfg['epochs'],steps_per_epoch=steps,pct_start=.18,div_factor=8.)
 resume=root/'resume.pt'
 if not probe and resume.is_file():
  t=restored(resume,dev);assert t['config']==cfg
  trace=t['trace'];net.load_state_dict(t['model']);opt.load_state_dict(t['opt']);sched.load_state_dict(t['schedule'])
 for e in range(len(trace)+1,cfg['epochs']+1):
  trace.append(epoch(net,data,cfg,e,opt,sched,probe))
  if probe:return
  if e in cfg['save']:record(root/f'e{e}.pt',config=cfg,model=net.state_dict(),epoch=e)
  record(resume,config=cfg,model=net.state_dict(),opt=opt.state_dict(),schedule=sched.state_dict(),trace=trace)
 if not probe:
  h=root/'history.json';write(h,trace)
  files=[h,resume]+[root/f'e{e}.pt'for e in cfg['save']]
  done(tag,files,config=cfg,queries=sum(len(v['ids'])for g,v in data.values()),device=torch.cuda.get_device_name())
def trained(cfg,e,dev):
 tag,root=where(cfg['cut'],cfg['mode'],cfg['seed'])
 info=verified(tag);assert info['config']==cfg
 t=restored(root/f'e{e}.pt',dev);assert t['config']==cfg and t['epoch']==e
 net=model(cfg,dev);net.load_state_dict(t['model'])
 net.eval()
 return net,sha(J/(tag+'.json'))
def setup():
 assert SCOPE=='publication'
 torch.backends.cuda.matmul.allow_tf32=False
 torch.set_num_threads(TH)
 if LOCAL:torch.cuda.set_per_process_memory_fraction(.57)
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--modes',nargs='+',choices=KINDS);p.add_argument('--seed',type=int,default=DEFAULT)
 p.add_argument('--cut',choices=[BASELINE,FINAL],default=BASELINE)
 p.add_argument('--probe',action='store_true')
 args=p.parse_args();setup();modes=args.modes or [KINDS[SLOT-1]]
 data=prepare([d for d in DATES if d<args.cut])
 for k in modes:fit(data,options(args.cut,k,args.seed),args.probe);gc.collect()
if __name__=='__main__':main()
