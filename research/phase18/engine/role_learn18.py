"""Listwise, conditional and attention models for unseen-receptor entry."""
from role_data18 import *
from role_features18 import Gate
from torch import nn
import torch.nn.functional as fn
import math,gc,argparse
EXPERIMENTS=('cohort','attention','recognition','potency','no_spatial','no_template','no_response','coverage')
def setting(kind,seed):
 assert kind in EXPERIMENTS
 return dict(kind=kind,seed=seed,batch=384,epochs=11,model=dict(width=80,mode=kind,layers=2,dropout=.12,attention=kind in ('attention','recognition')),
  learning_rate=.0018,decay=.025,rare_weight=dict(recognition=5.,coverage=3.,cohort=2.).get(kind,1.),
  weak_weight=dict(recognition=.34,coverage=.13,potency=0.).get(kind,.22))
def objective(predictions,truth,role,seen,mask,config):
 scores,query=predictions
 rank,reported,active,local,likely=scores.unbind(2)
 a=(truth==1).float();weak=(truth==0).float();obs=truth>=0
 value=a+config['weak_weight']*weak
 def mean(x,w):return (x*w).sum()/w.sum().clamp_min(1.)
 def bce(x,t,w):return mean(fn.binary_cross_entropy_with_logits(x,t.float(),reduction='none'),w)
 def list_loss(x,credit,mask,weight):
  z=credit*mask
  normal=z.sum(1,True).clamp_min(.05)
  return mean(-fn.log_softmax(x.masked_fill(~mask,-1.e4),1),z*weight/normal)
 cost=torch.where(seen,1.,config['rare_weight'])
 priority=list_loss(rank,value,mask,cost)
 assigned=list_loss(local,value,mask&seen,cost)+list_loss(local,value,mask&~seen,cost)
 # 'reported' and 'likely' are observation/recovery tasks, not binding
 # classifications over the unknowns. Only measured outcomes supervise sign.
 report=bce(reported,obs,mask*torch.where(obs,cost,.28))
 estimate=bce(likely,a,mask*torch.where(a>0,cost,.27))
 act=bce(active,a,obs*(1.+.25*weak)*cost.sqrt())
 task=bce(query,role,torch.ones_like(role))
 # Measured same-query opposition receives explicit pairwise supervision.
 contradiction=mean(fn.softplus(active[:,None,:]-active[:,:,None]),a[:,:,None]*weak[:,None,:])
 factor=1.7 if config['kind']=='potency'else .7
 overall=priority+.45*assigned+2.2*report+2.*estimate+factor*(act+.20*contradiction)+.40*task
 return overall,torch.stack((priority,assigned,report,estimate,act,contradiction,task)).detach()
def epoch(model,u,optimizer,schedule,cfg,device,idx,eligible):
 model.train();metrics=[]
 gen=torch.Generator(device=device).manual_seed(911*cfg['seed']+idx)
 order=eligible[torch.randperm(len(eligible),device=device,generator=gen)]
 for rows in order.split(cfg['batch']):
  args=unpack(u,rows);truth=u['truth'][rows];outcome=u['outcome'][rows]
  optimizer.zero_grad(set_to_none=True)
  with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=device=='cuda'):
   pred=model(*args)
  loss,score=objective(pred,truth,outcome,args[3],args[4],cfg)
  loss.backward()
  norm=nn.utils.clip_grad_norm_(model.parameters(),1.7)
  optimizer.step();schedule.step()
  metrics.append(torch.cat((loss.detach()[None],score,norm.detach()[None])))
 z=torch.stack(metrics)
 assert torch.isfinite(z).all()
 return z.mean(0).tolist()
def write_checkpoint(p,**state):
 s=tmp(p);torch.save(state,s);s.replace(p)
@torch.no_grad()
def predict(net,z,device,ix=None):
 net.eval()
 if ix is None:ix=torch.arange(len(z['ids']),device=device)
 blocks=[net(*unpack(z,i))for i in ix.split(384)]
 values=[torch.cat(t,0)for t in zip(*blocks)]
 assert all(torch.isfinite(x).all()for x in values)
 # Query order and singleton invariance, covering scoring as well as grouping.
 indices=[0,1,53,12,len(ix)-1,1]
 for j in indices:
  a=net(*unpack(z,ix[j:j+1]))
  for small,large in zip(a,values):torch.testing.assert_close(small[0],large[j],rtol=1.e-4,atol=1.e-4)
 return [x.cpu().numpy() for x in values]
def input_hash():
 files=('role_features18','role_learn18','role_data18','ligand_context18','panel18')
 return {k:sha(Path(__file__).with_name(k+'.py'))for k in files}
def run(kind,seed,device,probe=False,exclude=-1):
 assert SCOPE=='publication'
 cfg=setting(kind,seed)
 label=kind+'_'+str(seed)+(''if exclude==-1 else '_minus'+str(exclude))
 tag='role_rank_'+label
 start=time.time()
 if not probe and (J/(tag+'.json')).is_file():verified(tag);return
 root=M/'role'/label
 torch.manual_seed(seed);np.random.seed(seed);torch.set_num_threads(TH)
 if device=='cuda':torch.cuda.set_per_process_memory_fraction(.315)
 train=data('training',device,probe=probe)
 use=torch.nonzero(train['fold']!=exclude).flatten()
 keep=(2,6,11)
 if probe:cfg.update(epochs=2,batch=160);keep=(2,)
 model=Gate(**cfg['model']).to(device)
 stamp('new',label,len(use),sum(p.numel()for p in model.parameters()))
 opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['decay'],fused=device=='cuda')
 scheduler=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=cfg['learning_rate'],epochs=cfg['epochs'],
              steps_per_epoch=math.ceil(len(use)/cfg['batch']),pct_start=.155,div_factor=13.,final_div_factor=22.)
 conf=dict(settings=cfg,device=device,exclude=exclude,proofs=PROOFS,direct=ASSAY_CODE,split=REGISTRATION,torch=str(torch.__version__),scripts=input_hash())
 ck=root/'resume.pt';trace=[]
 if ck.exists()and not probe:
  st=torch.load(ck,map_location=device,weights_only=True)
  assert st['spec']==conf
  model.load_state_dict(st['model']);opt.load_state_dict(st['optimizer']);scheduler.load_state_dict(st['schedule']);trace=st['trace']
  del st
 for index in range(len(trace),cfg['epochs']):
  torch.manual_seed(seed+index*11)
  tic=time.time();values=epoch(model,train,opt,scheduler,cfg,device,index,use)
  trace.append(dict(epoch=index+1,loss=values,seconds=time.time()-tic))
  stamp(label,index+1,np.round(values,4),round(time.time()-tic,1))
  if not probe:
   if index+1 in keep:write_checkpoint(root/('rank%d.pt'%(index+1)),model=model.state_dict(),trace=trace,spec=conf)
   write_checkpoint(ck,model=model.state_dict(),optimizer=opt.state_dict(),schedule=scheduler.state_dict(),spec=conf,trace=trace)
 del opt,scheduler
 files=[]
 if not probe:
  meta=root/'model.json'
  write(meta,dict(spec=conf,trace=trace,slots=WIDTHS,rows=len(use),units='independent molecule',
      loss_terms=['objective','list','within role','reported','active retrieval','measured sign','sign order','query','preclip gradient norm']))
  files=[ck,meta]+[root/('rank%d.pt'%i)for i in keep]
 panels=['training']if exclude>=0 else list(PANELS_LATE)
 if exclude<0:del train
 gc.collect()
 for name in panels:
  if name=='training':
   z=train
   indices=torch.nonzero(z['fold']==exclude).flatten()
  else:
   z=data(name,device,probe=probe);indices=torch.arange(len(z['ids']),device=device)
  serialized={}
  for t in keep:
   if not probe:
    state=torch.load(root/('rank%d.pt'%t),map_location=device,weights_only=True)
    assert state['spec']==conf and len(state['trace'])==t
    model.load_state_dict(state['model'])
   heads,query=predict(model,z,device,indices)
   serialized['heads'+str(t)]=heads.astype('f2');serialized['query'+str(t)]=query
  if not probe:
   p=O/'role'/label/(name+'.npz')
   save(p,**serialized,**{k:z[k][indices].cpu().numpy()for k in ('ids','origin','valid','seen')},
          proof=PROOFS[name],candidate_columns=np.array(['order','reported','condition','role_order','recovery']),
          query_columns=np.array(['known_A','known_W','transfer_A','transfer_W']))
   files.append(p)
  del z,serialized;gc.collect()
 if not probe:done(tag,files,spec=conf,seconds=time.time()-start)
 stamp('finished',label,'seconds',round(time.time()-start,2),'peak_GiB',round(torch.cuda.max_memory_allocated()/2**30,2)if device=='cuda'else 0.)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--kind',choices=EXPERIMENTS);p.add_argument('--seed',default=93451,type=int)
 p.add_argument('--device',default='cuda',choices=['cuda','cpu']);p.add_argument('--probe',action='store_true')
 p.add_argument('--exclude',type=int,choices=(-1,0,1,2,3),default=-1)
 x=p.parse_args();torch.set_num_interop_threads(1)
 run(x.kind or EXPERIMENTS[(SLOT-1)%len(EXPERIMENTS)],x.seed,x.device,x.probe,x.exclude)

