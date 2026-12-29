"""Independent chronological contrast fits, one target representation per release."""
from lexical_data18 import *
from lexical_net18 import Align,MODES,objective
import argparse,copy
CUTS={'before':(DAYS[:-1],[DAYS[-1]]),'after':(DAYS,list(LATE))}
SEEDS=[912372,18324,343671]
EPOCHS=16;BATCHSIZE=768
def token(cut,mode,seed):return '_'.join(['lexicon',cut,mode,str(seed)])
def file_net(cut,mode,seed):return M/'lexicon'/cut/(mode+'_'+str(seed)+'.npz')
def parameters(net):return {k:a.detach().cpu().numpy()for k,a in net.state_dict().items()}
def restore(mode,f):
 a=read(f);m=Align(mode)
 m.load_state_dict({k:torch.tensor(v)for k,v in a.items()},strict=True)
 return m.cuda().eval()
def guard():
 return identity()|{'lexical_fit18.py':sha(HERE/'lexical_fit18.py')}
def compatible(package):
 now=guard()
 if now==package:return True
 stage=load(HERE/'lexical_compatibility18.json')
 return package==stage['fitting'] and now==stage['scoring']
def concordance(model,cases,repeat=None):
 model.eval()
 with torch.no_grad():
  u,b=model.encode(cases)
  size=35;i=torch.arange(size,device='cuda')
  m=[0,9,3,9,4,1,0];small=torch.tensor(m,device='cuda')
  data=model.molecule(cases,u,i)
  batch=model.logits(data,(u,b))
  dims=[]
  for j in [small,small[:1]]:
   pair=model.molecule(cases,u,j);test=model.logits(pair,(u,b))
   for x,y in zip(batch,test):
    assert torch.isfinite(x).all()
    diff=(x[j]-y).abs().max().item();dims.append(diff)
    torch.testing.assert_close(x[j],y,atol=.00035,rtol=.0002)
  if repeat:
   original=repeat.encode(cases)
   args=repeat.molecule(cases,original[0],i)
   for x,v in zip(batch,repeat.logits(args,original)):torch.testing.assert_close(x,v,atol=.00002,rtol=.00002)
  return max(dims)
def batches(d,mode,cap=0):
 v=[];merge=mode!='ordinary'
 for k,z in d.items():
  p=z.objective
  def parts(ids):
   return [q for q in ids.split(BATCHSIZE)if len(q)>=32]
  a=parts(torch.randperm(len(p.q),device='cuda'))
  v.extend((k,q,False)for q in a)
  if merge:
   # Every cohort contributes an extra within-risk contrast. The query
   # encoder receives no indicator of which sampled task it belongs to.
   target=max(1,round(.27*len(a)))
   for _ in range(target):
    ids=p.novel[torch.randperm(len(p.novel),device='cuda')[:BATCHSIZE]]
    v.append((k,ids,True))
 order=torch.randperm(len(v),device='cpu').tolist()
 return [v[j]for j in order[:cap or len(v)]]
def trial(d,cut,mode,seed,probe=False):
 name=token(cut,mode,seed);f=file_net(cut,mode,seed)
 if (J/(name+'.json')).exists()and not probe:
  r=verified(name);assert compatible(r['package'])
  return
 torch.manual_seed(seed);t=time.time()
 net=Align(mode).cuda()
 opt=torch.optim.AdamW(net.parameters(),lr=.0014,weight_decay=.07,fused=True)
 ema=copy.deepcopy(net).requires_grad_(False)
 training=[];num=0
 epochs=2 if probe else EPOCHS
 for e in range(epochs):
  net.train()
  lr=(.0018*(.16+.84*(1.+math.cos(math.pi*e/epochs))*.5))*min(1.,(e+1)/2.)
  for g in opt.param_groups:g['lr']=lr
  loss=[[],[]];start=time.time()
  v=batches(d,mode,10 if probe else 0)
  for k,q,b in v:
   opt.zero_grad(set_to_none=True)
   objective0,value=objective(net,d[k],q)
   objective0.backward()
   torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
   opt.step()
   with torch.no_grad():
    num+=1
    torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),max(.023,1./num))
   loss[int(b)].append(value)
  means=[torch.stack(data).mean(0).tolist()if data else None for data in loss]
  assert np.isfinite(means[0]).all()
  training.append(dict(epoch=e+1,updates=num,lr=lr,loss=means,seconds=time.time()-start))
  stamp(name,e+1,round(time.time()-t,2),num,[round(u,4)for u in means[0]])
 sample=d[list(d)[-1]]
 if probe:
  import tempfile
  with tempfile.TemporaryDirectory()as root:
   z=Path(root)/'check.npz'
   save(z,**parameters(ema))
   stamp('probe',mode,concordance(ema,sample,restore(mode,z)),torch.cuda.max_memory_allocated()//10**6)
  return
 save(f,**parameters(ema))
 replay=restore(mode,f)
 agreement=concordance(ema,sample,replay)
 assert all(d[k].objective.split['last']<=(2021 if cut=='before'else 2023)for k in d)
 trace=F/'lexicon'/cut/(mode+'_'+str(seed)+'_fit.json')
 write(trace,training)
 done(name,[f,trace],package=guard(),cut=cut,model=mode,seed=seed,history={k:v.objective.split for k,v in d.items()},
      next=CUTS[cut][1],encoder=LANG,molecule=DENSE,source={k:PIN[k] for k in d},max_delta=agreement,
      updates=num,epochs=epochs,torch=torch.__version__,gpu=torch.cuda.get_device_name(),seconds=time.time()-t)
def environment():
 torch.set_num_threads(2)
 torch.backends.cuda.matmul.allow_tf32=False
 if LOCAL:torch.cuda.set_per_process_memory_fraction(.56)
def run(today,ways,seeds,probe):
 assert SCOPE=='publication'
 environment();sequence=seq_source()
 for cut in today:
  if all((J/(token(cut,m,s)+'.json')).exists()for m in ways for s in seeds)and not probe:
   for m in ways:
    for s in seeds:assert compatible(verified(token(cut,m,s))['package'])
   continue
  groups=CUTS[cut][0]
  d={}
  for k in (groups[-2:]if probe else groups):
   d[k]=episode(k,sequence,True);stamp('train',k,d[k].objective.split)
  for seed in seeds:
   for mode in ways:
    trial(d,cut,mode,seed,probe)
    gc.collect();torch.cuda.empty_cache()
  del d;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
 p.add_argument('--cut',nargs='+',choices=CUTS,default=list(CUTS))
 p.add_argument('--seeds',nargs='+',type=int,default=SEEDS[:1])
 p.add_argument('--probe',action='store_true')
 a=p.parse_args()
 with threadpool_limits(TH):run(a.cut,a.modes,a.seeds,a.probe)
