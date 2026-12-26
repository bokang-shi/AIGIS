"""Train historical chemical heads with source-stratified nuisance transfer."""
from translation_data18 import *
import translation_net18 as net
import torch
ARMSEED=224211;NSTEP=18;EVALUATE=(8,13,18)
def dump(path,d):atomic(path,lambda f:torch.save(d,f))
def get(path):return torch.load(path,map_location='cpu',weights_only=True)
def result(mode):return P/(mode+'_scores.npy')
def meta(mode):return REPORT/('translation_fit_'+mode+'.json')
def config_key(cfg):return hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
def material(large=True):
 r=json.loads(RECEIPT.read_text())
 assert sha(BINARY)==r['files'][BINARY.name]and r['full']==FPIN and r['query']==sha(QUERY)==QPIN
 assert r['source']==sha(HERE/'translation_data18.py')and r['inputs']==REF and r['labels']==0 and r['scope']==RELEASE
 m=read(BINARY);assert measure(m)==r['registration']
 for key,seed in [('odds',None),('control',SEED)]:
  _,v=estimate(m,shuffle=seed);np.testing.assert_array_equal(v,m[key])
 x=None
 if large:
  assert sha(MATRIX)==r['pack_hash']
  x=np.load(MATRIX)
  assert digest(x)==r['training']and x.shape==(len(m['alias']),5,256)
 q=read(QUERY,'fp')['fp']
 assert q.shape==(N,5,256)
 return x,m,q
def recipe(arm,cpu=False):
 return dict(scope=RELEASE,cohort=sha(RECEIPT),inputs=REF,query=QPIN,
   code={f:sha(HERE/(f+'.py'))for f in ('bench','series_paths18','translation_data18','translation_net18','translation_fit18')},
   seed=ARMSEED,mode=arm,terms=list(net.HEADS),width=1024,layers=3,drop=.19,rate=.00175,batch=1024,
   epochs=NSTEP,scored=list(EVALUATE),unit='R2 alias',labels=0,device='cpu'if cpu else'cuda')
def job(x,m,q,cfg,dir0,trial=False):
 device=cfg['device'];seed=cfg['seed'];arm=cfg['mode']
 use_gpu=device=='cuda';epoch_limit=cfg['epochs'];scored=cfg['scored']
 assert device=='cpu'or torch.cuda.is_available()
 torch.set_num_threads(THREADS);torch.manual_seed(seed)
 if use_gpu:
  torch.cuda.manual_seed_all(seed);torch.backends.cuda.matmul.allow_tf32=True
 directory=dir0;directory.mkdir(parents=True,exist_ok=True)
 ckpt=directory/'latest.pt';receipt=directory/'trajectory.json'
 sig=config_key(cfg)
 data=net.Batch(x,m,arm,device)
 model=net.Tower(len(m['axis']),hidden=cfg['width'],layers=cfg['layers'],drop=cfg['drop']).to(device)
 optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['rate'],weight_decay=.035,fused=use_gpu)
 batch=cfg['batch'];total=((len(x)+batch-1)//batch)*epoch_limit
 k=0;step=0;history=[];checkpoints={}
 if ckpt.exists():
  state=get(ckpt)
  assert sig==state['signature']
  model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
  torch.set_rng_state(state['cpu'])
  if use_gpu:torch.cuda.set_rng_state(state['cuda'])
  k=state['epoch'];step=state['step'];history=state['history'];checkpoints=state['checkpoints']
  for name,pin in checkpoints.items():assert sha(directory/name)==pin
  del state;log('resumed',arm,k,step)
 start=time.time()
 for epoch in range(k+1,epoch_limit+1):
  first=time.time()
  model.train();tot=torch.zeros(9,dtype=torch.float64,device=device)
  order=np.random.default_rng(seed+epoch).permutation(len(x))
  for index in range(0,len(x),batch):
   ids=order[index:index+batch]
   packed,qi,t,parts=data.gather(ids)
   optimizer.zero_grad(set_to_none=True)
   rate=net.learning(step,total,cfg['rate']);optimizer.param_groups[0]['lr']=rate
   with torch.autocast(device,dtype=torch.bfloat16,enabled=use_gpu):out=model(packed)
   loss,terms=net.objective(out,qi,t,parts)
   loss.backward()
   grad=torch.nn.utils.clip_grad_norm_(model.parameters(),3.5,error_if_nonfinite=True)
   optimizer.step()
   tot+=torch.cat([loss.detach()[None],terms.detach(),grad.detach()[None]])*len(ids)
   step+=1
   if index==batch*80 and epoch==1:log('initial',arm,step,'running loss',float(tot[0])/(index+len(ids)),round(time.time()-start,2))
  summary=(tot/len(x)).cpu().numpy()
  assert np.isfinite(summary).all()
  hist=dict(epoch=epoch,objective=float(summary[0]),terms=summary[1:8].tolist(),gradient=float(summary[8]),step=step,rate=float(rate),seconds=time.time()-first)
  history.append(hist)
  if epoch in scored:
   p=directory/f'checkpoint_{epoch:02d}.pt'
   dump(p,dict(signature=sig,epoch=epoch,step=step,model=model.state_dict()));checkpoints[p.name]=sha(p)
  dump(ckpt,dict(signature=sig,epoch=epoch,step=step,model=model.state_dict(),optimizer=optimizer.state_dict(),history=history,
        checkpoints=checkpoints,cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state()if use_gpu else None))
  jwrite(receipt,dict(configuration=cfg,signature=sig,history=history,checkpoints=checkpoints))
  log('epoch',arm,epoch,round(hist['objective'],5),round(hist['seconds'],2),'total',round(time.time()-start,1))
 assert step==total and len(checkpoints)==len(scored)and get(ckpt)['step']==total
 del optimizer,data;gc.collect()
 # Rerun from persistent model files. All three predeclared snapshots
 # contribute with uniform weight. No rank-based model selection here.
 out=np.zeros((len(q),4,len(m['axis'])),'f')
 if use_gpu:torch.backends.cuda.matmul.allow_tf32=False
 model.eval()
 with torch.no_grad():
  for epoch in scored:
   p=directory/f'checkpoint_{epoch:02d}.pt';state=get(p)
   assert sha(p)==checkpoints[p.name]and state['signature']==sig and state['epoch']==epoch
   model.load_state_dict(state['model']);del state
   for i in range(0,len(q),batch):
    z=torch.as_tensor(q[i:i+batch],device=device)
    values=model(z)
    assert torch.isfinite(values).all()
    if i==0:
     # Logit score tolerance covers alternate BLAS contraction orders.
     y=model(z[[0]])
     torch.testing.assert_close(values[:1],y,atol=.004,rtol=.001)
    out[i:i+len(z)]+=values.cpu().numpy()
 out/=len(scored)
 assert np.isfinite(out).all()and not np.all(out==0.)
 return out,receipt,ckpt,checkpoints,history
def run(cpu=False):
 assert ON_CX3 and 1<=SLOT<=len(net.ARMS)
 start=time.time();arm=net.ARMS[SLOT-1];cfg=recipe(arm,cpu)
 cache=FITS/(config_key(cfg)[:16]+'_'+arm);log('starting',arm,cache)
 if meta(arm).exists():
  data=json.loads(meta(arm).read_text());assert data['configuration']==cfg
  assert sha(result(arm))==data['files'][result(arm).name]
  for name,pin in data['models'].items():assert sha(cache/name)==pin
  log('validated existing',arm);return
 x,m,q=material()
 out,receipt,ckpt,pins,history=job(x,m,q,cfg,cache)
 assert out.shape==(N,4,2117)
 f=result(arm);atomic(f,lambda fp:np.save(fp,out))
 assert digest(np.load(f,mmap_mode='r'))==digest(out)
 pins[ckpt.name]=sha(ckpt);pins[receipt.name]=sha(receipt)
 done('translation_fit_'+arm,[f],configuration=cfg,signature=config_key(cfg),models=pins,folder=cache.name,
   minmax=[[float(z.min()),float(z.max())]for z in out.transpose(1,0,2)],history=history,
   cuda_mb=torch.cuda.max_memory_allocated()//2**20 if not cpu else 0,seconds=time.time()-start)
 log('completed',arm,round(time.time()-start,1))
def fixture():
 net.check()
 import tempfile
 x,m=net.fixture(257);m['axis']=np.arange(2117)
 cfg=dict(seed=2217,mode='channel',width=64,layers=1,drop=.1,batch=64,epochs=2,scored=[1,2],rate=.0015,device='cpu')
 with tempfile.TemporaryDirectory(dir=OUT)as name:
  folder=Path(name)
  one=job(x,m,x[:72],cfg,folder,True)[0]
  two=job(x,m,x[:72],cfg,folder,True)[0]
  np.testing.assert_array_equal(one,two)
  print('strict resume',digest(one))
if __name__=='__main__':
 if '--fixture'in sys.argv:fixture()
 else:run('--cpu'in sys.argv)
